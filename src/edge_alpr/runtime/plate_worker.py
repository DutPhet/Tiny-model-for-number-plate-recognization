"""Plate worker bất đồng bộ: hàng đợi sâu K, chính sách latest-wins + đuổi theo s_prio (§1.5).

Luồng riêng dùng engine M2/M3 độc lập, **KHÔNG BAO GIỜ** chặn vòng chính.
Hàng đợi và tập ``running_ids`` được bảo vệ bởi CÙNG MỘT ``threading.Lock``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Protocol

import numpy as np

from edge_alpr.types import PlateObservation, RoiJob

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol cho engine M2 / M3 (tránh import vòng)
# ---------------------------------------------------------------------------

class InferenceEngine(Protocol):
    """Giao diện tối thiểu mà plate worker cần từ backend suy luận (§5.2)."""

    def run(self, batch: np.ndarray) -> np.ndarray: ...


class PlateProcessor(Protocol):
    """Xử lý toàn bộ pipeline M2 → unwrap → M3 → luật cho một lô ROI.

    Trả danh sách ``PlateObservation`` (cùng thứ tự với ``jobs``).
    Ngoại lệ trên từng ROI phải được bắt bên trong — không lan ra ngoài.
    """

    def process_batch(self, jobs: list[RoiJob]) -> list[PlateObservation]: ...


# ---------------------------------------------------------------------------
# Mục trong hàng đợi
# ---------------------------------------------------------------------------

class _QueueEntry:
    """Một mục trong hàng đợi plate worker."""

    __slots__ = ("job", "enqueue_time")

    def __init__(self, job: RoiJob) -> None:
        self.job = job
        self.enqueue_time = time.monotonic()


# ---------------------------------------------------------------------------
# PlateWorker
# ---------------------------------------------------------------------------

class PlateWorker:
    """Luồng worker bất đồng bộ chạy M2 → unwrap → M3 → luật VN trên engine riêng (§1.5).

    Hàng đợi sâu ``K`` (``runtime.plate_queue_depth``).
    Tập ``running_ids`` và hàng đợi bảo vệ bởi cùng một khóa (``_lock``).

    Ba nhánh chính sách hàng đợi (§1.5):
      1. Cùng ``track_id`` đang chờ → thay tại chỗ, giữ vị trí, reset ``queue_wait``,
         tăng ``same_track_replacements``.
      2. Chưa đầy → thêm cuối.
      3. Đầy bởi ``track_id`` khác → loại job có ``s_prio`` thấp nhất (hòa → loại
         job vào sớm hơn); nếu job mới bị loại → ``queue_rejections += 1``;
         nếu job cũ bị đuổi → ``queue_evictions += 1``.
    """

    def __init__(
        self,
        max_queue_depth: int,
        cfg: dict[str, Any],
        processor: PlateProcessor | None = None,
    ) -> None:
        self.max_queue_depth = max(1, max_queue_depth)
        self.cfg = cfg
        self._processor = processor

        # Bộ đếm (§1.5, §5.1)
        self.same_track_replacements: int = 0
        self.queue_evictions: int = 0
        self.queue_rejections: int = 0

        # Hàng đợi + running_ids bảo vệ bởi CÙNG MỘT lock (§1.5)
        self._lock = threading.Lock()
        self._queue: deque[_QueueEntry] = deque()
        self._running_ids: set[int] = set()

        # Kết quả trả về cho vòng chính
        self._results_lock = threading.Lock()
        self._results: list[PlateObservation] = []

        # Điều kiện để đánh thức worker khi có job mới
        self._has_work = threading.Condition(self._lock)
        self._stop_event = threading.Event()

        # Luồng worker
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="plate-worker")
        self._thread.start()

    # --- Properties -------------------------------------------------------

    @property
    def worker_overruns(self) -> int:
        """Tổng cơ hội đọc biển mất do nghẽn giữa các track khác nhau (§1.5)."""
        return self.queue_evictions + self.queue_rejections

    def get_running_ids(self) -> set[int]:
        """Tập ``track_id`` đang thực sự chạy M2/M3 (tách biệt với hàng đợi) (§3.2D)."""
        with self._lock:
            return self._running_ids.copy()

    # --- Submit (vòng chính gọi) ------------------------------------------

    def submit(self, job: RoiJob) -> str:
        """Đẩy ``RoiJob`` vào hàng đợi theo đúng 3 quy tắc §1.5.

        Returns:
            ``"replaced"`` | ``"enqueued"`` | ``"rejected"`` | ``"evicted"``
        """
        with self._has_work:
            tid = job.track_id

            # --- Nhánh 1: cùng track_id đang chờ → thay tại chỗ ---
            for entry in self._queue:
                if entry.job.track_id == tid:
                    entry.job = job
                    entry.enqueue_time = time.monotonic()  # reset queue_wait
                    self.same_track_replacements += 1
                    self._has_work.notify()
                    return "replaced"

            # --- Nhánh 2: chưa đầy → thêm cuối ---
            if len(self._queue) < self.max_queue_depth:
                self._queue.append(_QueueEntry(job))
                self._has_work.notify()
                return "enqueued"

            # --- Nhánh 3: đầy bởi track_id khác → đuổi/từ chối ---
            # Tìm job có s_prio thấp nhất trong tập {queue ∪ job mới}
            # Hòa thì loại job vào sớm hơn (job mới coi là muộn nhất)
            worst_idx: int = -1
            worst_prio: float = job.s_prio
            worst_time: float = time.monotonic()  # job mới = muộn nhất

            for i, entry in enumerate(self._queue):
                ep = entry.job.s_prio
                et = entry.enqueue_time
                if ep < worst_prio or (ep == worst_prio and et < worst_time):
                    worst_prio = ep
                    worst_time = et
                    worst_idx = i

            if worst_idx == -1:
                # Job mới có s_prio thấp nhất (hoặc hòa, job mới muộn nhất → bị loại)
                self.queue_rejections += 1
                return "rejected"
            else:
                # Đuổi job cũ
                self._queue.remove(self._queue[worst_idx])  # deque không hỗ trợ del index
                self.queue_evictions += 1
                self._queue.append(_QueueEntry(job))
                self._has_work.notify()
                return "evicted"

    # --- Drain observations (vòng chính gọi, không chặn) ------------------

    def drain_observations(self) -> list[PlateObservation]:
        """Lấy toàn bộ ``PlateObservation`` đã hoàn tất (không chặn vòng chính)."""
        with self._results_lock:
            out = self._results
            self._results = []
            return out

    # --- Track removed ----------------------------------------------------

    def on_track_removed(self, track_id: int) -> None:
        """Dọn trạng thái / job chờ của track bị hủy (§3.2C)."""
        tid = int(track_id)
        with self._lock:
            # Xóa job chờ của track
            self._queue = deque(e for e in self._queue if e.job.track_id != tid)
            # running_ids: track đang chạy không thể dừng giữa chừng,
            # nhưng kết quả trả về sẽ bị bỏ qua bởi vòng chính khi track không còn
            self._running_ids.discard(tid)

    # --- Worker loop (luồng nền) ------------------------------------------

    def _run_loop(self) -> None:
        """Vòng lặp worker: lấy lô lên đến K, chạy processor, phát kết quả."""
        while not self._stop_event.is_set():
            # Chờ có việc
            batch_entries: list[_QueueEntry] = []
            with self._has_work:
                while len(self._queue) == 0 and not self._stop_event.is_set():
                    self._has_work.wait(timeout=0.1)
                if self._stop_event.is_set():
                    return

                # Lấy lô lên đến max_queue_depth
                while self._queue:
                    batch_entries.append(self._queue.popleft())

                # Đánh dấu running_ids
                for entry in batch_entries:
                    self._running_ids.add(entry.job.track_id)

            if not batch_entries:
                continue

            # Tính queue_wait cho từng job
            now = time.monotonic()
            queue_waits: list[float] = []
            for entry in batch_entries:
                queue_waits.append((now - entry.enqueue_time) * 1000.0)  # ms

            jobs = [entry.job for entry in batch_entries]

            # Chạy processor
            observations: list[PlateObservation] = []
            if self._processor is not None:
                try:
                    observations = self._processor.process_batch(jobs)
                except Exception:
                    logger.exception("PlateWorker: processor.process_batch ném ngoại lệ, bỏ lô")
                    observations = []
            else:
                # Không có processor — tạo observations rỗng (rejected = "no_plate")
                for i, job in enumerate(jobs):
                    obs = PlateObservation(
                        track_id=job.track_id,
                        ts=job.ts,
                        plate_box_xyxy=None,
                        plate_box_rel=None,
                        plate_det_conf=None,
                        plate_layout=None,
                        raw_text=None,
                        clean=None,
                        ocr_conf_mean=None,
                        ocr_conf_min=None,
                        sharpness=None,
                        plate_color=None,
                        rejected_reason="no_plate",
                        timing_ms={
                            "queue_wait": queue_waits[i] if i < len(queue_waits) else 0.0,
                            "m2": 0.0,
                            "unwrap": 0.0,
                            "m3": 0.0,
                            "worker_total": 0.0,
                        },
                    )
                    observations.append(obs)

            # Điền queue_wait vào timing_ms nếu processor đã tạo observations
            for i, obs in enumerate(observations):
                if i < len(queue_waits) and "queue_wait" not in obs.timing_ms:
                    obs.timing_ms["queue_wait"] = queue_waits[i]
                elif i < len(queue_waits):
                    obs.timing_ms["queue_wait"] = queue_waits[i]

            # Phát kết quả
            with self._results_lock:
                self._results.extend(observations)

            # Xóa running_ids
            with self._lock:
                for entry in batch_entries:
                    self._running_ids.discard(entry.job.track_id)

    # --- Close ------------------------------------------------------------

    def close(self) -> None:
        """Dừng luồng worker an toàn."""
        self._stop_event.set()
        with self._has_work:
            self._has_work.notify_all()
        self._thread.join(timeout=5.0)
