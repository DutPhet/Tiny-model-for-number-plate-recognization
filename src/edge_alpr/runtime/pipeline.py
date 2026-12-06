"""Pipeline chính điều phối vòng chính, áp ``PlateObservation``, chế độ ảnh đơn và CLI (§1.5, §4.3, §5.1).

Vòng chính: M1 (theo ``m1_stride``) → Postprocess/Guardrail → CMC → Tracker
  → nhận ``PlateObservation`` từ worker → chống gán trùng ``dup_plate_box`` (§3.3)
  → cập nhật ``PlateVoteAggregator`` → chọn Top-K gửi ``PlateWorker``
  → gom ``timing_ms`` theo §5.1 → phát ``FrameAlprResult``.

Chế độ ảnh đơn: bỏ tracker, đồng bộ tối đa ``single_image_max_k = 4``, ``is_locked = False`` (§4.3).
"""

from __future__ import annotations

import argparse
import inspect
import logging
import time
from typing import Any, Protocol

import numpy as np

from edge_alpr.config import AlprConfig
from edge_alpr.plate.rules import (
    compute_prior_mult,
    format_plate_display,
    is_unsupported_foreign_plate,
    is_valid_vn_plate,
    validate_vn_plate,
)
from edge_alpr.plate.voting import PlateVoteAggregator
from edge_alpr.types import (
    EXIT_SOURCE_ERROR,
    MAIN_TIMING_KEYS,
    VEHICLE_CLASSES,
    WORKER_TIMING_KEYS,
    Detection,
    FrameAlprResult,
    LetterboxInfo,
    PlateLockEvent,
    PlateObservation,
    RoiJob,
    TrackedPlateResult,
)

logger = logging.getLogger(__name__)


def _extract_plate_search_roi(
    frame_full: np.ndarray,
    vehicle_box_xyxy: tuple[float, float, float, float],
    top_trim_ratio: float,
    pad_ratio: float,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop the plate-search area from a full-resolution frame."""
    height, width = frame_full.shape[:2]
    x1, y1, x2, y2 = vehicle_box_xyxy
    box_w, box_h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    trimmed_y1 = y1 + top_trim_ratio * box_h
    x1_crop = max(0, int(np.floor(x1 - pad_ratio * box_w)))
    y1_crop = max(0, int(np.floor(trimmed_y1 - pad_ratio * box_h)))
    x2_crop = min(width, int(np.ceil(x2 + pad_ratio * box_w)))
    y2_crop = min(height, int(np.ceil(y2 + pad_ratio * box_h)))
    crop = frame_full[y1_crop:y2_crop, x1_crop:x2_crop].copy()
    return crop, (x1_crop, y1_crop, x2_crop, y2_crop)


# ---------------------------------------------------------------------------
# Protocols cho các thành phần bên ngoài (tránh import vòng)
# ---------------------------------------------------------------------------

class DetectorProtocol(Protocol):
    """Detector M1 (§5.2)."""

    def preprocess(self, frame_full: np.ndarray) -> tuple[np.ndarray, LetterboxInfo]: ...
    def decode(self, raw: np.ndarray, lb: LetterboxInfo) -> list[Detection]: ...


class InferenceBackendProtocol(Protocol):
    """Backend suy luận (§5.2)."""

    def run(self, batch: np.ndarray) -> np.ndarray: ...
    def warmup(self, n: int) -> None: ...


class TrackerProtocol(Protocol):
    """Tracker multi-object (§3.2C)."""

    def step(
        self, detections: list[Detection] | None, dt_sec: float,
        timestamp_sec: float, frame_hw: tuple[int, int],
    ) -> Any: ...


class PlateWorkerProtocol(Protocol):
    """Plate worker (§1.5)."""

    def submit(self, job: RoiJob) -> str: ...
    def drain_observations(self) -> list[PlateObservation]: ...
    def get_running_ids(self) -> set[int]: ...
    def on_track_removed(self, track_id: int) -> None: ...

    same_track_replacements: int
    queue_evictions: int
    queue_rejections: int
    worker_overruns: int


class PlateProcessorProtocol(Protocol):
    """Xử lý đồng bộ cho ảnh đơn (§4.3)."""

    def process_batch(self, jobs: list[RoiJob]) -> list[PlateObservation]: ...


# ---------------------------------------------------------------------------
# Hàm hỗ trợ
# ---------------------------------------------------------------------------

def _compute_iou(box_a: tuple[float, ...], box_b: tuple[float, ...]) -> float:
    """Tính IoU giữa hai box xyxy."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _project_plate_box_rel(
    plate_box_rel: tuple[float, float, float, float],
    b_ref: tuple[float, float, float, float, float],
    frame_hw: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Chiếu ``plate_box_rel`` lên ``B_ref'`` hiện tại (§3.3, §4.1).

    ``b_ref`` = ``(x1, y1, x2, y2_raw)`` — box tham chiếu dùng ``y2_raw``, không phải ``y2`` đã kẹp.
    """
    rx1, ry1, rx2, ry2 = plate_box_rel
    bx1, by1, bx2, by2_raw = b_ref[0], b_ref[1], b_ref[2], b_ref[3]
    bw = bx2 - bx1
    bh = by2_raw - by1  # dùng y2_raw
    H, W = frame_hw
    # Chiếu lại
    px1 = bx1 + rx1 * bw
    py1 = by1 + ry1 * bh
    px2 = bx1 + rx2 * bw
    py2 = by1 + ry2 * bh
    # Kẹp trong khung hình
    px1 = max(0.0, min(float(W), px1))
    py1 = max(0.0, min(float(H), py1))
    px2 = max(0.0, min(float(W), px2))
    py2 = max(0.0, min(float(H), py2))
    return (px1, py1, px2, py2)


def _gom_timing_ms(observations: list[PlateObservation]) -> dict[str, float | None]:
    """Gom ``timing_ms`` cho ``FrameAlprResult`` theo §5.1.

    ``plate_obs_count == 0`` → 5 khóa worker là ``None``.
    ``plate_obs_count >= 1`` → mỗi khóa là **max** trên các ``PlateObservation``.
    """
    if not observations:
        return {k: None for k in WORKER_TIMING_KEYS}

    result: dict[str, float | None] = {}
    for key in WORKER_TIMING_KEYS:
        values = [obs.timing_ms.get(key) for obs in observations if obs.timing_ms.get(key) is not None]
        if values:
            result[key] = max(values)
        else:
            result[key] = None
    return result


def _track_y2_raw(track: dict[str, Any], box_xyxy: tuple[float, ...] | list[float]) -> float:
    """Đọc ``y2_raw`` (hỗ trợ cả khóa ``vehicle_y2_raw`` lẫn ``y2_raw`` từ VehicleTracker)."""
    if "vehicle_y2_raw" in track and track["vehicle_y2_raw"] is not None:
        return float(track["vehicle_y2_raw"])
    if "y2_raw" in track and track["y2_raw"] is not None:
        return float(track["y2_raw"])
    return float(box_xyxy[3])


def _track_is_fresh(track: dict[str, Any]) -> bool:
    """Kiểm tra cờ logic fresh detection (không so sánh số thực, §0.4, §3.2D)."""
    if "fresh_detection" in track:
        return bool(track["fresh_detection"])
    if "is_fresh" in track:
        return bool(track["is_fresh"])
    if "is_coasting" in track:
        return not bool(track["is_coasting"])
    return False


# ---------------------------------------------------------------------------
# TrackState — trạng thái theo dõi nội bộ cho pipeline
# ---------------------------------------------------------------------------

class _TrackPlateState:
    """Trạng thái biển số và hiển thị cho mỗi track trong pipeline."""

    __slots__ = (
        "plate_box_xyxy",
        "plate_box_rel",
        "plate_box_is_estimated",
        "plate_det_conf",
        "plate_layout",
        "last_plate_measured_ts",
        "plate_hits",
        "miss_streak",
        "cooldown_until_ts",
        "last_obs_ts",
        "unsupported_format",
        "ocr_conf_mean",
        "ocr_conf_min",
        "sharpness",
        "y2_raw_at_fresh",
        "y2_at_fresh",
    )

    def __init__(self) -> None:
        self.plate_box_xyxy: tuple[float, float, float, float] | None = None
        self.plate_box_rel: tuple[float, float, float, float] | None = None
        self.plate_box_is_estimated: bool = False
        self.plate_det_conf: float | None = None
        self.plate_layout: str | None = None
        self.last_plate_measured_ts: float = -1e9
        self.plate_hits: int = 0
        self.miss_streak: int = 0
        self.cooldown_until_ts: float = -1e9
        self.last_obs_ts: float = -1e9
        self.unsupported_format: bool = False
        self.ocr_conf_mean: float | None = None
        self.ocr_conf_min: float | None = None
        self.sharpness: float | None = None
        # Lưu y2_raw và y2 của lần fresh gần nhất để chiếu B_ref' khi coast
        self.y2_raw_at_fresh: float = 0.0
        self.y2_at_fresh: float = 0.0


# ---------------------------------------------------------------------------
# AlprPipeline
# ---------------------------------------------------------------------------

class AlprPipeline:
    """Điều phối 2 tầng bất đồng bộ (video/stream) và chế độ đồng bộ ảnh đơn (§1.2, §4.3).

    Các thành phần bên ngoài (detector, backend, tracker, plate_worker, plate_processor)
    được truyền qua ``set_components()`` sau khởi tạo.
    """

    def __init__(self, config: AlprConfig) -> None:
        self.config = config
        self._cfg = config.inference
        self._plate_rules = config.plate_rules

        # Khởi tạo voter
        self._voter = PlateVoteAggregator(
            self._cfg.get("ocr_voting", {}),
            self._plate_rules,
        )

        # Trạng thái pipeline
        self._track_plate_states: dict[int, _TrackPlateState] = {}
        self._frame_idx: int = 0
        self._frame_hw: tuple[int, int] = (720, 1280)
        self._last_frame_timestamp_sec: float | None = None

        # Bộ đếm tích lũy (§5.1)
        self._dropped_frames: int = 0
        self._cmc_fail_count: int = 0

        from edge_alpr.tracking.cmc import CameraMotionCompensator

        self._cmc = CameraMotionCompensator(
            self._cfg.get("cmc", {}),
            float(self._cfg.get("m1", {}).get("hood_cutoff_ratio", 0.79)),
        )

        # Thành phần bên ngoài (gán qua set_components)
        self._detector: DetectorProtocol | None = None
        self._m1_backend: InferenceBackendProtocol | None = None
        self._tracker: TrackerProtocol | None = None
        self._plate_worker: PlateWorkerProtocol | None = None
        self._plate_processor: PlateProcessorProtocol | None = None
        self._runtime_components: Any = None

    def set_components(
        self,
        *,
        detector: DetectorProtocol | None = None,
        m1_backend: InferenceBackendProtocol | None = None,
        tracker: TrackerProtocol | None = None,
        plate_worker: PlateWorkerProtocol | None = None,
        plate_processor: PlateProcessorProtocol | None = None,
    ) -> None:
        """Gán các thành phần suy luận bên ngoài."""
        if detector is not None:
            self._detector = detector
        if m1_backend is not None:
            self._m1_backend = m1_backend
        if tracker is not None:
            self._tracker = tracker
        if plate_worker is not None:
            self._plate_worker = plate_worker
        if plate_processor is not None:
            self._plate_processor = plate_processor

    # --- Warm-up ----------------------------------------------------------

    def warmup(self, n_frames: int = 10) -> None:
        """Warm-up ``n_frames`` khung giả cho các engine trước khi chạy (§1.5)."""
        if self._m1_backend is not None:
            self._m1_backend.warmup(n_frames)
        if self._plate_processor is not None:
            warmup = getattr(self._plate_processor, "warmup", None)
            if callable(warmup):
                warmup(n_frames)
        logger.info("Pipeline warm-up hoàn tất (%d khung giả)", n_frames)

    def configure_runtime(
        self, models_dir: str, device_id: str | None = None, *, single_image: bool = False,
        kalman_conf_scale_squared: bool = False,
    ) -> None:
        """Load checked deployment artifacts and wire M1, tracker and plate worker."""
        if self._runtime_components is not None:
            return
        # Applications and synthetic tests may inject their own runtime components.
        if self._detector is not None:
            return
        from edge_alpr.runtime.loader import load_runtime_components

        bundle = load_runtime_components(
            self.config,
            models_dir,
            device_id=device_id,
            on_track_removed=self._on_track_removed,
            single_image=single_image,
            kalman_conf_scale_squared=kalman_conf_scale_squared,
        )
        self.set_components(
            detector=bundle.m1_detector,
            m1_backend=bundle.m1_backend,
            tracker=bundle.tracker,
            plate_worker=bundle.plate_worker,
            plate_processor=bundle.plate_processor,
        )
        self._runtime_components = bundle
        logger.info(
            "Đã nạp M1/M2/M3 qua %s%s",
            bundle.backend_name,
            f" (device_id={bundle.device_id})" if bundle.device_id else "",
        )

    def close(self) -> None:
        """Stop the plate thread and release all module-specific backend resources."""
        if self._runtime_components is not None:
            self._runtime_components.close()
            self._runtime_components = None
            return
        if self._plate_worker is not None:
            close = getattr(self._plate_worker, "close", None)
            if callable(close):
                close()
        if self._plate_processor is not None:
            close = getattr(self._plate_processor, "close", None)
            if callable(close):
                close()
        if self._m1_backend is not None:
            close = getattr(self._m1_backend, "close", None)
            if callable(close):
                close()

    # --- Process frame (vòng chính) ---------------------------------------

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp_sec: float,
    ) -> FrameAlprResult:
        """Xử lý một khung hình video/luồng theo §1.5 và §5.1."""
        timing: dict[str, float | None] = {}
        t0_total = time.monotonic()
        self._frame_idx = frame_idx
        self._frame_hw = (frame_bgr.shape[0], frame_bgr.shape[1])
        H, W = self._frame_hw
        if self._last_frame_timestamp_sec is None:
            dt_sec = float(self._cfg.get("tracker", {}).get("kalman", {}).get("dt_ref_sec", 1.0 / 30.0))
        else:
            dt_sec = float(timestamp_sec) - self._last_frame_timestamp_sec
        self._last_frame_timestamp_sec = float(timestamp_sec)

        m1_stride = int(self._cfg.get("m1", {}).get("m1_stride", 1))
        run_m1 = (frame_idx % m1_stride == 0)

        # --- 1. Nhận observations sẵn có từ worker (không chặn) ---
        t0 = time.monotonic()
        observations_from_worker: list[PlateObservation] = []
        if self._plate_worker is not None:
            observations_from_worker = self._plate_worker.drain_observations()
        timing["capture"] = (time.monotonic() - t0) * 1000.0

        # --- 2. M1 (nếu chạy khung này) ---
        t0 = time.monotonic()
        detections: list[Detection] = []
        if run_m1 and self._detector is not None and self._m1_backend is not None:
            preprocessed, lb_info = self._detector.preprocess(frame_bgr)
            timing["preprocess"] = (time.monotonic() - t0) * 1000.0

            t0_m1 = time.monotonic()
            raw_output = self._m1_backend.run(preprocessed)
            timing["m1"] = (time.monotonic() - t0_m1) * 1000.0

            t0_pp = time.monotonic()
            detections = self._detector.decode(raw_output, lb_info)
            timing["postprocess"] = (time.monotonic() - t0_pp) * 1000.0
        else:
            timing["preprocess"] = 0.0
            timing["m1"] = 0.0
            timing["postprocess"] = 0.0

        # --- 3. CMC (chạy mọi khung, kể cả khi m1_stride > 1) ---
        t0 = time.monotonic()
        if run_m1:
            cmc_vehicle_boxes = [d.box_xyxy for d in detections]
        else:
            track_snapshot = getattr(self._tracker, "tracks", {})
            cmc_vehicle_boxes = [
                value["vehicle_box_xyxy"]
                for value in track_snapshot.values()
                if isinstance(value, dict) and value.get("vehicle_box_xyxy") is not None
            ] if isinstance(track_snapshot, dict) else []
        cmc_matrix = self._cmc.estimate(frame_bgr, cmc_vehicle_boxes)
        self._cmc_fail_count = self._cmc.cmc_fail_count
        timing["cmc"] = (time.monotonic() - t0) * 1000.0

        # --- 4. Tracker ---
        t0 = time.monotonic()
        active_tracks: list[dict[str, Any]] = []
        removed_track_ids: list[int] = []
        if self._tracker is not None:
            tracker_step = getattr(self._tracker, "step", None)
            if callable(tracker_step):
                # Passing None is a prediction-only step: a skipped M1 frame is
                # a coast, not an unmatched detection frame (§3.2C).
                parameters = inspect.signature(tracker_step).parameters
                supports_cmc = "cmc_matrix" in parameters or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
                )
                tracker_args = (
                    detections if run_m1 else None,
                    dt_sec,
                    timestamp_sec,
                    self._frame_hw,
                )
                tracker_result = tracker_step(
                    *tracker_args,
                    **({"cmc_matrix": cmc_matrix} if supports_cmc else {}),
                )
            elif run_m1:
                legacy_update = getattr(self._tracker, "update", None)
                tracker_result = legacy_update(detections, self._frame_hw, timestamp_sec) if callable(legacy_update) else []
            else:
                tracker_result = []
            if isinstance(tracker_result, dict):
                active_tracks = tracker_result.get("active", [])
                removed_track_ids = tracker_result.get("removed", [])
            elif isinstance(tracker_result, (list, tuple)):
                active_tracks = list(tracker_result)
        timing["tracker"] = (time.monotonic() - t0) * 1000.0

        # Dọn track bị hủy
        for tid in removed_track_ids:
            self._on_track_removed(tid)

        # --- 5. Áp PlateObservation: chống gán trùng dup_plate_box (§3.3) ---
        t0 = time.monotonic()
        # Chiếu lại box đo trực tiếp từ các khung trước sang B_ref' hiện tại để cùng hệ quy chiếu (§3.3)
        if self._track_plate_states:
            self._reproject_plate_boxes(active_tracks, timestamp_sec)
        events: list[PlateLockEvent] = []
        dedupe_iou = float(self._cfg.get("m2", {}).get("dedupe_plate_iou", 0.5))
        plate_box_ttl = float(self._cfg.get("display", {}).get("plate_box_ttl_sec", 0.5))

        applied_obs: list[PlateObservation] = []
        batch_vote_items: list[tuple[PlateObservation, _TrackPlateState, str]] = []

        # Resolve overlapping plate boxes in confidence order so the strongest
        # same-frame observation is stable regardless of worker batch ordering.
        observations_from_worker = sorted(
            observations_from_worker,
            key=lambda item: float(item.plate_det_conf if item.plate_det_conf is not None else -1.0),
            reverse=True,
        )
        for obs in observations_from_worker:
            tid = obs.track_id

            # Re-check the one canonical plate predicate at the frame boundary.
            # Keep the detailed reason for JSONL/logging when it rejects a string.
            if (
                obs.rejected_reason is None
                and obs.clean is not None
                and not is_valid_vn_plate(obs.clean, self._plate_rules)
            ):
                obs.rejected_reason = validate_vn_plate(obs.clean, self._plate_rules) or "no_template"

            # Khởi tạo track state nếu chưa có
            if tid not in self._track_plate_states:
                self._track_plate_states[tid] = _TrackPlateState()
            tps = self._track_plate_states[tid]

            tps.unsupported_format = obs.rejected_reason == "unsupported_format"
            tps.ocr_conf_mean = obs.ocr_conf_mean
            tps.ocr_conf_min = obs.ocr_conf_min
            tps.sharpness = obs.sharpness

            # Có plate_box_xyxy → kiểm tra chống gán trùng
            rejected = False
            if obs.plate_box_xyxy is not None:
                # So sánh với box đo trực tiếp của các track khác (chiếu về khung hiện tại)
                for other_tid, other_tps in self._track_plate_states.items():
                    if other_tid == tid:
                        continue
                    if other_tps.plate_box_is_estimated:
                        continue  # Bỏ qua box ước lượng (§3.3)
                    if other_tps.plate_box_xyxy is None:
                        continue
                    # Kiểm tra TTL
                    if (timestamp_sec - other_tps.last_plate_measured_ts) > plate_box_ttl:
                        continue

                    iou = _compute_iou(obs.plate_box_xyxy, other_tps.plate_box_xyxy)
                    if iou >= dedupe_iou:
                        # Phân xử: giữ conf cao hơn, hòa giữ cái đã có trước
                        existing_conf = other_tps.plate_det_conf or 0.0
                        new_conf = obs.plate_det_conf or 0.0
                        if new_conf <= existing_conf:
                            # Obs mới thua → reject
                            obs.rejected_reason = "dup_plate_box"
                            rejected = True
                            break
                        else:
                            # Obs mới thắng → vô hiệu box cũ của track A
                            other_tps.plate_box_xyxy = None
                            other_tps.plate_box_rel = None
                            other_tps.plate_box_is_estimated = False
                            other_tps.plate_det_conf = None
                            other_tps.miss_streak += 1
                            break

            if rejected and obs.rejected_reason is None:
                obs.rejected_reason = "dup_plate_box"
            if obs.rejected_reason is not None:
                logger.debug(
                    "track=%d rejected_reason=%s rejected_raw=%r clean=%r",
                    tid, obs.rejected_reason, obs.raw_text, obs.clean,
                )
                tps.unsupported_format = obs.rejected_reason == "unsupported_format"
                # miss_streak counts consecutive M2 attempts without a valid plate,
                # including OCR/rule/quality rejection after M2 actually ran.
                tps.miss_streak += 1
                if obs.rejected_reason in ("dup_plate_box", "dup_locked_text"):
                    tps.plate_box_xyxy = None
                    tps.plate_box_rel = None
                    tps.plate_box_is_estimated = False
                    tps.plate_det_conf = None
                elif obs.plate_box_xyxy is not None:
                    tps.plate_box_xyxy = obs.plate_box_xyxy
                    tps.plate_box_rel = obs.plate_box_rel
                    tps.plate_box_is_estimated = False
                    tps.plate_det_conf = obs.plate_det_conf
                    tps.last_plate_measured_ts = timestamp_sec
                    tps.plate_hits += 1
                if obs.plate_layout is not None:
                    tps.plate_layout = obs.plate_layout
                applied_obs.append(obs)
                continue

            vehicle_class = self._get_vehicle_class_for_track(tid, active_tracks)
            if tid in self._voter.locked_ids:
                evt = self._voter.update(obs, vehicle_class)
                if evt is not None:
                    events.append(evt)
                applied_obs.append(obs)
                continue

            # Ghi nhận hộp đo trực tiếp ngay để các quan sát kế tiếp trong cùng lô
            # phát hiện được trùng lặp (§3.3).
            if obs.plate_box_xyxy is not None:
                tps.plate_box_xyxy = obs.plate_box_xyxy
                tps.plate_box_rel = obs.plate_box_rel
                tps.plate_box_is_estimated = False
                tps.plate_det_conf = obs.plate_det_conf
                tps.last_plate_measured_ts = timestamp_sec
                tps.plate_hits += 1

            batch_vote_items.append((obs, tps, vehicle_class))
            applied_obs.append(obs)

        if batch_vote_items:
            batch_events = self._voter.update_batch(
                [(obs, vehicle_class) for obs, _, vehicle_class in batch_vote_items]
            )
            for (obs, tps, _), evt in zip(batch_vote_items, batch_events):
                tid = obs.track_id
                if evt is not None:
                    events.append(evt)
                if obs.rejected_reason == "dup_locked_text":
                    logger.debug(
                        "track=%d rejected_reason=%s rejected_raw=%r clean=%r",
                        tid, obs.rejected_reason, obs.raw_text, obs.clean,
                    )
                    tps.miss_streak += 1
                    tps.plate_box_xyxy = None
                    tps.plate_box_rel = None
                    tps.plate_box_is_estimated = False
                    tps.plate_det_conf = None
                    continue

                # Cập nhật track plate state
                tps.miss_streak = 0
                tps.unsupported_format = False
                tps.ocr_conf_mean = obs.ocr_conf_mean
                tps.ocr_conf_min = obs.ocr_conf_min
                tps.sharpness = obs.sharpness
                if obs.plate_layout is not None:
                    tps.plate_layout = obs.plate_layout

        timing["vote_apply"] = (time.monotonic() - t0) * 1000.0

        # --- 6. Chọn Top-K gửi PlateWorker ---
        priority_track_ids: list[int] = []
        if run_m1 and self._plate_worker is not None:
            priority_track_ids = self._submit_top_k(active_tracks, frame_bgr, timestamp_sec)
        # The pipeline does not own drawing; cli.py records render_frame wall time.
        timing["render"] = 0.0

        # --- 7. Chiếu lại plate_box cho các track mỗi khung ---
        self._reproject_plate_boxes(active_tracks, timestamp_sec)

        # --- 8. Gom timing_ms ---
        timing["total"] = (time.monotonic() - t0_total) * 1000.0
        worker_timing = _gom_timing_ms(applied_obs)
        timing.update(worker_timing)

        # --- 9. Dựng FrameAlprResult ---
        vehicles = self._build_tracked_plate_results(active_tracks, timestamp_sec)

        pw = self._plate_worker
        return FrameAlprResult(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            vehicles=vehicles,
            priority_track_ids=priority_track_ids,
            events=events,
            single_shot=False,
            dropped_frames=self._dropped_frames,
            cmc_fail_count=self._cmc_fail_count,
            same_track_replacements=pw.same_track_replacements if pw else 0,
            queue_evictions=pw.queue_evictions if pw else 0,
            queue_rejections=pw.queue_rejections if pw else 0,
            plate_obs_count=len(applied_obs),
            timing_ms=timing,
        )

    # --- Process single image (§4.3) --------------------------------------

    def process_single_image(self, image_bgr: np.ndarray) -> FrameAlprResult:
        """Xử lý ảnh đơn: bỏ tracker, đồng bộ tối đa ``single_image_max_k``, không khóa (§4.3)."""
        timing: dict[str, float | None] = {
            "capture": 0.0,
            "cmc": 0.0,
            "tracker": 0.0,
            "vote_apply": 0.0,
            "render": 0.0,
        }
        t0_total = time.monotonic()
        self._frame_hw = (image_bgr.shape[0], image_bgr.shape[1])
        H, W = self._frame_hw
        timestamp_sec = 0.0

        max_k = int(self._cfg.get("priority", {}).get("single_image_max_k", 4))

        # 1. M1
        detections: list[Detection] = []
        if self._detector is not None and self._m1_backend is not None:
            t0 = time.monotonic()
            preprocessed, lb_info = self._detector.preprocess(image_bgr)
            timing["preprocess"] = (time.monotonic() - t0) * 1000.0

            t0 = time.monotonic()
            raw_output = self._m1_backend.run(preprocessed)
            timing["m1"] = (time.monotonic() - t0) * 1000.0

            t0 = time.monotonic()
            detections = self._detector.decode(raw_output, lb_info)
            timing["postprocess"] = (time.monotonic() - t0) * 1000.0
        else:
            timing["preprocess"] = 0.0
            timing["m1"] = 0.0
            timing["postprocess"] = 0.0

        # 2. Pseudo-tracks (track_id = chỉ số, loại xe từ lớp thô)
        pseudo_tracks: list[dict[str, Any]] = []
        for i, det in enumerate(detections):
            pseudo_tracks.append({
                "track_id": i,
                "vehicle_box_xyxy": det.box_xyxy,
                "vehicle_y2_raw": det.y2_raw,
                "touched_bottom": det.touched_bottom,
                "is_coasting": False,
                "time_since_update_sec": 0.0,
                "vehicle_class": VEHICLE_CLASSES[det.cls_id] if 0 <= det.cls_id < len(VEHICLE_CLASSES) else "car",
                "class_conf": det.score,
                "class_raw": VEHICLE_CLASSES[det.cls_id] if 0 <= det.cls_id < len(VEHICLE_CLASSES) else "car",
                "score": det.score,
                "is_fresh": True,
            })

        # 3. Chọn Top-K theo S_prio
        weights = self._cfg.get("priority", {}).get("weights", {"y2": 0.50, "area": 0.35, "center": 0.15})
        min_w_ratio = float(self._cfg.get("priority", {}).get("min_box_w_ratio", 0.08))
        min_h_ratio = float(self._cfg.get("priority", {}).get("min_box_h_ratio", 0.08))

        scored: list[tuple[float, dict[str, Any]]] = []
        for t in pseudo_tracks:
            bx = t["vehicle_box_xyxy"]
            bw = bx[2] - bx[0]
            bh = bx[3] - bx[1]
            if bw / W < min_w_ratio or bh / H < min_h_ratio:
                continue
            y2_raw = t["vehicle_y2_raw"]
            s_prio = (
                weights.get("y2", 0.5) * min(max(y2_raw / H, 0.0), 1.0)
                + weights.get("area", 0.35) * (min(max(bw * bh / (W * H), 0.0), 1.0)) ** 0.5
                + weights.get("center", 0.15) * (1.0 - min(1.0, abs(((bx[0] + bx[2]) / 2) - 0.5 * W) / (0.5 * W)))
            )
            scored.append((s_prio, t))

        scored.sort(key=lambda x: x[0], reverse=True)
        selected = scored[:max_k]

        # 4. Cắt ROI → chạy processor đồng bộ
        jobs: list[RoiJob] = []
        for s_prio, t in selected:
            vclass = t["vehicle_class"]
            roi_cfg = self._cfg.get("roi", {}).get("per_class", {}).get(vclass, {})
            top_trim = float(roi_cfg.get("top_trim_ratio", 0.30))
            pad_r = float(roi_cfg.get("pad_ratio", 0.08))
            roi_bgr, roi_origin = _extract_plate_search_roi(
                image_bgr, t["vehicle_box_xyxy"], top_trim, pad_r,
            )
            if roi_bgr.size == 0:
                continue
            jobs.append(RoiJob(
                track_id=t["track_id"],
                ts=timestamp_sec,
                s_prio=s_prio,
                roi_bgr=roi_bgr,
                roi_origin=(roi_origin[0], roi_origin[1]),
                vehicle_box_xyxy=t["vehicle_box_xyxy"],
                vehicle_y2_raw=t["vehicle_y2_raw"],
                vehicle_class=vclass,
            ))

        observations: list[PlateObservation] = []
        if jobs and self._plate_processor is not None:
            t0 = time.monotonic()
            try:
                observations = self._plate_processor.process_batch(jobs)
            except Exception:
                logger.exception("Lỗi khi xử lý ảnh đơn")
            timing["worker_total"] = (time.monotonic() - t0) * 1000.0

        # 5. Chống gán trùng nội ảnh (§4.3)
        dedupe_iou = float(self._cfg.get("m2", {}).get("dedupe_plate_iou", 0.5))
        kept_obs: list[PlateObservation] = []
        kept_boxes: list[tuple[int, tuple[float, ...], float]] = []
        for obs in observations:
            if obs.plate_box_xyxy is None:
                kept_obs.append(obs)
                continue
            if obs.rejected_reason == "dup_plate_box":
                kept_obs.append(obs)
                continue

            new_conf = float(obs.plate_det_conf or 0.0)
            overlaps = [
                item for item in kept_boxes
                if _compute_iou(obs.plate_box_xyxy, item[1]) >= dedupe_iou
            ]
            if overlaps and any(new_conf <= item[2] for item in overlaps):
                obs.rejected_reason = "dup_plate_box"
            else:
                if overlaps:
                    # The highest-confidence observation owns a same-image plate box.
                    for index, _, _ in overlaps:
                        kept_obs[index].rejected_reason = "dup_plate_box"
                    overlapping_indexes = {index for index, _, _ in overlaps}
                    kept_boxes = [item for item in kept_boxes if item[0] not in overlapping_indexes]
                kept_boxes.append((len(kept_obs), obs.plate_box_xyxy, new_conf))
            kept_obs.append(obs)

        # 6. Dựng kết quả (§4.3: is_locked = False, single_shot = True)
        vehicles: list[TrackedPlateResult] = []
        obs_by_tid: dict[int, PlateObservation] = {}
        obs_state_by_tid: dict[int, PlateObservation] = {}
        for obs in kept_obs:
            if (
                obs.rejected_reason is None
                and obs.clean is not None
                and not is_valid_vn_plate(obs.clean, self._plate_rules)
            ):
                obs.rejected_reason = validate_vn_plate(obs.clean, self._plate_rules) or "no_template"
            if obs.rejected_reason is not None:
                logger.debug(
                    "single_shot track=%d rejected_reason=%s rejected_raw=%r clean=%r",
                    obs.track_id, obs.rejected_reason, obs.raw_text, obs.clean,
                )
            obs_state_by_tid[obs.track_id] = obs
            if obs.rejected_reason is None:
                obs_by_tid[obs.track_id] = obs

        for s_prio, t in selected:
            tid = t["track_id"]
            obs = obs_by_tid.get(tid)
            obs_state = obs_state_by_tid.get(tid)
            vclass = t["vehicle_class"]

            plate_text = obs.clean if obs else None
            plate_display = None
            if plate_text:
                plate_display = format_plate_display(plate_text, vclass, self._plate_rules)

            vehicles.append(TrackedPlateResult(
                track_id=tid,
                vehicle_box_xyxy=t["vehicle_box_xyxy"],
                vehicle_y2_raw=t["vehicle_y2_raw"],
                touched_bottom=t["touched_bottom"],
                is_coasting=False,
                time_since_update_sec=0.0,
                vehicle_class=vclass,
                class_conf=t.get("class_conf", t.get("score", 0.0)),
                class_raw=t.get("class_raw", vclass),
                plate_text=plate_text,
                plate_display=plate_display,
                is_locked=False,
                votes=0,
                lock_evidence=None,
                plate_layout=obs_state.plate_layout if obs_state else None,
                unsupported_format=bool(obs_state and obs_state.rejected_reason == "unsupported_format"),
                plate_box_xyxy=(
                    obs_state.plate_box_xyxy
                    if obs_state is not None and obs_state.rejected_reason != "dup_plate_box"
                    else None
                ),
                plate_box_is_estimated=False,
                plate_det_conf=(
                    obs_state.plate_det_conf
                    if obs_state is not None and obs_state.rejected_reason != "dup_plate_box"
                    else None
                ),
                ocr_conf_mean=obs_state.ocr_conf_mean if obs_state else None,
                ocr_conf_min=obs_state.ocr_conf_min if obs_state else None,
                sharpness=obs_state.sharpness if obs_state else None,
            ))

        timing["total"] = (time.monotonic() - t0_total) * 1000.0
        worker_timing = _gom_timing_ms(kept_obs)
        timing.update(worker_timing)

        return FrameAlprResult(
            frame_idx=0,
            timestamp_sec=timestamp_sec,
            vehicles=vehicles,
            priority_track_ids=[],
            events=[],
            single_shot=True,
            dropped_frames=0,
            cmc_fail_count=0,
            same_track_replacements=0,
            queue_evictions=0,
            queue_rejections=0,
            plate_obs_count=len(kept_obs),
            timing_ms=timing,
        )

    def run_single_image(self, image_bgr: np.ndarray) -> FrameAlprResult:
        """Public single-shot API; kept as a named entry point for §4.3 callers."""
        return self.process_single_image(image_bgr)

    # --- Internal helpers -------------------------------------------------

    def _get_vehicle_class_for_track(
        self, track_id: int, active_tracks: list[dict[str, Any]],
    ) -> str:
        """Lấy loại xe ổn định của track (mặc định ``car``)."""
        for t in active_tracks:
            if t.get("track_id") == track_id:
                return str(t.get("vehicle_class", "car"))
        return "car"

    def _on_track_removed(self, track_id: int) -> None:
        """Dọn trạng thái khi track bị hủy (§3.2C)."""
        self._track_plate_states.pop(track_id, None)
        self._voter.on_track_removed(track_id)
        if self._plate_worker is not None:
            self._plate_worker.on_track_removed(track_id)

    def _submit_top_k(
        self,
        active_tracks: list[dict[str, Any]],
        frame_bgr: np.ndarray,
        timestamp_sec: float,
    ) -> list[int]:
        """Chọn Top-K track đủ điều kiện và đẩy RoiJob vào plate worker (§3.2D)."""
        if self._plate_worker is None:
            return []

        H, W = self._frame_hw
        prio_cfg = self._cfg.get("priority", {})
        k = int(prio_cfg.get("k", 2))
        weights = prio_cfg.get("weights", {"y2": 0.50, "area": 0.35, "center": 0.15})
        min_w_ratio = float(prio_cfg.get("min_box_w_ratio", 0.08))
        min_h_ratio = float(prio_cfg.get("min_box_h_ratio", 0.08))
        require_fresh = bool(prio_cfg.get("require_fresh_detection", True))
        running_ids = self._plate_worker.get_running_ids()

        scored: list[tuple[float, dict[str, Any]]] = []
        for t in active_tracks:
            tid = t.get("track_id")
            if tid is None:
                continue
            # Điều kiện 1: chưa khóa (trừ khi bật audit sau khóa và đến hạn)
            if tid in self._voter.locked_ids and not self._voter.is_due_for_audit(tid, timestamp_sec):
                continue
            # Điều kiện 2: đủ lớn
            bx = t.get("vehicle_box_xyxy", (0, 0, 0, 0))
            bw = bx[2] - bx[0]
            bh = bx[3] - bx[1]
            if W > 0 and H > 0 and (bw / W < min_w_ratio or bh / H < min_h_ratio):
                continue
            # Điều kiện 3: fresh detection (cờ logic, không so sánh số thực)
            if require_fresh and not _track_is_fresh(t):
                continue
            # Điều kiện 4: không trong cooldown
            tps = self._track_plate_states.get(tid)
            if tps is not None:
                vclass = str(t.get("vehicle_class", "car"))
                max_misses_cfg = prio_cfg.get("max_consecutive_misses", {})
                default_misses = 6 if vclass == "motorcycle" else 10
                max_misses = (
                    int(max_misses_cfg.get(vclass, default_misses))
                    if isinstance(max_misses_cfg, dict)
                    else int(max_misses_cfg)
                )
                if timestamp_sec < tps.cooldown_until_ts:
                    continue
                if tps.miss_streak >= max_misses:
                    # Áp cooldown và decay (làm tròn xuống)
                    cooldown = float(prio_cfg.get("retry_cooldown_sec", 1.0))
                    decay = float(prio_cfg.get("miss_streak_decay", 0.5))
                    tps.cooldown_until_ts = timestamp_sec + cooldown
                    tps.miss_streak = int(tps.miss_streak * decay)
                    continue
            # Điều kiện 5: không trong running_ids
            if tid in running_ids:
                continue

            # Tính S_prio bằng y2_raw (không dùng y2 đã kẹp)
            y2_raw = _track_y2_raw(t, bx)
            s_prio = (
                weights.get("y2", 0.5) * min(max(y2_raw / H, 0.0), 1.0)
                + weights.get("area", 0.35) * (min(max(bw * bh / (W * H), 0.0), 1.0)) ** 0.5
                + weights.get("center", 0.15) * (1.0 - min(1.0, abs(((bx[0] + bx[2]) / 2) - 0.5 * W) / (0.5 * W)))
            )
            scored.append((s_prio, t))

        scored.sort(key=lambda x: (-x[0], int(x[1]["track_id"])))
        selected_ids: list[int] = []
        for s_prio, t in scored[:k]:
            tid = int(t["track_id"])
            vclass = str(t.get("vehicle_class", "car"))
            roi_cfg = self._cfg.get("roi", {}).get("per_class", {}).get(vclass, {})
            top_trim = float(roi_cfg.get("top_trim_ratio", 0.30))
            pad_r = float(roi_cfg.get("pad_ratio", 0.08))

            try:
                roi_bgr, roi_origin = _extract_plate_search_roi(
                    frame_bgr, t["vehicle_box_xyxy"], top_trim, pad_r,
                )
            except Exception:
                logger.debug("Không cắt được ROI cho track %d", tid)
                continue

            if roi_bgr.size == 0:
                continue

            # Khởi tạo track state nếu chưa có
            if tid not in self._track_plate_states:
                self._track_plate_states[tid] = _TrackPlateState()

            job = RoiJob(
                track_id=tid,
                ts=float(timestamp_sec),
                s_prio=s_prio,
                roi_bgr=roi_bgr,
                roi_origin=(roi_origin[0], roi_origin[1]),
                vehicle_box_xyxy=t["vehicle_box_xyxy"],
                vehicle_y2_raw=_track_y2_raw(t, t["vehicle_box_xyxy"]),
                vehicle_class=vclass,
            )
            self._plate_worker.submit(job)
            selected_ids.append(tid)
        return selected_ids

    def _reproject_plate_boxes(
        self,
        active_tracks: list[dict[str, Any]],
        timestamp_sec: float,
    ) -> None:
        """Chiếu lại ``plate_box_rel`` lên B_ref' hiện tại mỗi khung (§4.1, §3.3)."""
        plate_box_ttl = float(self._cfg.get("display", {}).get("plate_box_ttl_sec", 0.5))

        for t in active_tracks:
            tid = t.get("track_id")
            if tid is None:
                continue
            tps = self._track_plate_states.get(tid)
            if tps is None or tps.plate_box_rel is None:
                continue

            bx = t.get("vehicle_box_xyxy", (0, 0, 0, 0))
            y2_raw = _track_y2_raw(t, bx)
            is_fresh = _track_is_fresh(t)
            is_locked = tid in self._voter.locked_ids

            # Cập nhật y2_raw_at_fresh
            if is_fresh:
                tps.y2_raw_at_fresh = y2_raw
                tps.y2_at_fresh = bx[3]

            # B_ref' hiện tại: dùng y2_raw; khi coast dùng y2' + (y2_raw - y2) của lần fresh gần nhất
            if is_fresh:
                b_ref_y2_raw = y2_raw
            else:
                # coast: y2' + (y2_raw_at_fresh - y2_at_fresh)
                b_ref_y2_raw = bx[3] + (tps.y2_raw_at_fresh - tps.y2_at_fresh)

            b_ref = (bx[0], bx[1], bx[2], b_ref_y2_raw)
            projected = _project_plate_box_rel(tps.plate_box_rel, b_ref, self._frame_hw)

            if is_locked:
                tps.plate_box_xyxy = projected
                tps.plate_box_is_estimated = True
            else:
                # Track chưa khóa: chiếu lại trong plate_box_ttl_sec
                if (timestamp_sec - tps.last_plate_measured_ts) <= plate_box_ttl:
                    tps.plate_box_xyxy = projected
                    tps.plate_box_is_estimated = False  # vẫn là phép đo trực tiếp
                else:
                    tps.plate_box_xyxy = None
                    tps.plate_box_rel = None

    def _build_tracked_plate_results(
        self,
        active_tracks: list[dict[str, Any]],
        timestamp_sec: float,
    ) -> list[TrackedPlateResult]:
        """Dựng danh sách ``TrackedPlateResult`` cho ``FrameAlprResult``."""
        results: list[TrackedPlateResult] = []
        for t in active_tracks:
            tid = t.get("track_id")
            if tid is None:
                continue

            tps = self._track_plate_states.get(tid)
            vclass = str(t.get("vehicle_class", "car"))
            is_locked = tid in self._voter.locked_ids

            # Plate text
            plate_text = self._voter.get_locked_text(tid) if is_locked else self._voter.get_display_text(tid)
            plate_display = None
            if plate_text:
                plate_display = format_plate_display(plate_text, vclass, self._plate_rules)

            bx = t.get("vehicle_box_xyxy", (0, 0, 0, 0))
            results.append(TrackedPlateResult(
                track_id=tid,
                vehicle_box_xyxy=bx,
                vehicle_y2_raw=_track_y2_raw(t, bx),
                touched_bottom=bool(t.get("touched_bottom", False)),
                is_coasting=bool(t.get("is_coasting", False)),
                time_since_update_sec=float(t.get("time_since_update_sec", 0.0)),
                vehicle_class=vclass,
                class_conf=float(t.get("class_conf", 0.0)),
                class_raw=str(t.get("class_raw", vclass)),
                plate_text=plate_text,
                plate_display=plate_display,
                is_locked=is_locked,
                votes=self._voter.get_vote_count(tid, plate_text),
                lock_evidence=self._voter.get_lock_evidence(tid),
                plate_layout=tps.plate_layout if tps else None,
                unsupported_format=tps.unsupported_format if tps else False,
                plate_box_xyxy=tps.plate_box_xyxy if tps else None,
                plate_box_is_estimated=tps.plate_box_is_estimated if tps else False,
                plate_det_conf=tps.plate_det_conf if tps else None,
                ocr_conf_mean=tps.ocr_conf_mean if tps else None,
                ocr_conf_min=tps.ocr_conf_min if tps else None,
                sharpness=tps.sharpness if tps else None,
            ))
        return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def run_cli_pipeline(args: argparse.Namespace, config: AlprConfig) -> int:
    """Delegate the public runtime entry point to the fully featured CLI runner."""
    from edge_alpr.cli import _run_pipeline

    return _run_pipeline(args, config)
