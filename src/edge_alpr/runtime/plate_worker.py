"""Plate worker bất đồng bộ và chính sách hàng đợi sâu K (`latest-wins` + đuổi theo `s_prio`) (§1.5)."""

from __future__ import annotations

from typing import Any

from edge_alpr.types import PlateObservation, RoiJob


class PlateWorker:
    """Luồng worker chạy M2 -> unwrap -> M3 -> luật VN trên engine và stream riêng (§1.5)."""

    def __init__(self, max_queue_depth: int, cfg: dict[str, Any]) -> None:
        self.max_queue_depth = max_queue_depth
        self.cfg = cfg
        self.same_track_replacements: int = 0
        self.queue_evictions: int = 0
        self.queue_rejections: int = 0

    @property
    def worker_overruns(self) -> int:
        """Tổng số cơ hội đọc biển mất do nghẽn giữa các track khác nhau (§1.5)."""
        return self.queue_evictions + self.queue_rejections

    def running_ids(self) -> set[int]:
        """Tập `track_id` đang thực sự chạy M2/M3 (tách biệt với hàng đợi) (§3.2D)."""
        raise NotImplementedError("Cài đặt theo dõi running_ids dưới khóa chung với hàng đợi (§1.5)")

    def submit(self, job: RoiJob) -> str:
        """Đẩy `RoiJob` vào hàng đợi theo đúng thứ tự 3 quy tắc ở §1.5."""
        raise NotImplementedError("Cài đặt chính sách hàng đợi §1.5")

    def drain_observations(self) -> list[PlateObservation]:
        """Lấy toàn bộ `PlateObservation` đã hoàn tất (không chặn vòng chính)."""
        raise NotImplementedError("Cài đặt drain_observations")

    def on_track_removed(self, track_id: int) -> None:
        """Dọn trạng thái/job chờ của track bị hủy (§3.2C)."""
        raise NotImplementedError("Cài đặt on_track_removed")

    def close(self) -> None:
        """Dừng luồng worker an toàn."""
        raise NotImplementedError("Cài đặt dừng PlateWorker")
