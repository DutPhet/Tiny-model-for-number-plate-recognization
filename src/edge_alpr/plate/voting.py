"""Bộ gom phiếu có trọng số, khóa sớm & duy nhất chuỗi khóa (`PlateVoteAggregator`) (§3.4E)."""

from __future__ import annotations

from typing import Any

from edge_alpr.types import PlateLockEvent, PlateObservation


class PlateVoteAggregator:
    """Quản lý phiếu độc lập, trọng số phiếu, điều kiện khóa và duy nhất chuỗi khóa (§3.4E)."""

    def __init__(self, cfg_voting: dict[str, Any], plate_rules: dict[str, Any]) -> None:
        self.cfg_voting = cfg_voting
        self.plate_rules = plate_rules
        self.locked_ids: set[int] = set()

    def update(
        self,
        obs: PlateObservation,
        vehicle_class: str,
    ) -> PlateLockEvent | None:
        """Áp quan sát vào bộ gom phiếu của track và phát `PlateLockEvent` nếu đủ điều kiện khóa (§3.4E)."""
        raise NotImplementedError("Cài đặt PlateVoteAggregator.update theo §3.4E")

    def on_track_removed(self, track_id: int) -> None:
        """Xóa toàn bộ phiếu, lịch sử và trạng thái khóa của `track_id` (§3.2C, §3.4E)."""
        self.locked_ids.discard(track_id)
