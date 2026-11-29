"""Các hàm tính chỉ số nghiệm thu theo §7.1 (M1, M2, M3, Tracking, E2E)."""

from __future__ import annotations

from typing import Any


def compute_e2e_metrics(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    *,
    gt_min_plate_h_px: int = 24,
) -> dict[str, Any]:
    """Tính `lock_rate`, `locked_plate_accuracy`, `time_to_lock` (censored) và các chỉ số E2E (§7.1)."""
    raise NotImplementedError("Cài đặt bộ tính chỉ số §7.1")
