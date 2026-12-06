"""Capture/ignore zones, vehicle geometry filters and original-frame crops."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from edge_alpr.types import VEHICLE_CLASSES


def _polygon_pixels(
    polygon_norm: Sequence[Sequence[float]], frame_hw: tuple[int, int]
) -> np.ndarray:
    frame_h, frame_w = int(frame_hw[0]), int(frame_hw[1])
    points = np.asarray(polygon_norm, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("polygon phải có ít nhất 3 đỉnh (x, y)")
    return points * np.asarray([frame_w, frame_h], dtype=np.float64)


def point_in_polygon(
    pt_xy: tuple[float, float],
    polygon_norm: list[list[float]],
    frame_hw: tuple[int, int],
) -> bool:
    """Ray-casting point-in-polygon test that supports concave polygons."""
    polygon = _polygon_pixels(polygon_norm, frame_hw)
    x, y = float(pt_xy[0]), float(pt_xy[1])
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = float(polygon[i, 0]), float(polygon[i, 1])
        xj, yj = float(polygon[j, 0]), float(polygon[j, 1])
        cross = (x - xi) * (yj - yi) - (y - yi) * (xj - xi)
        if abs(cross) <= 1e-9 and min(xi, xj) <= x <= max(xi, xj) and min(yi, yj) <= y <= max(yi, yj):
            return True
        intersects = (yi > y) != (yj > y)
        if intersects and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def is_in_capture_zone(
    box_xyxy: np.ndarray,
    capture_polygon: list[list[float]],
    frame_hw: tuple[int, int],
) -> bool:
    box = np.asarray(box_xyxy, dtype=np.float64)
    if box.shape != (4,):
        raise ValueError("box_xyxy phải có shape (4,)")
    bottom_midpoint = ((box[0] + box[2]) / 2.0, box[3])
    return point_in_polygon(bottom_midpoint, capture_polygon, frame_hw)


def is_in_ignore_zones(
    box_xyxy: np.ndarray,
    ignore_polygons: list[list[list[float]]],
    frame_hw: tuple[int, int],
) -> bool:
    box = np.asarray(box_xyxy, dtype=np.float64)
    if box.shape != (4,):
        raise ValueError("box_xyxy phải có shape (4,)")
    center = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
    return any(point_in_polygon(center, polygon, frame_hw) for polygon in ignore_polygons)


def is_point_in_monitor_polygon(
    pt_xy: tuple[float, float],
    monitor_polygon: list[list[float]] | None,
    frame_hw: tuple[int, int],
) -> bool:
    """An empty monitor polygon means the full frame is monitored."""
    return not monitor_polygon or point_in_polygon(pt_xy, monitor_polygon, frame_hw)


def is_box_in_monitor_polygon(
    box_xyxy: np.ndarray,
    monitor_polygon: list[list[float]] | None,
    frame_hw: tuple[int, int],
) -> bool:
    box = np.asarray(box_xyxy, dtype=np.float64)
    if box.shape != (4,):
        raise ValueError("box_xyxy phải có shape (4,)")
    center = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
    return is_point_in_monitor_polygon(center, monitor_polygon, frame_hw)


def is_in_security_zone(
    box_xyxy: np.ndarray,
    monitor_polygon: list[list[float]] | None,
    ignore_polygons: list[list[list[float]]] | None,
    frame_hw: tuple[int, int],
) -> bool:
    """Keep a face inside the optional monitor polygon and outside ignore zones."""
    return is_box_in_monitor_polygon(box_xyxy, monitor_polygon, frame_hw) and not is_in_ignore_zones(
        box_xyxy, ignore_polygons or [], frame_hw
    )


def filter_vehicle_geometry(
    boxes: np.ndarray,
    scores: np.ndarray,
    cls_ids: np.ndarray,
    frame_hw: tuple[int, int],
    guard_cfg: Mapping[str, Any] | Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter small/oversized boxes and excessive class-specific height/width."""
    box_array = np.asarray(boxes)
    score_array = np.asarray(scores)
    class_array = np.asarray(cls_ids)
    if box_array.size == 0:
        return box_array.reshape((-1, 4)), score_array.reshape((-1,)), class_array.reshape((-1,))
    if box_array.ndim != 2 or box_array.shape[1] != 4:
        raise ValueError("boxes phải có shape (N, 4)")
    if score_array.ndim != 1 or class_array.ndim != 1 or len(score_array) != len(box_array) or len(class_array) != len(box_array):
        raise ValueError("scores và cls_ids phải là vector cùng chiều dài với boxes")

    cfg = guard_cfg if isinstance(guard_cfg, Mapping) else vars(guard_cfg)
    min_w_ratio = float(cfg.get("min_w_ratio", 0.0))
    min_h_ratio = float(cfg.get("min_h_ratio", 0.0))
    max_area_ratio = float(cfg.get("max_area_ratio", 1.0))
    aspect_cfg = cfg.get("max_aspect_hw", {})
    if not isinstance(aspect_cfg, Mapping):
        aspect_cfg = {}
    class_names = cfg.get("classes", cfg.get("class_names", VEHICLE_CLASSES))
    if not isinstance(class_names, Sequence) or isinstance(class_names, (str, bytes)):
        class_names = VEHICLE_CLASSES

    frame_h, frame_w = int(frame_hw[0]), int(frame_hw[1])
    if frame_h < 1 or frame_w < 1:
        raise ValueError("frame_hw phải có kích thước dương")
    widths = box_array[:, 2].astype(np.float64) - box_array[:, 0].astype(np.float64)
    heights = box_array[:, 3].astype(np.float64) - box_array[:, 1].astype(np.float64)
    area_ratio = (widths * heights) / float(frame_w * frame_h)
    aspect = heights / np.maximum(widths, 1e-12)
    max_aspects = np.full(len(box_array), float(aspect_cfg.get("default", 1.6)), dtype=np.float64)
    for i, cls_id in enumerate(class_array):
        if 0 <= int(cls_id) < len(class_names):
            class_name = str(class_names[int(cls_id)])
            max_aspects[i] = float(aspect_cfg.get(class_name, aspect_cfg.get("default", 1.6)))
    keep = (
        (widths >= min_w_ratio * frame_w)
        & (heights >= min_h_ratio * frame_h)
        & (area_ratio <= max_area_ratio)
        & (widths > 0)
        & (heights > 0)
        & (aspect <= max_aspects)
    )
    return box_array[keep], score_array[keep], class_array[keep]


def _clamped_box(
    box_xyxy: np.ndarray, frame_hw: tuple[int, int]
) -> tuple[int, int, int, int]:
    box = np.asarray(box_xyxy, dtype=np.float64)
    if box.shape != (4,):
        raise ValueError("vehicle_box_xyxy phải có shape (4,)")
    frame_h, frame_w = int(frame_hw[0]), int(frame_hw[1])
    x1 = int(np.floor(np.clip(box[0], 0, frame_w)))
    y1 = int(np.floor(np.clip(box[1], 0, frame_h)))
    x2 = int(np.ceil(np.clip(box[2], 0, frame_w)))
    y2 = int(np.ceil(np.clip(box[3], 0, frame_h)))
    return x1, y1, x2, y2


def extract_vehicle_roi(
    frame_bgr: np.ndarray,
    vehicle_box_xyxy: np.ndarray,
    pad_ratio: float,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop a padded vehicle ROI from the original frame and return its origin."""
    frame = np.asarray(frame_bgr)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame_bgr phải có shape (H, W, 3)")
    if pad_ratio < 0:
        raise ValueError("pad_ratio không được âm")
    box = np.asarray(vehicle_box_xyxy, dtype=np.float64)
    if box.shape != (4,):
        raise ValueError("vehicle_box_xyxy phải có shape (4,)")
    width, height = max(0.0, box[2] - box[0]), max(0.0, box[3] - box[1])
    expanded = np.asarray(
        [box[0] - pad_ratio * width, box[1] - pad_ratio * height,
         box[2] + pad_ratio * width, box[3] + pad_ratio * height],
        dtype=np.float64,
    )
    x1, y1, x2, y2 = _clamped_box(expanded, frame.shape[:2])
    return frame[y1:y2, x1:x2].copy(), (x1, y1)



