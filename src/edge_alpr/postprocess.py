"""Letterbox, vectorized NMS and M1 guardrails (§3.1B–C, §3.3)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from edge_alpr.contracts import ModelMeta
from edge_alpr.types import Detection, LetterboxInfo


def _input_hw(meta: ModelMeta) -> tuple[int, int]:
    shape = tuple(meta.input.get("shape", ()))
    if len(shape) != 4 or not all(isinstance(v, (int, np.integer)) for v in shape[1:]):
        raise ValueError("ModelMeta.input.shape phải là [N, C, H, W] với C/H/W tĩnh")
    return int(shape[2]), int(shape[3])


def _pad_color(pad_value: Any, channels: int) -> tuple[float, ...] | float:
    values = np.asarray(pad_value, dtype=np.float32)
    if values.ndim == 0:
        return float(values)
    values = values.reshape(-1)
    if values.size == 1:
        return float(values[0])
    if values.size != channels:
        raise ValueError(f"input.pad_value phải là scalar hoặc có {channels} phần tử")
    return tuple(float(v) for v in values)


def letterbox(image: np.ndarray, meta: ModelMeta) -> tuple[np.ndarray, LetterboxInfo]:
    """Resize/pad ảnh theo `ModelMeta`; trả ảnh HWC chưa chuẩn hóa và phép biến đổi.

    `image` phải theo `meta.input.color_order`. Chuẩn hóa scale/mean/std và đổi
    sang CHW thuộc trách nhiệm bộ phát hiện, giúp giữ đúng pad_value trong miền
    pixel mà mô hình đã xuất ra.
    """
    if image is None or image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("letterbox cần ảnh không rỗng dạng HW hoặc HWC")
    src_h, src_w = image.shape[:2]
    dst_h, dst_w = _input_hw(meta)
    scale = min(dst_w / src_w, dst_h / src_h)
    resized_w = max(1, min(dst_w, int(round(src_w * scale))))
    resized_h = max(1, min(dst_h, int(round(src_h * scale))))
    pad_w, pad_h = dst_w - resized_w, dst_h - resized_h
    left, top = pad_w // 2, pad_h // 2
    right, bottom = pad_w - left, pad_h - top

    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    if resized.ndim == 2:
        pad_color: Any = float(np.asarray(meta.input["pad_value"]).reshape(-1)[0])
    else:
        pad_color = _pad_color(meta.input["pad_value"], resized.shape[2])
    canvas = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=pad_color,
    )
    info = LetterboxInfo(
        scale=float(scale),
        pad_x=float(left),
        pad_y=float(top),
        src_hw=(src_h, src_w),
        dst_hw=(dst_h, dst_w),
    )
    return canvas, info


def unletterbox_xyxy(boxes: np.ndarray, lb: LetterboxInfo, *, clip: bool = True) -> np.ndarray:
    """Chiếu một/một lô box xyxy từ không gian letterbox về ảnh nguồn."""
    arr = np.asarray(boxes, dtype=np.float32)
    if arr.shape[-1:] != (4,):
        raise ValueError(f"boxes phải có chiều cuối là 4 (xyxy), nhận {arr.shape}")
    if lb.scale <= 0:
        raise ValueError("LetterboxInfo.scale phải dương")
    out = arr.copy()
    out[..., (0, 2)] = (out[..., (0, 2)] - lb.pad_x) / lb.scale
    out[..., (1, 3)] = (out[..., (1, 3)] - lb.pad_y) / lb.scale
    if clip:
        src_h, src_w = lb.src_hw
        out[..., (0, 2)] = np.clip(out[..., (0, 2)], 0.0, float(src_w))
        out[..., (1, 3)] = np.clip(out[..., (1, 3)], 0.0, float(src_h))
    return out


def nms_xyxy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
    max_det: int,
) -> np.ndarray:
    """NMS class-agnostic; IoU mỗi vòng được tính vector hóa bằng NumPy.

    Chỉ có vòng lặp theo các box được giữ (tối đa `max_det`), không lặp qua
    từng anchor Python.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if boxes.shape[0] != scores.shape[0]:
        raise ValueError("boxes và scores phải cùng số phần tử")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold phải nằm trong [0, 1]")
    if max_det < 0:
        raise ValueError("max_det không được âm")
    if boxes.size == 0 or max_det == 0:
        return np.empty((0,), dtype=np.int64)

    finite = np.isfinite(boxes).all(axis=1) & np.isfinite(scores)
    widths = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
    heights = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    valid = finite & (widths > 0.0) & (heights > 0.0)
    candidates = np.flatnonzero(valid)
    if candidates.size == 0:
        return np.empty((0,), dtype=np.int64)
    order = candidates[np.argsort(scores[candidates], kind="stable")[::-1]]
    areas = widths * heights
    keep: list[int] = []
    while order.size and len(keep) < max_det:
        current = int(order[0])
        keep.append(current)
        rest = order[1:]
        if rest.size == 0:
            break
        xx1 = np.maximum(boxes[current, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[current, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[current, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[current, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[current] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def _module_cfg(cfg: dict[str, Any], key: str) -> dict[str, Any]:
    value = cfg.get(key, cfg)
    if not isinstance(value, dict):
        raise ValueError(f"Cấu hình {key} phải là object")
    return value


def postprocess_m1(
    raw_output: Any,
    lb: LetterboxInfo,
    cfg: dict[str, Any],
) -> list[Detection]:
    """Giải mã M1 và chạy 7 bước Guardrail theo §3.1B–C."""
    raw = np.asarray(raw_output)
    if raw.ndim == 3:
        if raw.shape[0] != 1:
            raise ValueError(f"M1 chỉ nhận batch 1, output shape={raw.shape}")
        raw = raw[0]
    if raw.shape != (10, 5040):
        raise ValueError(f"M1 cần output (1, 10, 5040), nhận {np.asarray(raw_output).shape}")

    m1 = _module_cfg(cfg, "m1")
    guard = _module_cfg(cfg, "guard") if "guard" in cfg else {}
    score_floor = float(m1.get("score_floor", 0.25))
    nms_iou = float(m1.get("nms_iou", 0.60))
    max_det = int(m1.get("max_det", 60))

    # (1) Score floor and class decode are reductions over the class axis.
    cls_scores = np.asarray(raw[4:10], dtype=np.float32)
    cls_ids = np.argmax(cls_scores, axis=0)
    scores = np.max(cls_scores, axis=0)
    candidate = np.flatnonzero(np.isfinite(scores) & (scores >= score_floor))
    if candidate.size == 0:
        return []

    # Convert center xywh to xyxy in model-input pixels, all anchors at once.
    cx, cy, width, height = np.asarray(raw[:4, candidate], dtype=np.float32)
    boxes_model = np.column_stack(
        (cx - width * 0.5, cy - height * 0.5, cx + width * 0.5, cy + height * 0.5)
    )
    candidate_scores = scores[candidate]
    candidate_classes = cls_ids[candidate]

    # (2) Class-agnostic NMS; (3) map selected boxes to the source frame.
    keep_local = nms_xyxy(boxes_model, candidate_scores, nms_iou, max_det)
    if keep_local.size == 0:
        return []
    selected = candidate[keep_local]
    boxes = unletterbox_xyxy(boxes_model[keep_local], lb, clip=True)
    selected_scores = scores[selected]
    selected_classes = cls_ids[selected]

    # (4) Preserve the uncut bottom and record touched_bottom before clipping.
    src_h, src_w = lb.src_hw
    y_hood = float(m1.get("hood_cutoff_ratio", 0.79)) * src_h
    y2_raw = boxes[:, 3].copy()
    touched_bottom = y2_raw >= y_hood

    # (5) Clip bottom, (6) horizon filter, (7) geometric and dashboard guard.
    boxes[:, 3] = np.minimum(boxes[:, 3], y_hood)
    horizon_y = float(m1.get("horizon_y_ratio", 0.0)) * src_h
    clipped_w = boxes[:, 2] - boxes[:, 0]
    clipped_h = boxes[:, 3] - boxes[:, 1]
    classes = tuple(cfg.get("class_names", ()))
    if len(classes) != 6:
        from edge_alpr.types import VEHICLE_CLASSES

        classes = VEHICLE_CLASSES
    max_aspect = guard.get("max_aspect_hw", {})
    class_limits = np.asarray(
        [float(max_aspect.get(classes[int(i)], 2.6 if int(i) == 0 else 2.0 if int(i) == 5 else 1.6))
         for i in selected_classes],
        dtype=np.float32,
    )
    aspect_hw = np.divide(
        clipped_h,
        clipped_w,
        out=np.full_like(clipped_h, np.inf),
        where=clipped_w > 0.0,
    )
    area = clipped_w * clipped_h
    bottom_score_floor = float(guard.get("bottom_touch_min_score", 0.40))
    valid = (
        (boxes[:, 3] >= horizon_y)
        & (clipped_w >= float(guard.get("min_w_ratio", 0.028)) * src_w)
        & (clipped_h >= float(guard.get("min_h_ratio", 0.05)) * src_h)
        & (aspect_hw <= class_limits)
        & (area <= float(guard.get("max_area_ratio", 0.55)) * src_w * src_h)
        & (~touched_bottom | (selected_scores >= bottom_score_floor))
    )
    indices = np.flatnonzero(valid)
    return [
        Detection(
            box_xyxy=tuple(float(v) for v in boxes[i]),
            y2_raw=float(y2_raw[i]),
            score=float(selected_scores[i]),
            cls_id=int(selected_classes[i]),
            touched_bottom=bool(touched_bottom[i]),
        )
        for i in indices
    ]
