"""Shared lightweight YOLO preprocessing and postprocessing for M1/M2."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from edge_alpr.backend import letterbox_image, unletterbox_boxes
from edge_alpr.types import Detection, LetterboxInfo


def prepare_yolo_batch(
    images_bgr: Sequence[np.ndarray],
    target_hw: tuple[int, int],
) -> tuple[np.ndarray, list[tuple[float, float, float]]]:
    """Letterbox BGR images and return one contiguous normalized NCHW batch."""
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if target_h < 1 or target_w < 1:
        raise ValueError("target_hw phải có kích thước dương theo (H, W)")
    if len(images_bgr) == 0:
        return np.empty((0, 3, target_h, target_w), dtype=np.float32), []

    batch = np.empty((len(images_bgr), 3, target_h, target_w), dtype=np.float32)
    params: list[tuple[float, float, float]] = []
    for image, slot in zip(images_bgr, batch):
        _, info = letterbox_image(image, (target_h, target_w), out=slot)
        params.append((float(info.scale), float(info.pad_x), float(info.pad_y)))
    return batch, params


def nms_boxes(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float,
    max_det: int,
    *,
    class_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Greedy NMS by score, optionally suppressing only within the same class."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float32)
    confidence = np.asarray(scores, dtype=np.float32)
    if boxes.size == 0:
        return np.empty((0,), dtype=np.int64)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes_xyxy phải có shape (N, 4)")
    if confidence.ndim != 1 or len(confidence) != len(boxes):
        raise ValueError("scores phải có shape (N,) khớp boxes_xyxy")
    if max_det <= 0:
        return np.empty((0,), dtype=np.int64)

    valid = np.isfinite(confidence) & np.all(np.isfinite(boxes), axis=1)
    valid &= (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    candidates = np.flatnonzero(valid)
    if not candidates.size:
        return np.empty((0,), dtype=np.int64)
    order = candidates[np.argsort(-confidence[candidates], kind="stable")]
    kept: list[int] = []
    threshold = float(iou_thresh)
    while order.size and len(kept) < int(max_det):
        current = int(order[0])
        kept.append(current)
        rest = order[1:]
        if not rest.size:
            break
        left = np.maximum(boxes[current, :2], boxes[rest, :2])
        right = np.minimum(boxes[current, 2:], boxes[rest, 2:])
        wh = np.maximum(right - left, 0.0)
        intersection = wh[:, 0] * wh[:, 1]
        current_area = (boxes[current, 2] - boxes[current, 0]) * (boxes[current, 3] - boxes[current, 1])
        rest_area = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        union = current_area + rest_area - intersection
        iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0.0)
        keep = iou <= threshold
        if class_ids is not None:
            keep |= class_ids[rest] != class_ids[current]
        order = rest[keep]
    return np.asarray(kept, dtype=np.int64)


def _canonical_yolo_output(raw_output: np.ndarray, num_classes: int) -> np.ndarray:
    """Normalize supported YOLO outputs to shape (B, 4 + C, N)."""
    raw = np.asarray(raw_output)
    feature_count = 4 + int(num_classes)
    if raw.ndim == 2:
        if raw.shape[0] == feature_count:
            raw = raw[None, ...]
        elif raw.shape[1] == feature_count:
            raw = raw.T[None, ...]
        else:
            raise ValueError(f"YOLO output cần một chiều 4+num_classes={feature_count}, nhận {raw.shape}")
    elif raw.ndim == 3:
        if raw.shape[1] == feature_count:
            pass
        elif raw.shape[2] == feature_count:
            raw = np.transpose(raw, (0, 2, 1))
        else:
            raise ValueError(f"YOLO output cần shape (B,{feature_count},N) hoặc (B,N,{feature_count}), nhận {raw.shape}")
    else:
        raise ValueError(f"YOLO output phải có 2 hoặc 3 chiều, nhận {raw.shape}")
    if raw.shape[0] < 1:
        raise ValueError("YOLO output batch không được rỗng")
    return np.asarray(raw, dtype=np.float32)


def decode_yolo_batch(
    raw_output: np.ndarray,
    num_classes: int,
    orig_hws: Sequence[tuple[int, int]],
    letterbox_params: Sequence[tuple[float, float, float]],
    score_thresh: float,
    nms_iou: float,
    max_det: int,
    *,
    class_aware_nms: bool = False,
) -> list[list[Detection]]:
    """Decode YOLO cxcywh and class-score predictions into source pixels."""
    raw = _canonical_yolo_output(raw_output, num_classes)
    if len(orig_hws) != raw.shape[0] or len(letterbox_params) != raw.shape[0]:
        raise ValueError("orig_hws và letterbox_params phải khớp batch output")
    if num_classes < 1:
        raise ValueError("num_classes phải >= 1")

    decoded: list[list[Detection]] = []
    for batch_index, (orig_hw, params) in enumerate(zip(orig_hws, letterbox_params)):
        orig_h, orig_w = int(orig_hw[0]), int(orig_hw[1])
        if orig_h < 1 or orig_w < 1:
            raise ValueError("orig_hws phải chứa kích thước dương (H, W)")
        scale, pad_x, pad_y = (float(params[0]), float(params[1]), float(params[2]))
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("letterbox scale phải hữu hạn và dương")

        prediction = raw[batch_index]
        centers = prediction[:4].T
        class_scores = prediction[4 : 4 + num_classes].T
        cls_ids = np.argmax(class_scores, axis=1).astype(np.int64)
        scores = np.max(class_scores, axis=1)
        boxes = np.empty((len(centers), 4), dtype=np.float32)
        boxes[:, 0] = centers[:, 0] - centers[:, 2] * 0.5
        boxes[:, 1] = centers[:, 1] - centers[:, 3] * 0.5
        boxes[:, 2] = centers[:, 0] + centers[:, 2] * 0.5
        boxes[:, 3] = centers[:, 1] + centers[:, 3] * 0.5
        candidates = np.flatnonzero(np.isfinite(scores) & (scores >= float(score_thresh)))
        if not candidates.size:
            decoded.append([])
            continue
        keep_local = nms_boxes(boxes[candidates], scores[candidates], nms_iou, max_det,
                               class_ids=cls_ids[candidates] if class_aware_nms else None)
        selected = candidates[keep_local]
        selected_boxes = boxes[selected]
        lb = LetterboxInfo(
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            orig_hw=(orig_h, orig_w),
            target_hw=(1, 1),
        )
        original_unclamped = unletterbox_boxes(selected_boxes, lb, clamp_to_orig=False)
        image_detections: list[Detection] = []
        for index, box in zip(selected, original_unclamped):
            x1, y1, x2, y2 = (float(value) for value in box)
            y2_raw = y2
            touched_bottom = bool(y2_raw >= orig_h - 1.0)
            x1 = float(np.clip(x1, 0.0, float(orig_w)))
            x2 = float(np.clip(x2, 0.0, float(orig_w)))
            y1 = float(np.clip(y1, 0.0, float(orig_h)))
            y2 = float(np.clip(y2, 0.0, float(orig_h)))
            if x2 <= x1 or y2 <= y1:
                continue
            image_detections.append(
                Detection(
                    box_xyxy=np.asarray([x1, y1, x2, y2], dtype=np.float32),
                    score=float(scores[index]),
                    cls_id=int(cls_ids[index]),
                    y2_raw=y2_raw,
                    touched_bottom=touched_bottom,
                )
            )
        decoded.append(image_detections)
    return decoded


__all__ = ["decode_yolo_batch", "nms_boxes", "prepare_yolo_batch"]
