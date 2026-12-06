"""Small dependency-light metrics used by the Edge ALPR evaluation tools."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import numpy as np


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection over union for two ``xyxy`` boxes."""
    a = np.asarray(box_a, dtype=np.float64)
    b = np.asarray(box_b, dtype=np.float64)
    if a.shape != (4,) or b.shape != (4,) or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return 0.0
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0.0 else 0.0


def _records(record: dict[str, Any], *, prediction: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    boxes = np.asarray(record.get("boxes", []), dtype=np.float64).reshape(-1, 4)
    classes = np.asarray(record.get("classes", []), dtype=np.int64).reshape(-1)
    scores = np.asarray(record.get("scores", []), dtype=np.float64).reshape(-1)
    if scores.size == 0:
        scores = np.ones(len(boxes), dtype=np.float64)
    if len(boxes) != len(classes) or len(boxes) != len(scores):
        raise ValueError("boxes, classes and scores lengths must match")
    return boxes, classes, scores


def _ap_from_matches(tp: np.ndarray, fp: np.ndarray, gt_count: int) -> float:
    if gt_count <= 0:
        return 0.0
    if tp.size == 0:
        return 0.0
    cum_tp = np.cumsum(tp, dtype=np.float64)
    cum_fp = np.cumsum(fp, dtype=np.float64)
    recall = cum_tp / gt_count
    precision = cum_tp / np.maximum(cum_tp + cum_fp, np.finfo(np.float64).eps)
    # COCO-style 101 point interpolation makes the result stable across dataset sizes.
    sampled = [np.max(precision[recall >= point], initial=0.0) for point in np.linspace(0.0, 1.0, 101)]
    return float(np.mean(sampled))


def _match_class(
    ground_truth: list[tuple[int, np.ndarray]],
    predictions: list[tuple[int, float, np.ndarray]],
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    used: dict[int, set[int]] = {}
    ordered = sorted(enumerate(predictions), key=lambda item: -item[1][1])
    tp = np.zeros(len(ordered), dtype=np.float64)
    fp = np.zeros(len(ordered), dtype=np.float64)
    matched: list[tuple[int, int]] = []
    gt_by_image: dict[int, list[tuple[int, np.ndarray]]] = {}
    for gt_idx, (image_idx, box) in enumerate(ground_truth):
        gt_by_image.setdefault(image_idx, []).append((gt_idx, box))
    for rank, (pred_idx, (image_idx, _score, box)) in enumerate(ordered):
        candidates = [item for item in gt_by_image.get(image_idx, [])
                     if item[0] not in used.get(image_idx, set())]
        best = max(candidates, key=lambda item: box_iou(box, item[1]), default=None)
        if best is not None and box_iou(box, best[1]) >= threshold and best[0] not in used.setdefault(image_idx, set()):
            used[image_idx].add(best[0])
            tp[rank] = 1.0
            matched.append((pred_idx, best[0]))
        else:
            fp[rank] = 1.0
    return tp, fp, matched


def detection_confusion_matrix(
    ground_truth_by_image: Sequence[dict[str, Any]],
    predictions_by_image: Sequence[dict[str, Any]],
    class_names: Sequence[str],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Build class confusion matrix with background row/column for unmatched boxes."""
    size = len(class_names)
    counts = np.zeros((size + 1, size + 1), dtype=np.int64)
    background = size
    for image_idx, gt_record in enumerate(ground_truth_by_image):
        gt_boxes, gt_classes, _ = _records(gt_record, prediction=False)
        pred_record = predictions_by_image[image_idx] if image_idx < len(predictions_by_image) else {}
        pred_boxes, pred_classes, pred_scores = _records(pred_record, prediction=True)
        pairs = sorted(range(len(pred_boxes)), key=lambda idx: -pred_scores[idx])
        used_gt: set[int] = set()
        matched_pred: set[int] = set()
        for pred_idx in pairs:
            eligible = [idx for idx in range(len(gt_boxes)) if idx not in used_gt]
            if not eligible:
                break
            best_gt = max(eligible, key=lambda idx: box_iou(pred_boxes[pred_idx], gt_boxes[idx]))
            if box_iou(pred_boxes[pred_idx], gt_boxes[best_gt]) >= iou_threshold:
                gt_class = int(gt_classes[best_gt])
                pred_class = int(pred_classes[pred_idx])
                if 0 <= gt_class < size and 0 <= pred_class < size:
                    counts[gt_class, pred_class] += 1
                used_gt.add(best_gt)
                matched_pred.add(pred_idx)
        for gt_idx, cls in enumerate(gt_classes):
            if gt_idx not in used_gt and 0 <= int(cls) < size:
                counts[int(cls), background] += 1
        for pred_idx, cls in enumerate(pred_classes):
            if pred_idx not in matched_pred and 0 <= int(cls) < size:
                counts[background, int(cls)] += 1
    row_sum = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts * 100.0, row_sum, out=np.zeros_like(counts, dtype=np.float64), where=row_sum > 0)
    return {
        "labels": [*class_names, "background"],
        "counts": counts.tolist(),
        "normalized_percent": normalized.tolist(),
    }


def detection_metrics(
    ground_truth_by_image: Sequence[dict[str, Any]],
    predictions_by_image: Sequence[dict[str, Any]],
    class_names: Sequence[str],
    *,
    iou_thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Calculate class-wise AP, aggregate P/R/F1, and representative errors."""
    if len(ground_truth_by_image) != len(predictions_by_image):
        raise ValueError("ground_truth_by_image and predictions_by_image must have equal lengths")
    thresholds = list(np.arange(0.50, 0.96, 0.05) if iou_thresholds is None else iou_thresholds)
    class_data: dict[str, dict[str, Any]] = {}
    all_ap50: list[float] = []
    all_ap: list[float] = []
    total_tp = total_fp = total_fn = 0
    errors: list[dict[str, Any]] = []
    normalized_gt = [_records(record, prediction=False) for record in ground_truth_by_image]
    normalized_pred = [
        _records(predictions_by_image[index], prediction=True) if index < len(predictions_by_image)
        else (np.empty((0, 4)), np.empty(0, dtype=np.int64), np.empty(0))
        for index in range(len(ground_truth_by_image))
    ]
    for class_id, class_name in enumerate(class_names):
        gt: list[tuple[int, np.ndarray]] = []
        preds: list[tuple[int, float, np.ndarray]] = []
        for image_idx, (boxes, classes, _scores) in enumerate(normalized_gt):
            gt.extend((image_idx, boxes[index]) for index in np.flatnonzero(classes == class_id))
        for image_idx, (boxes, classes, scores) in enumerate(normalized_pred):
            preds.extend((image_idx, float(scores[index]), boxes[index]) for index in np.flatnonzero(classes == class_id))
        per_threshold: list[float] = []
        counts_at_50: tuple[int, int, int] = (0, 0, len(gt))
        for threshold in thresholds:
            tp, fp, matched = _match_class(gt, preds, float(threshold))
            per_threshold.append(_ap_from_matches(tp, fp, len(gt)))
            if abs(float(threshold) - 0.5) < 1e-8:
                tp_count = int(tp.sum())
                fp_count = int(fp.sum())
                fn_count = len(gt) - tp_count
                counts_at_50 = tp_count, fp_count, fn_count
                # Build error entries with original per-image indices and boxes.
                used_pred_indices = {pred_idx for pred_idx, _gt_idx in matched}
                for pred_idx, (image_idx, score, box) in enumerate(preds):
                    if pred_idx not in used_pred_indices:
                        errors.append({"image_index": image_idx, "kind": "FP", "class_id": class_id,
                                       "score": score, "box": box.tolist()})
                used_gt_indices = {gt_idx for _pred_idx, gt_idx in matched}
                for gt_idx, (image_idx, box) in enumerate(gt):
                    if gt_idx not in used_gt_indices:
                        errors.append({"image_index": image_idx, "kind": "FN", "class_id": class_id,
                                       "score": None, "box": box.tolist()})
        tp_count, fp_count, fn_count = counts_at_50
        total_tp += tp_count
        total_fp += fp_count
        total_fn += fn_count
        precision = tp_count / (tp_count + fp_count) if tp_count + fp_count else 0.0
        recall = tp_count / (tp_count + fn_count) if tp_count + fn_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ap50_index = min(range(len(thresholds)), key=lambda index: abs(float(thresholds[index]) - 0.5)) if thresholds else 0
        ap50 = per_threshold[ap50_index] if per_threshold else 0.0
        class_ap = float(np.mean(per_threshold)) if per_threshold else 0.0
        if gt:
            all_ap50.append(ap50)
            all_ap.append(class_ap)
        class_data[str(class_name)] = {
            "precision": precision, "recall": recall, "f1": f1,
            "ap50": ap50, "ap50_95": class_ap,
            "tp": tp_count, "fp": fp_count, "fn": fn_count, "gt_count": len(gt),
        }
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "iou_threshold": 0.5,
        "map50": float(np.mean(all_ap50)) if all_ap50 else 0.0,
        "map50_95": float(np.mean(all_ap)) if all_ap else 0.0,
        "per_class": class_data,
        "confusion_matrix": detection_confusion_matrix(
            ground_truth_by_image, predictions_by_image, class_names, 0.5
        ),
        "errors": errors,
    }


def levenshtein_distance(left: str, right: str) -> int:
    """Levenshtein edit distance with O(min(n,m)) memory."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, 1):
        row = [i]
        for j, char_right in enumerate(right, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (char_left != char_right)))
        previous = row
    return previous[-1]


def character_error_rate(ground_truth: str, prediction: str) -> float:
    """Character error rate, normalized by the ground-truth length."""
    if not ground_truth:
        return 0.0 if not prediction else 1.0
    return float(levenshtein_distance(ground_truth, prediction) / len(ground_truth))


def character_confusions(ground_truth: str, prediction: str) -> Counter[tuple[str, str]]:
    """Count aligned substitutions from an edit-distance path."""
    rows, cols = len(ground_truth), len(prediction)
    cost = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        cost[i][0] = i
    for j in range(cols + 1):
        cost[0][j] = j
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            cost[i][j] = min(
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
                cost[i - 1][j - 1] + (ground_truth[i - 1] != prediction[j - 1]),
            )
    out: Counter[tuple[str, str]] = Counter()
    i, j = rows, cols
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (ground_truth[i - 1] != prediction[j - 1]):
            if ground_truth[i - 1] != prediction[j - 1]:
                out[(ground_truth[i - 1], prediction[j - 1])] += 1
            i -= 1
            j -= 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out


def classification_metrics(
    ground_truth: Sequence[int],
    predictions: Sequence[int],
    class_names: Sequence[str],
    probabilities: np.ndarray | None = None,
) -> dict[str, Any]:
    """Top-1/top-3, macro/weighted F1, per-class P/R/F1 and confusion matrix."""
    gt = np.asarray(ground_truth, dtype=np.int64)
    pred = np.asarray(predictions, dtype=np.int64)
    if gt.shape != pred.shape:
        raise ValueError("ground_truth and predictions must have equal lengths")
    n_classes = len(class_names)
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for actual, guessed in zip(gt, pred):
        if 0 <= actual < n_classes and 0 <= guessed < n_classes:
            matrix[int(actual), int(guessed)] += 1
    per_class: dict[str, Any] = {}
    f1_values: list[float] = []
    weighted_sum = 0.0
    for idx, name in enumerate(class_names):
        tp = int(matrix[idx, idx])
        fp = int(matrix[:, idx].sum() - tp)
        support = int(np.sum(gt == idx))
        fn = support - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[str(name)] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
        f1_values.append(f1)
        weighted_sum += f1 * support
    top1 = float(np.mean(gt == pred)) if len(gt) else 0.0
    top3 = top1
    if probabilities is not None and len(gt):
        probs = np.asarray(probabilities, dtype=np.float64)
        if probs.ndim != 2 or probs.shape != (len(gt), n_classes):
            raise ValueError("probabilities must have shape (samples, classes)")
        top_ids = np.argsort(probs, axis=1)[:, -min(3, n_classes):]
        top3 = float(np.mean([actual in row for actual, row in zip(gt, top_ids)]))
    total_support = sum(int(values["support"]) for values in per_class.values())
    return {
        "top1_accuracy": top1, "top3_accuracy": top3,
        "macro_f1": float(np.mean(f1_values)) if f1_values else 0.0,
        "weighted_f1": weighted_sum / total_support if total_support else 0.0,
        "per_class": per_class,
        "confusion_matrix": {"labels": list(class_names), "counts": matrix.tolist()},
        "sample_count": int(len(gt)),
    }
