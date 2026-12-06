"""Các hàm tính chỉ số nghiệm thu theo §7.1 (M1, M2, M3, Tracking, E2E)."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from edge_alpr.assignment import linear_sum_assignment
from edge_alpr.types import VEHICLE_CLASSES


def _plate_text(row: dict[str, Any]) -> str | None:
    value = row.get("plate_text", row.get("clean"))
    return str(value) if value is not None else None


def _plate_height(row: dict[str, Any]) -> float:
    for key in ("plate_height_px", "height_px"):
        if row.get(key) is not None:
            return float(row[key])
    box = row.get("plate_box_xyxy")
    if isinstance(box, (list, tuple)) and len(box) == 4:
        return max(0.0, float(box[3]) - float(box[1]))
    return 0.0


def _km_quantile(durations: list[tuple[float, bool]], survival_target: float) -> float | None:
    """Kaplan–Meier quantile for (duration, censored) observations."""
    if not durations:
        return None
    at_risk = len(durations)
    survival = 1.0
    ordered = sorted(durations, key=lambda item: item[0])
    i = 0
    while i < len(ordered):
        ts = ordered[i][0]
        group = []
        while i < len(ordered) and ordered[i][0] == ts:
            group.append(ordered[i])
            i += 1
        events = sum(not censored for _, censored in group)
        censored = len(group) - events
        if events:
            survival *= 1.0 - events / at_risk
            if survival <= survival_target:
                return float(ts)
        at_risk -= len(group)
        if at_risk <= 0:
            break
    return None


def compute_e2e_metrics(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    *,
    gt_min_plate_h_px: int = 24,
) -> dict[str, Any]:
    """Compute E2E lock metrics from frame results and track-level GT rows (§7.1).

    Ground-truth rows use ``track_id``, ``plate_text`` (or ``clean``),
    ``plate_height_px`` (or ``height_px``/``plate_box_xyxy``), ``readable`` and
    ``timestamp_sec``. Predictions are serialized ``FrameAlprResult`` mappings.
    Time-to-lock quantiles use Kaplan–Meier right-censoring through the final
    prediction timestamp.
    """
    if gt_min_plate_h_px < 0:
        raise ValueError("gt_min_plate_h_px phải >= 0")

    eligible: list[dict[str, Any]] = []
    for row in ground_truth:
        if not bool(row.get("readable", False)) or _plate_height(row) < gt_min_plate_h_px:
            continue
        tid = row.get("track_id", row.get("vehicle_id"))
        if tid is None:
            raise ValueError("ground_truth readable row thiếu track_id/vehicle_id")
        text = _plate_text(row)
        if not text:
            raise ValueError("ground_truth readable row thiếu plate_text/clean")
        eligible.append({
            "track_id": int(tid),
            "plate_text": text,
            "timestamp_sec": float(row.get("timestamp_sec", row.get("start_ts", 0.0))),
        })

    frame_rows = [row.to_dict() if hasattr(row, "to_dict") else row for row in predictions]
    end_ts = max((float(row.get("timestamp_sec", 0.0)) for row in frame_rows), default=0.0)
    lock_events: list[dict[str, Any]] = []
    lock_keys: set[tuple[int, str | None, float]] = set()
    unsupported_format_count = 0
    unsupported_tracks: set[int] = set()
    dup_locked_text_count = 0
    timestamps: list[float] = []

    for frame in frame_rows:
        frame_ts = float(frame.get("timestamp_sec", 0.0))
        timestamps.append(frame_ts)
        for event in frame.get("events", []):
            if event.get("track_id") is None:
                continue
            tid = int(event["track_id"])
            text = _plate_text(event)
            ts = float(event.get("lock_ts", frame_ts))
            key = (tid, text, ts)
            if key not in lock_keys:
                lock_keys.add(key)
                lock_events.append({"track_id": tid, "plate_text": text, "lock_ts": ts})

        # Serialized results normally expose an event only once. The vehicle
        # fallback also supports logs that retain lock state but omit events.
        for vehicle in frame.get("vehicles", []):
            if vehicle.get("unsupported_format"):
                unsupported_format_count += 1
                if vehicle.get("track_id") is not None:
                    unsupported_tracks.add(int(vehicle["track_id"]))
            if vehicle.get("rejected_reason") == "dup_locked_text":
                dup_locked_text_count += 1
            if not vehicle.get("is_locked") or vehicle.get("track_id") is None:
                continue
            tid = int(vehicle["track_id"])
            text = _plate_text(vehicle)
            ts = float(frame_ts)
            key = (tid, text, ts)
            if key not in lock_keys:
                lock_keys.add(key)
                lock_events.append({"track_id": tid, "plate_text": text, "lock_ts": ts})
        dup_locked_text_count += int(frame.get("dup_locked_text_count", 0))

    # One GT plate may be split across several rows/segments; count it once per
    # (track, text) as the evaluation unit is a unique readable plate.
    unique_gt: dict[tuple[int, str], dict[str, Any]] = {}
    for row in eligible:
        unique_gt.setdefault((row["track_id"], row["plate_text"]), row)
    eligible = list(unique_gt.values())
    eligible_tids = {gt["track_id"] for gt in eligible}
    domestic_gt_unsupported_count = len(eligible_tids & unsupported_tracks)
    duration_sec = (max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else 0.0
    dup_per_hour = (dup_locked_text_count / (duration_sec / 3600.0)) if duration_sec > 0.0 else None

    correct_gt_locks = 0
    time_to_lock_samples: list[tuple[float, bool]] = []
    for gt in eligible:
        track_locks = [event for event in lock_events if event["track_id"] == gt["track_id"]]
        owning_tracks = {
            event["track_id"] for event in lock_events if event["plate_text"] == gt["plate_text"]
        }
        if gt["track_id"] in owning_tracks and len(owning_tracks) == 1:
            correct_gt_locks += 1
        first_lock_ts = min((event["lock_ts"] for event in track_locks), default=None)
        if first_lock_ts is None:
            time_to_lock_samples.append((max(0.0, end_ts - gt["timestamp_sec"]), True))
        else:
            time_to_lock_samples.append((max(0.0, first_lock_ts - gt["timestamp_sec"]), False))

    correct_lock_events = sum(
        1 for event in lock_events
        if any(
            event["track_id"] == gt["track_id"] and event["plate_text"] == gt["plate_text"]
            for gt in eligible
        )
    )
    lock_rate = correct_gt_locks / len(eligible) if eligible else None
    locked_plate_accuracy = correct_lock_events / len(lock_events) if lock_events else None
    return {
        "eligible_gt_count": len(eligible),
        "lock_count": len(lock_events),
        "correct_lock_count": correct_lock_events,
        "lock_rate": lock_rate,
        "locked_plate_accuracy": locked_plate_accuracy,
        "time_to_lock": {
            "median_sec": _km_quantile(time_to_lock_samples, 0.50),
            "p90_sec": _km_quantile(time_to_lock_samples, 0.10),
            "observed_count": sum(not censored for _, censored in time_to_lock_samples),
            "censored_count": sum(censored for _, censored in time_to_lock_samples),
            "samples": [
                {"duration_sec": duration, "censored": censored}
                for duration, censored in time_to_lock_samples
            ],
        },
        "dup_locked_text_count": dup_locked_text_count,
        "dup_locked_text_per_hour": dup_per_hour,
        "unsupported_format_count": unsupported_format_count,
        "domestic_gt_unsupported_format_count": domestic_gt_unsupported_count,
        "duration_sec": duration_sec,
    }


def compute_tracking_metrics(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute frame-matched IDF1 and ID switches from causal track results.

    Both inputs are frame records containing ``frame_id`` (or
    ``frame_idx``/``timestamp_sec``) and either ``vehicles``/``objects``.
    Each object must expose ``track_id`` and ``vehicle_box_xyxy`` or
    ``box_xyxy``. Predictions are treated as the forward-only output already
    emitted by the runtime; this function does no temporal smoothing.
    """
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be within [0, 1].")
    def normalize(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for index, frame_value in enumerate(rows):
            frame = frame_value.to_dict() if hasattr(frame_value, "to_dict") else frame_value
            if not isinstance(frame, dict):
                raise ValueError("Every tracking frame must be a mapping.")
            key_value = frame.get("frame_id", frame.get("frame_idx", frame.get("timestamp_sec", index)))
            key = str(key_value)
            values = frame.get("vehicles", frame.get("objects", []))
            if not isinstance(values, list):
                raise ValueError(f"Frame {key} vehicles/objects must be a list.")
            items: list[dict[str, Any]] = []
            for item in values:
                if not isinstance(item, dict):
                    continue
                track_id = item.get("track_id", item.get("vehicle_id"))
                if track_id is None:
                    continue
                box = item.get("vehicle_box_xyxy", item.get("box_xyxy"))
                if not isinstance(box, (tuple, list)) or len(box) != 4:
                    raise ValueError(f"Tracked object in frame {key} has no xyxy box.")
                coords = tuple(float(value) for value in box)
                if not all(np.isfinite(coords)) or coords[2] <= coords[0] or coords[3] <= coords[1]:
                    raise ValueError(f"Tracked object in frame {key} has invalid box {coords}.")
                items.append({"track_id": str(track_id), "box": coords})
            grouped[key] = items
        return grouped

    pred_frames = normalize(predictions)
    gt_frames = normalize(ground_truth)
    pair_counts: dict[tuple[str, str], int] = {}
    gt_total = 0
    pred_total = 0
    id_switches = 0
    previous_match: dict[str, str] = {}
    timestamps: list[float] = []
    for frame in ground_truth:
        if frame.get("timestamp_sec") is not None:
            timestamps.append(float(frame["timestamp_sec"]))
    ordered_frame_keys = list(gt_frames)
    ordered_frame_keys.extend(key for key in pred_frames if key not in gt_frames)
    for frame_key in ordered_frame_keys:
        gt = gt_frames.get(frame_key, [])
        pred = pred_frames.get(frame_key, [])
        gt_total += len(gt)
        pred_total += len(pred)
        if not gt or not pred:
            continue
        gt_boxes = np.asarray([item["box"] for item in gt], dtype=np.float64)
        pred_boxes = np.asarray([item["box"] for item in pred], dtype=np.float64)
        left_top = np.maximum(gt_boxes[:, None, :2], pred_boxes[None, :, :2])
        right_bottom = np.minimum(gt_boxes[:, None, 2:], pred_boxes[None, :, 2:])
        intersection_wh = np.maximum(0.0, right_bottom - left_top)
        intersection = intersection_wh[:, :, 0] * intersection_wh[:, :, 1]
        gt_area = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
        pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
        union = gt_area[:, None] + pred_area[None, :] - intersection
        ious = intersection / np.maximum(union, 1e-12)
        rows_idx, cols_idx = linear_sum_assignment(1.0 - ious)
        for gt_idx, pred_idx in zip(rows_idx, cols_idx):
            if ious[gt_idx, pred_idx] < iou_threshold:
                continue
            gt_id, pred_id = gt[gt_idx]["track_id"], pred[pred_idx]["track_id"]
            pair_counts[(gt_id, pred_id)] = pair_counts.get((gt_id, pred_id), 0) + 1
            if gt_id in previous_match and previous_match[gt_id] != pred_id:
                id_switches += 1
            previous_match[gt_id] = pred_id

    gt_ids = sorted({gt_id for gt_id, _ in pair_counts})
    pred_ids = sorted({pred_id for _, pred_id in pair_counts})
    idtp = 0
    if gt_ids and pred_ids:
        weights = np.asarray([[pair_counts.get((gt_id, pred_id), 0) for pred_id in pred_ids] for gt_id in gt_ids], dtype=np.float64)
        gt_index, pred_index = linear_sum_assignment(-weights)
        idtp = int(weights[gt_index, pred_index].sum())
    idfn = gt_total - idtp
    idfp = pred_total - idtp
    denominator = 2 * idtp + idfp + idfn
    duration_minutes = (max(timestamps) - min(timestamps)) / 60.0 if len(timestamps) >= 2 else 0.0
    return {
        "idf1": (2 * idtp / denominator) if denominator else None,
        "idtp": idtp,
        "idfp": idfp,
        "idfn": idfn,
        "id_switches": id_switches,
        "duration_min": duration_minutes,
        "id_switches_per_min": (id_switches / duration_minutes) if duration_minutes > 0 else None,
        "iou_threshold": iou_threshold,
    }


def _match_frame_boxes(
    gt_boxes_raw: list[tuple[float, float, float, float]],
    pred_boxes_raw: list[tuple[float, float, float, float]],
    iou_threshold: float,
) -> list[tuple[int, int]]:
    if not gt_boxes_raw or not pred_boxes_raw:
        return []
    gt_boxes = np.asarray(gt_boxes_raw, dtype=np.float64)
    pred_boxes = np.asarray(pred_boxes_raw, dtype=np.float64)
    lt = np.maximum(gt_boxes[:, None, :2], pred_boxes[None, :, :2])
    rb = np.minimum(gt_boxes[:, None, 2:], pred_boxes[None, :, 2:])
    inter_wh = np.maximum(0.0, rb - lt)
    inter = inter_wh[:, :, 0] * inter_wh[:, :, 1]
    gt_area = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
    ious = inter / np.maximum(gt_area[:, None] + pred_area[None, :] - inter, 1e-12)
    rows, cols = linear_sum_assignment(1.0 - ious)
    return [
        (int(r), int(c))
        for r, c in zip(rows, cols)
        if ious[r, c] >= iou_threshold
    ]


def compute_classification_metrics(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
    frame_width: int = 1280,
    min_priority_w_ratio: float = 0.08,
) -> dict[str, Any]:
    """Compute §7.1 priority recall (split by touched_bottom), pair confusion & track-level F1."""
    if frame_width <= 0:
        raise ValueError("frame_width phải dương")

    def group_frames(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for idx, row in enumerate(rows):
            frame = row.to_dict() if hasattr(row, "to_dict") else row
            key = str(frame.get("frame_id", frame.get("frame_idx", frame.get("timestamp_sec", idx))))
            objs = frame.get("vehicles", frame.get("objects", []))
            grouped[key] = [obj for obj in objs if isinstance(obj, dict)]
        return grouped

    pred_by_frame = group_frames(predictions)
    gt_by_frame = group_frames(ground_truth)

    prio_recall_stats = {
        True: {"gt": 0, "matched": 0},
        False: {"gt": 0, "matched": 0},
    }
    plate_recall_stats = {
        True: {"gt": 0, "matched": 0},
        False: {"gt": 0, "matched": 0},
    }
    frame_confusion: Counter[tuple[str, str]] = Counter()
    gt_frame_class_counts: Counter[str] = Counter()
    gt_track_votes: dict[str, Counter[str]] = defaultdict(Counter)
    pred_track_for_gt: dict[str, Counter[str]] = defaultdict(Counter)
    pred_track_classes: dict[str, str] = {}
    layout_correct = 0
    layout_total = 0

    for frame_key, gt_objs in gt_by_frame.items():
        pred_objs = pred_by_frame.get(frame_key, [])
        gt_boxes: list[tuple[float, float, float, float]] = []
        valid_gt: list[dict[str, Any]] = []
        for obj in gt_objs:
            box = obj.get("vehicle_box_xyxy", obj.get("box_xyxy"))
            if isinstance(box, (list, tuple)) and len(box) == 4:
                gt_boxes.append(tuple(float(v) for v in box))  # type: ignore[arg-type]
                valid_gt.append(obj)

        pred_boxes: list[tuple[float, float, float, float]] = []
        valid_pred: list[dict[str, Any]] = []
        for obj in pred_objs:
            box = obj.get("vehicle_box_xyxy", obj.get("box_xyxy"))
            if isinstance(box, (list, tuple)) and len(box) == 4:
                pred_boxes.append(tuple(float(v) for v in box))  # type: ignore[arg-type]
                valid_pred.append(obj)

        matches = _match_frame_boxes(gt_boxes, pred_boxes, iou_threshold)
        matched_gt = {r: c for r, c in matches}

        for p_obj in valid_pred:
            tid = p_obj.get("track_id")
            vcls = p_obj.get("vehicle_class")
            if tid is not None and isinstance(vcls, str) and vcls in VEHICLE_CLASSES:
                pred_track_classes[str(tid)] = vcls

        for g_idx, g_obj in enumerate(valid_gt):
            gx1, _, gx2, _ = gt_boxes[g_idx]
            gw = max(0.0, gx2 - gx1)
            is_priority = (gw / float(frame_width)) >= min_priority_w_ratio
            touched = bool(g_obj.get("touched_bottom", False))
            g_cls = g_obj.get("vehicle_class", g_obj.get("class_name"))
            if is_priority:
                prio_recall_stats[touched]["gt"] += 1
                if g_idx in matched_gt:
                    prio_recall_stats[touched]["matched"] += 1

            p_idx = matched_gt.get(g_idx)
            p_obj = valid_pred[p_idx] if p_idx is not None else None
            if is_priority and bool(g_obj.get("readable", False)):
                plate_recall_stats[touched]["gt"] += 1
                if p_obj is not None and p_obj.get("plate_box_xyxy") is not None:
                    plate_recall_stats[touched]["matched"] += 1

            if p_obj is None:
                continue

            if isinstance(g_cls, str) and g_cls in VEHICLE_CLASSES:
                gt_frame_class_counts[g_cls] += 1
                p_cls = p_obj.get("vehicle_class", p_obj.get("class_name"))
                if isinstance(p_cls, str) and p_cls in VEHICLE_CLASSES:
                    frame_confusion[(g_cls, p_cls)] += 1
                gt_tid = g_obj.get("track_id", g_obj.get("vehicle_id"))
                pred_tid = p_obj.get("track_id")
                if gt_tid is not None:
                    gt_track_votes[str(gt_tid)][g_cls] += 1
                    if pred_tid is not None:
                        pred_track_for_gt[str(gt_tid)][str(pred_tid)] += 1

            g_layout = g_obj.get("plate_layout")
            p_layout = p_obj.get("plate_layout")
            if g_layout and p_layout:
                layout_total += 1
                if g_layout == p_layout:
                    layout_correct += 1


    def confusion_rate(gt_c: str, pred_c: str) -> float | None:
        total = gt_frame_class_counts[gt_c]
        return (frame_confusion[(gt_c, pred_c)] / total) if total > 0 else None

    track_total = 0
    track_correct = 0
    tp_by_cls: Counter[str] = Counter()
    fp_by_cls: Counter[str] = Counter()
    fn_by_cls: Counter[str] = Counter()
    for gt_tid, cls_counts in gt_track_votes.items():
        if not cls_counts or gt_tid not in pred_track_for_gt:
            continue
        gt_cls = cls_counts.most_common(1)[0][0]
        dominant_pred_tid = pred_track_for_gt[gt_tid].most_common(1)[0][0]
        pred_cls = pred_track_classes.get(dominant_pred_tid)
        if pred_cls is None:
            continue
        track_total += 1
        if pred_cls == gt_cls:
            track_correct += 1
            tp_by_cls[gt_cls] += 1
        else:
            fp_by_cls[pred_cls] += 1
            fn_by_cls[gt_cls] += 1

    f1_values: list[float] = []
    for cls in VEHICLE_CLASSES:
        tp, fp, fn = tp_by_cls[cls], fp_by_cls[cls], fn_by_cls[cls]
        if tp + fp + fn == 0:
            continue
        denom = 2 * tp + fp + fn
        f1_values.append((2 * tp / denom) if denom else 0.0)

    def recall_entry(entry: dict[str, int]) -> dict[str, Any]:
        gt_n = entry["gt"]
        return {
            "gt": gt_n,
            "matched": entry["matched"],
            "recall": (entry["matched"] / gt_n) if gt_n > 0 else None,
        }

    return {
        "m1_priority_recall_by_touched_bottom": {
            "touched_bottom": recall_entry(prio_recall_stats[True]),
            "not_touched_bottom": recall_entry(prio_recall_stats[False]),
        },
        "m2_priority_plate_recall_by_touched_bottom": {
            "touched_bottom": recall_entry(plate_recall_stats[True]),
            "not_touched_bottom": recall_entry(plate_recall_stats[False]),
        },
        "frame_confusion_rates": {
            "truck_to_bus": confusion_rate("truck", "bus"),
            "bus_to_truck": confusion_rate("bus", "truck"),
        },
        "track_classification": {
            "tracks_evaluated": track_total,
            "accuracy": (track_correct / track_total) if track_total > 0 else None,
            "macro_f1": (sum(f1_values) / len(f1_values)) if f1_values else None,
        },
        "plate_layout_accuracy": (layout_correct / layout_total) if layout_total > 0 else None,
    }


def compute_background_fpr(
    predictions: list[dict[str, Any]],
    *,
    duration_sec: float | None = None,
) -> dict[str, Any]:
    """Compute false display / false lock rates per hour on vehicle-free background clips (§7.1)."""
    frame_rows = [row.to_dict() if hasattr(row, "to_dict") else row for row in predictions]
    timestamps = [float(row["timestamp_sec"]) for row in frame_rows if row.get("timestamp_sec") is not None]
    if duration_sec is None:
        duration_sec = (max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else 0.0
    duration_hours = float(duration_sec) / 3600.0 if duration_sec > 0 else 0.0

    false_display_track_ids: set[int] = set()
    false_display_frames = 0
    false_lock_events = 0
    for row in frame_rows:
        frame_displayed = False
        for ev in row.get("events", []):
            if isinstance(ev, dict):
                false_lock_events += 1
        for v in row.get("vehicles", []):
            if not isinstance(v, dict):
                continue
            conf_ok = v.get("plate_box_xyxy") is not None and float(v.get("plate_det_conf") or 0.0) >= 0.50
            text_ok = bool(v.get("plate_text"))
            locked = bool(v.get("is_locked"))
            if conf_ok or text_ok or locked:
                frame_displayed = True
                if v.get("track_id") is not None:
                    false_display_track_ids.add(int(v["track_id"]))
        if frame_displayed:
            false_display_frames += 1

    return {
        "duration_sec": float(duration_sec),
        "duration_hours": duration_hours,
        "false_display_tracks": len(false_display_track_ids),
        "false_display_frames": false_display_frames,
        "false_locks": false_lock_events,
        "false_display_per_hour": (len(false_display_track_ids) / duration_hours) if duration_hours > 0 else None,
        "false_locks_per_hour": (false_lock_events / duration_hours) if duration_hours > 0 else None,
    }
