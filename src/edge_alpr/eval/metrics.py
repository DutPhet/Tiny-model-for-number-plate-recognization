"""Các hàm tính chỉ số nghiệm thu theo §7.1 (M1, M2, M3, Tracking, E2E)."""

from __future__ import annotations

from typing import Any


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
    dup_locked_text_count = 0

    for frame in frame_rows:
        frame_ts = float(frame.get("timestamp_sec", 0.0))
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
        "unsupported_format_count": unsupported_format_count,
    }
