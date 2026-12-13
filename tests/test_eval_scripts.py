from __future__ import annotations

import json
from pathlib import Path

from scripts.eval.eval_pipeline import main as eval_pipeline_main
from scripts.eval.metrics import (
    box_iou,
    character_error_rate,
    detection_confusion_matrix,
    detection_metrics,
    _match_frame_boxes,
    compute_background_fpr,
    compute_classification_metrics,
    compute_e2e_metrics,
    compute_tracking_metrics,
)


def test_iou_ap_and_background_confusion_metrics() -> None:
    assert box_iou((0, 0, 10, 10), (5, 5, 15, 15)) == 25 / 175
    truth = [
        {"boxes": [[0, 0, 10, 10], [20, 20, 30, 30]], "classes": [0, 1]},
    ]
    prediction = [
        {"boxes": [[0, 0, 10, 10], [0, 0, 10, 10]], "classes": [0, 0], "scores": [0.9, 0.2]},
    ]
    result = detection_metrics(truth, prediction, ["car", "bus"])
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1"] == 0.5
    assert result["per_class"]["car"]["ap50"] == 1.0
    assert result["confusion_matrix"]["labels"] == ["car", "bus", "background"]
    assert result["confusion_matrix"]["counts"] == [[1, 0, 0], [0, 0, 1], [1, 0, 0]]
    standalone = detection_confusion_matrix(truth, prediction, ["car", "bus"])
    assert standalone["counts"] == result["confusion_matrix"]["counts"]


def test_ocr_cer_metric() -> None:
    assert character_error_rate("30A12345", "30A1234S") == 1 / 8


def test_eval_pipeline_reads_cli_jsonl_and_writes_metrics(tmp_path: Path) -> None:
    source = tmp_path / "sample.jsonl"
    records = [
        {"mode": "traffic", "frame_idx": 1, "timestamp_sec": 0.0, "fps": 0,
         "timing_ms": {"m1": 4.0, "tracker": 1.0, "reader": 2.0, "total": 7.0},
         "tracks": [{"track_id": 4, "vehicle_class": "car",
                     "plate_expected": True, "plate_text": "30A12345", "raw_text": "30A12345", "is_locked": False}]},
        {"mode": "traffic", "frame_idx": 2, "timestamp_sec": 0.04, "fps": 25,
         "timing_ms": {"m1": 5.0, "tracker": 1.5, "reader": 3.0, "total": 9.5},
         "tracks": [{"track_id": 4, "vehicle_class": "car",
                     "plate_expected": True, "plate_text": "30A12345", "raw_text": "30A12345", "is_locked": True}]},
    ]
    source.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
    out_dir = tmp_path / "out"
    assert eval_pipeline_main(["--jsonl", str(source), "--out-dir", str(out_dir)]) == 0
    payload = json.loads((out_dir / "pipeline" / "eval_pipeline_traffic.json").read_text(encoding="utf-8"))
    assert payload["unique_vehicle_tracks"] == 1
    assert payload["locked_track_ratio"] == 1.0
    assert payload["time_to_lock_frames"]["mean"] == 1
    assert (out_dir / "tables" / "eval_pipeline_traffic.csv").is_file()





def test_match_frame_boxes_clamps_degenerate_box_dimensions() -> None:
    assert _match_frame_boxes([(2, 2, 1, 1)], [(2, 2, 1, 1)], 0.5) == []


def test_e2e_metrics_cover_kaplan_meier_censoring_and_duplicate_locks() -> None:
    truth = [
        {"track_id": 1, "plate_text": "30A12345", "plate_height_px": 30, "readable": True, "timestamp_sec": 0.0},
        {"track_id": 2, "plate_text": "29B12345", "plate_height_px": 30, "readable": True, "timestamp_sec": 0.0},
    ]
    predictions = [
        {"timestamp_sec": 0.0, "events": [], "vehicles": []},
        {"timestamp_sec": 2.0, "events": [
            {"track_id": 1, "plate_text": "30A12345", "lock_ts": 2.0},
            {"track_id": 1, "plate_text": "30A12345", "lock_ts": 2.0},
        ], "vehicles": [{"track_id": 1, "rejected_reason": "dup_locked_text"}]},
        {"timestamp_sec": 10.0, "events": [], "vehicles": []},
    ]
    metrics = compute_e2e_metrics(predictions, truth)
    assert metrics["lock_count"] == 1
    assert metrics["dup_locked_text_count"] == 1
    assert metrics["time_to_lock"]["median_sec"] == 2.0
    assert metrics["time_to_lock"]["p90_sec"] is None
    assert metrics["time_to_lock"]["observed_count"] == 1
    assert metrics["time_to_lock"]["censored_count"] == 1


def test_tracking_metrics_reuse_frame_matcher_and_count_id_switches() -> None:
    truth = [
        {"frame_id": 1, "timestamp_sec": 0.0, "vehicles": [{"track_id": 7, "box_xyxy": [0, 0, 10, 10]}]},
        {"frame_id": 2, "timestamp_sec": 1.0, "vehicles": [{"track_id": 7, "box_xyxy": [0, 0, 10, 10]}]},
    ]
    predictions = [
        {"frame_id": 1, "vehicles": [{"track_id": 10, "box_xyxy": [0, 0, 10, 10]}]},
        {"frame_id": 2, "vehicles": [{"track_id": 11, "box_xyxy": [0, 0, 10, 10]}]},
    ]
    metrics = compute_tracking_metrics(predictions, truth)
    assert metrics["id_switches"] == 1
    assert metrics["idf1"] == 0.5
    assert metrics["idtp"] == 1


def test_video_classification_metrics_preserve_touched_bottom_priority_recall() -> None:
    truth = [{"frame_id": 1, "vehicles": [
        {"track_id": 1, "vehicle_class": "motorcycle", "vehicle_box_xyxy": [0, 0, 250, 200],
         "touched_bottom": True, "readable": True, "plate_layout": "plate_1line"},
        {"track_id": 2, "vehicle_class": "car", "vehicle_box_xyxy": [300, 0, 400, 100],
         "touched_bottom": False},
    ]}]
    predictions = [{"frame_id": 1, "vehicles": [
        {"track_id": 10, "vehicle_class": "motorcycle", "vehicle_box_xyxy": [0, 0, 250, 200],
         "plate_box_xyxy": [20, 150, 80, 170], "plate_layout": "plate_1line"},
    ]}]
    metrics = compute_classification_metrics(predictions, truth, frame_width=1000)
    assert metrics["m1_priority_recall_by_touched_bottom"]["touched_bottom"] == {"gt": 1, "matched": 1, "recall": 1.0}
    assert metrics["m1_priority_recall_by_touched_bottom"]["not_touched_bottom"] == {"gt": 1, "matched": 0, "recall": 0.0}
    assert metrics["m2_priority_plate_recall_by_touched_bottom"]["touched_bottom"]["recall"] == 1.0


def test_background_fpr_counts_false_display_frames_tracks_and_locks() -> None:
    predictions = [
        {"timestamp_sec": 0.0, "events": [], "vehicles": [
            {"track_id": 5, "plate_box_xyxy": [1, 1, 5, 3], "plate_det_conf": 0.8, "plate_text": "30A12345"},
        ]},
        {"timestamp_sec": 3600.0, "events": [{"track_id": 5}], "vehicles": []},
    ]
    metrics = compute_background_fpr(predictions)
    assert metrics["false_display_tracks"] == 1
    assert metrics["false_display_frames"] == 1
    assert metrics["false_locks"] == 1
    assert metrics["false_display_per_hour"] == 1.0
    assert metrics["false_locks_per_hour"] == 1.0
