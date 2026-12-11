from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.eval.eval_pipeline import main as eval_pipeline_main
from scripts.eval.metrics import (
    box_iou,
    character_error_rate,
    classification_metrics,
    detection_confusion_matrix,
    detection_metrics,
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


def test_ocr_cer_and_classification_confusion_metrics() -> None:
    assert character_error_rate("30A12345", "30A1234S") == 1 / 8
    result = classification_metrics([0, 1, 1], [0, 0, 1], ["white", "black"],
                                    np.asarray([[0.8, 0.2], [0.6, 0.4], [0.1, 0.9]]))
    assert result["top1_accuracy"] == 2 / 3
    assert result["top3_accuracy"] == 1.0
    assert result["confusion_matrix"]["counts"] == [[1, 0], [1, 1]]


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


