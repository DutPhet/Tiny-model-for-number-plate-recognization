from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.eval.eval_pipeline import main as eval_pipeline_main
from scripts.eval.generate_report_assets import main as report_main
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
    payload = json.loads((out_dir / "metrics" / "eval_pipeline_traffic.json").read_text(encoding="utf-8"))
    assert payload["unique_vehicle_tracks"] == 1
    assert payload["locked_track_ratio"] == 1.0
    assert payload["time_to_lock_frames"]["mean"] == 1
    assert (out_dir / "tables" / "eval_pipeline_traffic.csv").is_file()


def _model_result(task: str) -> dict:
    if task in {"m1", "m2", "m4"}:
        return {
            "task": task, "precision": 0.9, "recall": 0.8, "f1": 0.84,
            "map50": 0.8, "map50_95": 0.65,
            "per_class": {"car": {"precision": 0.9, "recall": 0.8, "f1": 0.84, "ap50": 0.8}},
            "confusion_matrix": {"labels": ["car", "background"], "counts": [[8, 2], [1, 0]],
                                 "normalized_percent": [[80, 20], [100, 0]]},
        }
    if task == "m3":
        return {"task": "m3", "exact_match_accuracy": 0.8, "cer": 0.04,
                "layout_metrics": {"plate_1line": {"exact_match_accuracy": 0.85, "cer": 0.03},
                                   "plate_2line": {"exact_match_accuracy": 0.7, "cer": 0.08}},
                "rule_rejections": {"no_template": 2, "unsupported_format": 1, "province_unknown": 1}}
    raise ValueError(f"Unsupported evaluation task: {task}")


def test_report_generator_creates_full_figure_set_from_available_metrics(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics"
    metrics.mkdir(parents=True)
    (metrics / "eval_models.json").write_text(json.dumps({"models": {task: _model_result(task) for task in ("m1", "m2", "m3", "m4")}}), encoding="utf-8")
    rows = []
    for task in ("m1", "m2", "m3", "m4"):
        batches = (1, 2, 4, 8) if task in {"m2", "m3"} else (1,)
        for provider in ("cpu", "cuda"):
            for batch in batches:
                rows.append({"model": task, "provider": provider, "batch": batch, "mean_ms": 8 / batch,
                             "std_ms": 0.2, "p50_ms": 7.8 / batch, "p95_ms": 8.5 / batch, "p99_ms": 9 / batch,
                             "samples_per_sec": batch * 120, "batches_per_sec": 120, "file_mb": 2.0})
    (metrics / "benchmark_runtime.json").write_text(json.dumps({"hardware": {"os": "test", "cpu": "test cpu", "cpu_count": 4,
        "ram_total_gb": 8, "gpu": ["test gpu"], "python": "3.x", "onnxruntime": "test",
        "available_execution_providers": ["CPUExecutionProvider", "CUDAExecutionProvider"]}, "results": rows}), encoding="utf-8")
    for mode in ("traffic", "security"):
        (metrics / f"eval_pipeline_{mode}.json").write_text(json.dumps({"mode": mode, "frame_count": 4,
            "fps": {"mean": 25, "p5": 20, "p95": 30},
            "latency_ms": {"m1": {"mean_ms": 4}, "tracker": {"mean_ms": 1},
                           "reader": {"mean_ms": 3}, "m4": {"mean_ms": 5}, "total": {"mean_ms": 8}},
            "privacy": {"mean_laplacian_reduction_percent": 70}}), encoding="utf-8")
    assert report_main(["--out-dir", str(tmp_path)]) == 0
    expected = {
        "cm_m1_vehicle.png", "m1_m2_m4_map_per_class.png",
        "m3_ocr_breakdown.png", "benchmark_cpu_vs_gpu.png", "benchmark_batch_scaling.png",
        "pipeline_latency_breakdown.png",
    }
    figures = {path.name for path in (tmp_path / "figures").glob("*.png")}
    assert expected <= figures
    assert (tmp_path / "REPORT_SUMMARY.md").is_file()
    assert (tmp_path / "tables" / "model_metrics.csv").is_file()
