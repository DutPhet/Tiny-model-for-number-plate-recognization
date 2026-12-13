from __future__ import annotations

import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.eval import benchmark_pipeline, eval_e2e_video, eval_models
from scripts.report import generate_report_figures


def test_ocr_layout_fallback_respects_labels_and_strict_cutoff(tmp_path):
    manifest = tmp_path / "labels.tsv"
    manifest.write_text("car.jpg\t30K12345\nother.jpg\t30K12345\tplate_2line\n", encoding="utf-8")
    rows = eval_models._read_ocr_manifest(manifest, None)
    assert eval_models._ocr_layout(rows[0][2], (50, 109), "aspect") == "plate_2line"
    assert eval_models._ocr_layout(rows[0][2], (50, 110), "aspect") == "plate_1line"
    assert eval_models._ocr_layout(rows[0][2], (50, 70), "single") == "plate_1line"
    assert eval_models._ocr_layout(rows[1][2], (48, 224), "aspect") == "plate_2line"
    assert eval_models._ocr_layout("plate_1line", (50, 60), "aspect") == "plate_1line"


def test_yolo_ap_profile_keeps_low_scores_and_separate_classes():
    # Four candidates including two coincident boxes of different classes.
    output = np.array([[[20, 20, 50, 80], [20, 20, 50, 80], [10] * 4, [10] * 4,
                        [.9, 0, .01, .002], [0, .8, 0, 0]]], dtype=np.float32)
    detector = SimpleNamespace(input_hw=(100, 100), backend=SimpleNamespace(run=lambda _: output))
    dets = eval_models._yolo_ap_detections(detector, np.zeros((100, 100, 3), np.uint8), 2, .001)
    assert [d.cls_id for d in dets] == [0, 1, 0, 0]


def test_compute_detection_metrics_reports_map_ap_and_aggregate_scores():
    truth = [{"boxes": [[0, 0, 10, 10]], "classes": [0]}]
    predicted = [{"boxes": [[0, 0, 10, 10]], "classes": [0], "scores": [0.9]}]
    metrics = eval_models.compute_detection_metrics(truth, predicted, ["car"])
    assert metrics["map50"] == 1.0
    assert metrics["map50_95"] == 1.0
    assert metrics["per_class"]["car"]["ap50"] == 1.0
    assert (metrics["precision"], metrics["recall"], metrics["f1"]) == (1.0, 1.0, 1.0)


def test_compute_ocr_metrics_splits_layouts_cer_regex_and_confusions():
    metrics = eval_models.compute_ocr_metrics(
        ["30K12345", "29A12345"], ["30K12345", "29A1234S"],
        ["plate_1line", "plate_2line"], rules={"province_check": "off"},
    )
    assert metrics["exact_match_accuracy"] == 0.5
    assert metrics["cer"] == 1 / 16
    assert metrics["regex_valid_rate"] == 0.5
    assert metrics["layout_metrics"]["plate_1line"]["exact_match_accuracy"] == 1.0
    assert metrics["layout_metrics"]["plate_2line"]["exact_match_accuracy"] == 0.0
    assert metrics["character_confusions"][0] == {"ground_truth": "5", "prediction": "S", "count": 1}
    assert eval_models.levenshtein_distance("AB", "A") == 1


def test_recall_at_iou_processes_predictions_by_descending_confidence():
    truth = [{"boxes": [[0, 0, 10, 10], [8, 0, 18, 10]], "classes": [0, 0]}]
    predictions = [{
        "boxes": [[4, 0, 14, 10], [0, 0, 10, 10]],
        "classes": [0, 0], "scores": [0.1, 0.9],
    }]
    assert eval_models._recall_at_iou(truth, predictions, 0.3) == 1.0


class _StubPipeline:
    def __init__(self):
        self.vehicle_detector = SimpleNamespace(detect=lambda *_args, **_kwargs: None)
        self.tracker = SimpleNamespace(step=lambda *_args, **_kwargs: None)
        self.worker = SimpleNamespace(
            plate_detector=SimpleNamespace(detect_batch=lambda *_args, **_kwargs: None),
            plate_recognizer=SimpleNamespace(recognize_batch=lambda *_args, **_kwargs: None),
        )
        self.calls = 0

    def process_frame(self, frame, ts, sync=False):
        self.vehicle_detector.detect(frame)
        self.tracker.step()
        self.worker.plate_detector.detect_batch([])
        self.worker.plate_recognizer.recognize_batch([])
        self.calls += 1
        return SimpleNamespace(
            tracks=[{"track_id": 7, "is_locked": True, "plate_text": "30K12345",
                     "vehicle_class": "car"}],
            timing_ms={"m1": 1.0, "tracker": 0.4, "reader": 0.5, "total": 2.0},
        )

    def shutdown(self):
        pass


def test_eval_e2e_video_matrix_uses_stub_runtime_and_writes_json(monkeypatch, tmp_path):
    truth_path = tmp_path / "videos.json"
    truth_path.write_text(json.dumps({"videos": [{
        "video_path": "unused.mp4", "expected_plates": [{"plate": "30K12345", "vehicle_class": "car"}],
        "expected_count": 1,
    }]}), encoding="utf-8")
    monkeypatch.setattr(eval_e2e_video, "create_runtime_pipeline", lambda *_args: _StubPipeline())
    output = tmp_path / "e2e.json"
    assert eval_e2e_video.main([
        "--matrix", "--gt-json", str(truth_path), "--weights-dir", str(tmp_path),
        "--synthetic-frames", "3", "--json-out", str(output),
    ]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert len(payload["results"]) == 4
    assert all(row["final_voted_plate_f1"] == 1.0 for row in payload["results"])
    assert all(row["vehicle_class_accuracy"] == 1.0 for row in payload["results"])


def test_benchmark_pipeline_matrix_runs_synthetic_frames_with_runtime_stage_timing(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark_pipeline, "create_runtime_pipeline", lambda *_args: _StubPipeline())
    monkeypatch.setattr(
        benchmark_pipeline, "_environment",
        lambda providers: {"cpu_count": 1, "onnxruntime_version": "stub", "selected_provider": list(providers)},
    )
    monkeypatch.setattr(benchmark_pipeline, "_peak_rss_mb", lambda: 1.0)
    output = tmp_path / "benchmark.json"
    assert benchmark_pipeline.main([
        "--mode", "pipeline", "--matrix", "--provider", "cpu", "--weights-dir", str(tmp_path),
        "--warmup", "1", "--frames", "2", "--synthetic-frames", "3",
        "--resolution", "64x48", "--json-out", str(output),
    ]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert len(payload["results"]) == 4
    assert all(row["frames"] == 2 and row["fps"] > 0 for row in payload["results"])
    assert all({"m1", "track", "m2", "m3"} <= set(row["stage_latency_ms"]) for row in payload["results"])
    assert all({"m1", "m2", "m3"} <= set(row["model_providers"]) for row in payload["results"])
    assert payload["selected_provider"] == payload["environment"]["selected_provider"]
    assert payload["environment"]["cpu_count"]
    assert payload["environment"]["onnxruntime_version"]


def _evaluation_args(task: str, argv: list[str]):
    return eval_models.build_parser().parse_args(["--task", task, *argv])


def test_eval_models_evaluate_m1_and_m3_with_runtime_stubs(monkeypatch, tmp_path):
    import edge_alpr.detect.vehicle as vehicle_module
    import edge_alpr.plate.ocr as ocr_module

    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    m1_weights = weights_dir / "m1.onnx"
    m3_weights = weights_dir / "m3.onnx"
    for path in (m1_weights, m3_weights):
        path.write_bytes(b"stub")

    image = np.full((40, 40, 3), 120, dtype=np.uint8)
    data_root = tmp_path / "detection"
    (data_root / "images" / "val").mkdir(parents=True)
    (data_root / "labels" / "val").mkdir(parents=True)
    assert __import__("cv2").imwrite(str(data_root / "images" / "val" / "car.png"), image)
    (data_root / "labels" / "val" / "car.txt").write_text("2 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    data_yaml = data_root / "data.yaml"
    data_yaml.write_text("path: .\nval: images/val\n", encoding="utf-8")

    class M1Stub:
        def __init__(self, _cfg, model_path=None):
            assert Path(model_path) == m1_weights
            self.backend = SimpleNamespace(meta=SimpleNamespace(arch="dfine"))

        def detect(self, _image):
            return [SimpleNamespace(box_xyxy=np.asarray([10, 10, 30, 30]), cls_id=2, score=0.99)]

    monkeypatch.setattr(vehicle_module, "VehicleDetector", M1Stub)
    m1_result = eval_models.evaluate(_evaluation_args("m1", [
        "--data", str(data_yaml), "--weights", str(m1_weights), "--split", "val",
    ]))
    assert m1_result["metrics"]["arch"] == "dfine"
    assert m1_result["metrics"]["map50"] == 1.0

    ocr_image = tmp_path / "ocr.png"
    assert __import__("cv2").imwrite(str(ocr_image), image)
    manifest = tmp_path / "ocr.tsv"
    manifest.write_text(f"{ocr_image.name}\t30K12345\tplate_1line\tvideo-01\n", encoding="utf-8")
    seen_ocr_predictions = []

    class M3Stub:
        def __init__(self, _cfg, model_path=None):
            assert Path(model_path) == m3_weights
            self.arch = "ppocr"
            self.backend = SimpleNamespace(close=lambda: None)

        def recognize_batch(self, _inputs):
            return [SimpleNamespace(clean_text=None)]

    real_ocr_metrics = eval_models.compute_ocr_metrics

    def capture_ocr_predictions(labels, predictions, layouts, rules):
        seen_ocr_predictions.extend(predictions)
        return real_ocr_metrics(labels, predictions, layouts, rules)

    monkeypatch.setattr(ocr_module, "PlateRecognizer", M3Stub)
    monkeypatch.setattr(eval_models, "compute_ocr_metrics", capture_ocr_predictions)
    m3_result = eval_models.evaluate(_evaluation_args("m3", [
        "--manifest", str(manifest), "--weights", str(m3_weights),
    ]))
    assert seen_ocr_predictions == [""]
    assert m3_result["metrics"]["sample_count"] == 1

def test_benchmark_models_mode_supports_include_comparison(monkeypatch, tmp_path):
    weights = tmp_path / "stub.onnx"
    weights.write_bytes(b"stub")

    def model_runner(case, _weights_dir, _provider):
        return (lambda _batch: None), SimpleNamespace(backend=SimpleNamespace(close=lambda: None)), weights, (8, 8)

    monkeypatch.setattr(benchmark_pipeline, "_model_runner", model_runner)
    monkeypatch.setattr(benchmark_pipeline, "_environment", lambda providers: {"selected_provider": list(providers)})
    monkeypatch.setattr(benchmark_pipeline, "_peak_rss_mb", lambda: 1.0)
    output = tmp_path / "models.json"
    assert benchmark_pipeline.main([
        "--mode", "models", "--providers", "cpu", "--include-comparison",
        "--warmup", "0", "--frames", "1", "--json-out", str(output),
    ]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    cases = {row["model"] for row in payload["results"]}
    assert {"m1_dfine", "m3_lprnet"} <= cases
    assert payload["selected_provider"] == payload["environment"]["selected_provider"] == ["cpu"]


def test_benchmark_pipeline_weights_and_cli_argument_contracts(tmp_path):
    traffic_cfg = {
        "app": {"mode": "traffic"}, "m1": {}, "m2": {}, "m3": {},
    }
    assert [path.name for path in benchmark_pipeline._weight_paths(traffic_cfg, tmp_path)] == [
        "vehicle_yolo11n.onnx", "plate_yolo11n.onnx", "plate_rec_ppocrv5.onnx",
    ]
    with pytest.raises(SystemExit, match="cannot be used together"):
        benchmark_pipeline.main([
            "--mode", "pipeline", "--video", "clip.mp4", "--synthetic-frames", "0",
        ])
    with pytest.raises(SystemExit, match="use --provider"):
        benchmark_pipeline.main([
            "--mode", "pipeline", "--providers", "cpu", "--synthetic-frames", "1",
            "--warmup", "0", "--frames", "1",
        ])


def _real_pipeline_factory(sync_calls, model_calls):
    from copy import deepcopy

    from edge_alpr.pipeline import TrafficPipeline

    def factory(cfg, rules, weights_dir, _provider):
        from edge_alpr.types import Detection

        class VehicleStub:
            def detect(self, _frame):
                model_calls["m1"] += 1
                return [Detection((30, 20, 290, 225), score=0.99, cls_id=0)]

        class PlateStub:
            def detect_batch(self, rois):
                model_calls["m2"] += 1
                found = []
                for roi in rois:
                    height, width = roi.shape[:2]
                    box = (width * 0.25, height * 0.62, width * 0.75, height * 0.82)
                    found.append([Detection(box, score=0.99, cls_id=0)])
                return found

        class OcrStub:
            def recognize_batch(self, inputs):
                model_calls["m3"] += 1
                from edge_alpr.plate.ocr import OcrDecodeResult

                return [OcrDecodeResult(
                    raw_text="30K12345", clean_text="30K12345", conf_mean=0.99,
                    conf_min=0.99, char_confs=(0.99,) * 8,
                ) for _ in inputs]

        cfg = deepcopy(cfg)
        cfg["camera"]["capture_polygon"] = [[0, 0], [1, 0], [1, 1], [0, 1]]
        cfg["tracker"]["min_hits"] = 1
        cfg["voting"].update({
            "min_sharpness": 0.0, "min_ocr_conf_mean": 0.5, "lock_min_votes": 1,
            "lock_avg_mean_thresh": 0.5, "lock_avg_min_thresh": 0.5, "vote_min_gap_sec": 0.0,
        })
        pipeline = TrafficPipeline(
            cfg, rules, vehicle_detector=VehicleStub(), plate_detector=PlateStub(),
            plate_recognizer=OcrStub(),
            weights_dir=weights_dir, enable_worker=False,
        )
        original_process_frame = pipeline.process_frame

        def observed_process_frame(frame_bgr, ts=None, *, sync=False):
            sync_calls.append(bool(sync))
            return original_process_frame(frame_bgr, ts, sync=sync)

        pipeline.process_frame = observed_process_frame
        return pipeline

    return factory


def _colorful_frames(count: int, resolution=(64, 48)):
    width, height = resolution
    rng = np.random.default_rng(17)
    for index in range(count):
        yield rng.integers(0, 256, (height, width, 3), dtype=np.uint8), index / 30.0


def test_eval_e2e_video_uses_real_traffic_pipeline_and_sync(monkeypatch, tmp_path):
    from collections import Counter

    sync_calls = []
    model_calls = Counter()
    monkeypatch.setattr(eval_e2e_video, "create_runtime_pipeline", _real_pipeline_factory(sync_calls, model_calls))
    monkeypatch.setattr(
        eval_e2e_video, "iter_video_frames", lambda *_args, **_kwargs: _colorful_frames(2, (320, 240))
    )
    truth_path = tmp_path / "truth.json"
    truth_path.write_text(json.dumps({"videos": [{
        "video_path": "missing-video.mp4",
        "expected_plates": [{"plate": "30K12345", "vehicle_class": "car"}],
        "expected_count": 1,
    }]}), encoding="utf-8")
    output = tmp_path / "real-e2e.json"
    assert eval_e2e_video.main([
        "--config", "configs/config.yaml", "--gt-json", str(truth_path),
        "--weights-dir", str(tmp_path), "--synthetic-frames", "2", "--json-out", str(output),
    ]) == 0
    result = json.loads(output.read_text(encoding="utf-8"))["results"][0]
    assert sync_calls == [True, True]
    assert all(model_calls[name] > 0 for name in ("m1", "m2", "m3"))
    assert result["videos"][0]["track_count"] == 1
    assert result["plate_exact_match_rate"] == 1.0
    assert result["vehicle_class_accuracy"] == 1.0
    assert result["fps"] > 0 and result["wall_fps"] > 0
    assert result["videos"][0]["stage_latency_ms"]["total"]["mean"] > 0


def test_benchmark_pipeline_hooks_real_traffic_pipeline_worker_models(monkeypatch, tmp_path):
    from collections import Counter

    sync_calls = []
    model_calls = Counter()
    monkeypatch.setattr(
        benchmark_pipeline, "create_runtime_pipeline", _real_pipeline_factory(sync_calls, model_calls)
    )
    monkeypatch.setattr(
        benchmark_pipeline, "iter_video_frames", lambda *_args, **_kwargs: _colorful_frames(1, (320, 240))
    )
    monkeypatch.setattr(
        benchmark_pipeline, "_environment", lambda providers: {"selected_provider": list(providers)}
    )
    monkeypatch.setattr(benchmark_pipeline, "_peak_rss_mb", lambda: 1.0)
    output = tmp_path / "real-benchmark.json"
    assert benchmark_pipeline.main([
        "--mode", "pipeline", "--config", "configs/config.yaml", "--provider", "cpu",
        "--weights-dir", str(tmp_path), "--warmup", "0", "--frames", "1",
        "--synthetic-frames", "1", "--resolution", "320x240", "--json-out", str(output),
    ]) == 0
    row = json.loads(output.read_text(encoding="utf-8"))["results"][0]
    assert sync_calls == [True]
    assert all(model_calls[name] > 0 for name in ("m1", "m2", "m3"))
    assert {"m1", "m2", "m3"} <= set(row["model_providers"])
    assert {"m1", "track", "m2", "m3"} <= set(row["stage_latency_ms"])


def test_pipeline_evaluators_propagate_internal_typeerror(monkeypatch, tmp_path):
    class BrokenPipeline:
        def __init__(self):
            self.calls = 0

        def process_frame(self, frame, timestamp=None, *, sync=False):
            self.calls += 1
            raise TypeError("inference implementation error")

        def shutdown(self):
            pass

    frames = lambda *_args, **_kwargs: _colorful_frames(1, (320, 240))
    monkeypatch.setattr(eval_e2e_video, "iter_video_frames", frames)
    broken = BrokenPipeline()
    with pytest.raises(TypeError, match="inference implementation error"):
        eval_e2e_video._evaluate_video(
            {"video_path": "unused.mp4", "expected_plates": []},
            {"inference": {}, "plate_rules": {}}, weights_dir=tmp_path, provider="cpu",
            max_frames=None, synthetic_frames=1, resolution=(320, 240),
            pipeline_factory=lambda *_args: broken,
        )
    assert broken.calls == 1

    monkeypatch.setattr(
        benchmark_pipeline, "_single_variant",
        lambda *_args: [{"name": "stub", "config_source": "stub", "inference": {"app": {"mode": "traffic"}},
                         "plate_rules": {}}],
    )
    monkeypatch.setattr(benchmark_pipeline, "iter_video_frames", frames)
    benchmark_broken = BrokenPipeline()
    args = SimpleNamespace(
        weights_dir=tmp_path, rules=Path("configs/plate_rules.yaml"), provider="cpu", config=Path("stub.yaml"),
        matrix=False, resolution="320x240", synthetic_frames=1, warmup=0, frames=1, video=None,
    )
    with pytest.raises(TypeError, match="inference implementation error"):
        benchmark_pipeline.benchmark_pipeline(args, pipeline_factory=lambda *_args: benchmark_broken)
    assert benchmark_broken.calls == 1


def test_report_pipeline_plot_uses_track_stage_instead_of_other(monkeypatch):
    class Axis:
        def __init__(self):
            self.bars = []
        def bar(self, x, values, **kwargs):
            self.bars.append((kwargs.get("label"), list(values)))
        def set(self, **kwargs): pass
        def set_xticks(self, *args, **kwargs): pass
        def margins(self, **kwargs): pass
        def legend(self, *args, **kwargs): pass
        def grid(self, *args, **kwargs): pass
    class Plot:
        def subplots(self, *args, **kwargs):
            self.axes = [Axis(), Axis()]
            return object(), self.axes

    plot = Plot()
    monkeypatch.setattr(generate_report_figures, "_load_json", lambda _path: {
        "results": [{
            "configuration": "YOLO+PP-OCR",
            "stage_latency_ms": {
                "m1": {"mean": 1.0}, "track": {"mean": 4.0},
                "m2": {"mean": 2.0}, "m3": {"mean": 3.0},
            },
            "latency_ms": {"mean": 10.0}, "fps": 100.0,
        }]
    })
    saved = []
    monkeypatch.setattr(generate_report_figures, "_save_figure", lambda _plt, _fig, name: saved.append(name))
    assert generate_report_figures._plot_pipeline(plot) == ["pipeline_latency_matrix.png", "e2e_stage_latency.png"]
    assert ("Tracker", [4.0]) in plot.axes[0].bars
    assert saved == ["pipeline_latency_matrix.png", "e2e_stage_latency.png"]
