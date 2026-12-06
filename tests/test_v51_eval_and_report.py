from __future__ import annotations

import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import benchmark_pipeline, eval_e2e_video, eval_models, generate_report_artifacts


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


def test_compute_classification_metrics_returns_four_class_confusion_matrix():
    truth = [0, 1, 2, 3]
    predicted = [0, 1, 1, 3]
    names = ["car", "motorcycle", "truck", "bus"]
    metrics = eval_models.compute_classification_metrics(truth, predicted, names)
    assert metrics["top1_accuracy"] == 0.75
    assert len(metrics["per_class"]) == 4
    assert np.asarray(metrics["confusion_matrix"]["counts"]).shape == (4, 4)
    assert metrics["per_class"]["truck"]["f1"] == 0.0


def test_classification_metrics_count_out_of_contract_predictions_as_false_negatives():
    from scripts.eval.metrics import classification_metrics

    for calculate in (classification_metrics, eval_models.compute_classification_metrics):
        metrics = calculate([0, 0], [0, -1], ["white", "black"])
        white = metrics["per_class"]["white"]
        assert white["support"] == 2
        assert white["recall"] == 0.5
        assert white["f1"] == pytest.approx(2 / 3)
        assert metrics["top1_accuracy"] == 0.5
        if calculate is classification_metrics:
            assert metrics["weighted_f1"] == pytest.approx(2 / 3)
        assert np.asarray(metrics["confusion_matrix"]["counts"]).sum() == 1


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
        "m4": {},
    }
    assert [path.name for path in benchmark_pipeline._weight_paths(traffic_cfg, tmp_path)] == [
        "vehicle_yolo11n.onnx", "plate_yolo11n.onnx", "plate_rec_ppocrv5.onnx",
    ]
    security_cfg = {"app": {"mode": "security"}, "m4": {"model_path": "custom-face.onnx"}}
    assert [path.name for path in benchmark_pipeline._weight_paths(security_cfg, tmp_path)] == [
        "custom-face.onnx",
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


def test_security_config_is_preserved_by_benchmark_and_forced_to_traffic_by_e2e(monkeypatch, tmp_path):
    import yaml

    source_config = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    source_config["app"]["mode"] = "security"
    security_config_path = tmp_path / "security.yaml"
    security_config_path.write_text(yaml.safe_dump(source_config), encoding="utf-8")
    rules_path = Path("configs/plate_rules.yaml")

    single_variant = eval_e2e_video._single_variant(security_config_path, tmp_path, rules_path)
    assert single_variant[0]["inference"]["app"]["mode"] == "security"

    truth_path = tmp_path / "security-truth.json"
    truth_path.write_text(json.dumps({"videos": [{"video_path": "ignored.mp4", "expected_plates": []}]}), encoding="utf-8")
    e2e_args = eval_e2e_video.build_parser().parse_args([
        "--config", str(security_config_path), "--gt-json", str(truth_path),
        "--weights-dir", str(tmp_path), "--synthetic-frames", "1", "--json-out", str(tmp_path / "e2e.json"),
    ])
    e2e_modes = []

    def traffic_factory(cfg, *_args):
        e2e_modes.append(cfg["app"]["mode"])
        return _StubPipeline()

    eval_e2e_video.run_evaluation(e2e_args, pipeline_factory=traffic_factory)
    assert e2e_modes == ["traffic"]

    face_weights = tmp_path / "face_yolo11n.onnx"
    face_weights.write_bytes(b"face")
    for name in (
        "vehicle_yolo11n.onnx", "plate_yolo11n.onnx", "plate_rec_ppocrv5.onnx",
    ):
        (tmp_path / name).write_bytes(b"traffic-weight-that-security-must-ignore")
    pipeline_modes = []

    class FaceDetectorStub:
        def __init__(self):
            self.backend = SimpleNamespace(
                session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
            )
            self.calls = 0

        def detect_frame(self, _frame):
            self.calls += 1
            return []

    class SecurityPipelineStub:
        def __init__(self, cfg):
            pipeline_modes.append(cfg["app"]["mode"])
            self.face_detector = FaceDetectorStub()

        def process_frame(self, _frame, _timestamp=None):
            self.face_detector.detect_frame(_frame)
            return SimpleNamespace(timing_ms={"m4": 1.0})

        def shutdown(self):
            pass

    monkeypatch.setattr(
        benchmark_pipeline, "_environment",
        lambda providers: {"selected_provider": list(providers)},
    )
    monkeypatch.setattr(benchmark_pipeline, "_peak_rss_mb", lambda: 1.0)
    monkeypatch.setattr(
        benchmark_pipeline, "iter_video_frames", lambda *_args, **_kwargs: _colorful_frames(1, (32, 24))
    )
    benchmark_args = SimpleNamespace(
        weights_dir=tmp_path, rules=rules_path, provider="cpu", config=security_config_path,
        matrix=False, resolution="32x24", synthetic_frames=1, warmup=0, frames=1, video=None,
    )
    payload = benchmark_pipeline.benchmark_pipeline(
        benchmark_args, pipeline_factory=lambda cfg, *_args: SecurityPipelineStub(cfg)
    )
    row = payload["results"][0]
    assert pipeline_modes == ["security"]
    assert row["model_providers"] == {"m4": "CPUExecutionProvider"}
    assert row["weights_mb"] == pytest.approx(len(b"face") / (1024 * 1024))
    assert payload["weights_total_mb"] == row["weights_mb"]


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


def _model_document(task: str) -> dict:
    if task == "m1":
        return {"metrics": {"task": "m1", "map50": 0.8, "map50_95": 0.6,
                            "precision": 0.8, "recall": 0.7, "f1": 0.74,
                            "weights_mb": 2.0, "latency_ms": {"mean": 4.0},
                            "per_class": {"car": {"ap50": 0.8}, "bus": {"ap50": 0.7}}}}
    return {"metrics": {"task": "m3", "exact_match_accuracy": 0.9, "cer": 0.02,
                        "regex_valid_rate": 0.95, "weights_mb": 3.0, "latency_ms": {"mean": 5.0},
                        "layout_metrics": {
                            "plate_1line": {"exact_match_accuracy": 0.95, "cer": 0.01},
                            "plate_2line": {"exact_match_accuracy": 0.8, "cer": 0.05},
                        }}}


def test_generate_report_artifacts_writes_partial_tables_and_four_figures(tmp_path):
    pytest.importorskip("matplotlib")
    m1_yolo = tmp_path / "m1_yolo.json"
    m1_dfine = tmp_path / "m1_dfine.json"
    m3_ppocr = tmp_path / "m3_ppocr.json"
    m3_lprnet = tmp_path / "m3_lprnet.json"
    for path, value in ((m1_yolo, _model_document("m1")), (m1_dfine, _model_document("m1")),
                        (m3_ppocr, _model_document("m3")), (m3_lprnet, _model_document("m3"))):
        path.write_text(json.dumps(value), encoding="utf-8")
    e2e = tmp_path / "e2e.json"
    e2e.write_text(json.dumps({"results": [
        {"configuration": f"combo_{index}", "plate_exact_match_rate": 0.8 + index * 0.03,
         "final_voted_plate_precision": 0.85, "final_voted_plate_recall": 0.8,
         "final_voted_plate_f1": 0.82, "vehicle_class_accuracy": 0.9,
         "fps": 20 + index, "frame_latency_ms": {"p95": 50 - index}, "count_abs_error": 0,
         "stage_latency_ms": {"m1": {"mean": 10}, "track": {"mean": 2}, "m2": {"mean": 5},
                              "m3": {"mean": 7}, "TOTAL": {"mean": 99}}}
        for index in range(4)
    ]}), encoding="utf-8")
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(json.dumps({
        "mode": "models", "frames_per_case": 17,
        "results": [{"model": "m1_yolo", "stage_latency_ms": {
            "m1": {"mean": 4}, "total": {"mean": 80}, "fps": {"mean": 200},
        }}],
    }), encoding="utf-8")
    output_dir = tmp_path / "report"
    assert generate_report_artifacts.main([
        "--m1-yolo", str(m1_yolo), "--m1-dfine", str(m1_dfine),
        "--m3-ppocr", str(m3_ppocr), "--m3-lprnet", str(m3_lprnet),
        "--e2e-matrix", str(e2e), "--benchmark", str(benchmark), "--out-dir", str(output_dir),
    ]) == 0
    for name in ("m1_comparison.md", "m1_comparison.csv", "m3_comparison.md", "m3_comparison.csv",
                 "e2e_2x2_matrix.md", "e2e_2x2_matrix.csv", "summary_report.md"):
        assert (output_dir / "tables" / name).is_file()
    for name in ("m1_per_class_ap.png", "m3_layout_comparison.png", "e2e_pareto_fps_accuracy.png", "e2e_stage_latency.png"):
        assert (output_dir / "figures" / name).stat().st_size > 0
    summary_path = output_dir / "tables" / "summary_report.md"
    summary = summary_path.read_text(encoding="utf-8")
    targets = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", summary)
    assert targets
    assert all((summary_path.parent / target).is_file() for target in targets)
    assert '"frames": 17' in summary
    stage_rows = generate_report_artifacts._stage_rows(
        json.loads(e2e.read_text(encoding="utf-8")), json.loads(benchmark.read_text(encoding="utf-8"))
    )
    stage_names = {name.lower() for _label, stages in stage_rows for name in stages}
    assert "total" not in stage_names and "fps" not in stage_names


def test_generate_report_artifacts_missing_inputs_no_plots_and_invalid_pareto(tmp_path):
    missing_output = tmp_path / "missing-report"
    assert generate_report_artifacts.main([
        "--m1-yolo", str(tmp_path / "absent.json"), "--out-dir", str(missing_output), "--no-plots",
    ]) == 0
    missing_summary = (missing_output / "tables" / "summary_report.md").read_text(encoding="utf-8")
    assert "No input metrics were supplied" in missing_summary
    assert "No figures were generated." in missing_summary
    assert not list((missing_output / "figures").glob("*.png"))

    pytest.importorskip("matplotlib")
    invalid_e2e = tmp_path / "invalid-e2e.json"
    invalid_e2e.write_text(json.dumps({"results": [
        {"configuration": "missing-fps", "plate_exact_match_rate": 0.9},
        {"configuration": "invalid-accuracy", "plate_exact_match_rate": 1.5, "fps": 10},
        {"configuration": "invalid-fps", "plate_exact_match_rate": 0.9, "fps": float("nan")},
    ]}), encoding="utf-8")
    invalid_output = tmp_path / "invalid-report"
    assert generate_report_artifacts.main([
        "--e2e-matrix", str(invalid_e2e), "--out-dir", str(invalid_output),
    ]) == 0
    assert not (invalid_output / "figures" / "e2e_pareto_fps_accuracy.png").exists()
