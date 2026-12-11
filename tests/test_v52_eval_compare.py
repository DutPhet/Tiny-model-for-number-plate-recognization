from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.eval import eval_models, eval_pipeline_compare as compare


def test_ocr_raw_metrics_are_preserved_while_correction_improves_accuracy():
    truth = ["50S189780", "50A12045", "30K12345", "29A12345"]
    predictions = ["505189780", "S0A12O45", "30K12345", "29A1234S"]
    layouts = ["plate_2line", "plate_1line", "plate_1line", "plate_2line"]
    rules = {"province_check": "off"}
    metrics = eval_models.compute_ocr_metrics(truth, predictions, layouts, rules)
    disabled = eval_models.compute_ocr_metrics(
        truth, predictions, layouts, {**rules, "ocr_confusion_correction": {"enabled": False}},
    )
    assert {k: v for k, v in metrics.items() if k != "post_correction"} == {
        k: v for k, v in disabled.items() if k != "post_correction"
    }
    assert metrics["exact_match_accuracy"] == metrics["regex_valid_rate"] == 0.25
    assert metrics["cer"] == pytest.approx(4 / 33)
    assert metrics["layout_metrics"]["plate_2line"]["exact_match_accuracy"] == 0.0
    assert sum(row["count"] for row in metrics["character_confusions"]) == 4
    post = metrics["post_correction"]
    assert post["exact_match_accuracy"] == post["regex_valid_rate"] == 1.0
    assert post["cer"] == 0.0
    assert (post["corrected_count"], post["improved_count"], post["regressed_count"]) == (3, 3, 0)
    assert post["delta_exact_match"] == 0.75
    assert all(row["exact_match_accuracy"] == 1.0 for row in post["layout_metrics"].values())
    assert disabled["post_correction"]["corrected_count"] == 0
    assert disabled["post_correction"]["delta_exact_match"] == 0
    assert rules == {"province_check": "off"}


def test_ocr_empty_foreign_invalid_and_legacy_rules():
    assert eval_models.compute_ocr_metrics([], [])["post_correction"]["corrected_count"] == 0
    metrics = eval_models.compute_ocr_metrics(
        ["30K12345", "80NG44102", "BAD"], ["30K12345", "80NG44102", "BAD"],
        rules={"enabled_templates": ["T1", "T2"], "province_check": "off"},
    )
    post = metrics["post_correction"]
    assert post["regressed_count"] == post["corrected_count"] == 0
    assert post["exact_match_accuracy"] == 1.0
    assert post["regex_valid_rate"] == pytest.approx(1 / 3)


def _image(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.zeros((24, 48, 3), np.uint8))
    return path


def _install_stub(monkeypatch):
    sessions = []
    shared, cascade_only, tiled_only, extra = "30K12345", "50A12045", "50S189780", "29A12345"

    class Pipeline:
        def __init__(self, cfg, rules, **kwargs):
            self.cfg, self.rules, self.kwargs = deepcopy(cfg), rules, kwargs
            self.calls = []
            self.closed = False
            sessions.append(self)

        def _result(self):
            mode = self.cfg["app"]["mode"]
            texts = [shared, cascade_only] if mode == "traffic" else [shared, tiled_only, extra]
            tracks = [SimpleNamespace(
                track_id=i + 1, is_locked=True, plate_text=text,
                vehicle_class="motorcycle" if text == tiled_only else "car",
            ) for i, text in enumerate(texts)]
            tracks.append(SimpleNamespace(track_id=99, is_locked=False, plate_text="51A11111", vehicle_class="car"))
            timing = {"m1": 1, "reader": 3, "total": 8}
            if mode == "traffic":
                timing["tracker"] = 2
            return SimpleNamespace(tracks=tracks, timing_ms=timing)

        def process_image(self, frame):
            self.calls.append(("image", frame.shape))
            return self._result()

        def process_frame(self, frame, timestamp, *, sync):
            assert sync == (self.cfg["app"]["mode"] == "traffic")
            self.calls.append(("video", timestamp))
            return self._result()

        def shutdown(self):
            self.closed = True

    monkeypatch.setattr(compare, "create_pipeline", Pipeline)
    # Deterministic 20 ms per processing call to test mean/FPS and the latency ratio.
    ticks = iter(np.arange(1000) * 0.02)
    monkeypatch.setattr(compare, "time", SimpleNamespace(perf_counter=lambda: float(next(ticks))))
    return sessions, (shared, cascade_only, tiled_only, extra)


def test_compare_image_directory_manifest_and_both_report_formats(monkeypatch, tmp_path):
    sessions, (shared, left, right, extra) = _install_stub(monkeypatch)
    source = tmp_path / "images"
    _image(source / "a.png")
    _image(source / "nested" / "b.png")
    manifest = tmp_path / "gt.tsv"
    # Same plate appears in both photos. It must count and match once per image.
    manifest.write_text(f"images/a.png\t{shared},{right}\nimages/nested/b.png\t{shared},{right}\n", encoding="utf-8")
    output, markdown = tmp_path / "reports/results.json", tmp_path / "reports/results.md"
    assert compare.main([
        "--source", str(source), "--manifest", str(manifest), "--scan-interval", "3",
        "--provider", "cpu", "--m1-model", str(tmp_path / "dfine.onnx"),
        "--m3-model", str(tmp_path / "lprnet.onnx"),
        "--json-out", str(output), "--md-out", str(markdown),
    ]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    cascade, tiled = payload["results"]
    assert payload["comparison"] == {
        "shared_locked_plates": [shared], "only_in_cascade": [left],
        "only_in_fullframe": sorted([right, extra]), "speed_ratio_fullframe_vs_cascade": pytest.approx(1.0),
    }
    for row in payload["results"]:
        assert row["frames_processed"] == 2
        assert row["fps_including_decode"] > 0
        assert row["view_mode"] == "both"
        assert "51A11111" in row["unique_valid_8_9"]  # A valid reading need not be locked yet.
        assert row["fps_avg"] == pytest.approx(50)
        assert row["latency_ms"]["total"] == pytest.approx({"mean": 20, "p50": 20, "p95": 20})
        assert row["gt_plate_count"] == 4
    assert cascade["locked_track_count"] == 4 and tiled["locked_track_count"] == 6
    assert cascade["total_plate_reads"] == 6 and tiled["total_plate_reads"] == 8
    assert cascade["matched_plate_count"] == 2 and tiled["matched_plate_count"] == 4
    assert cascade["e2e_plate_recall"] == cascade["e2e_plate_precision"] == .5
    assert tiled["e2e_plate_recall"] == 1 and tiled["e2e_plate_precision"] == pytest.approx(2 / 3)
    assert tiled["e2e_f1"] == pytest.approx(.8)
    assert tiled["locked_by_vehicle_class"] == {"car": 4, "motorcycle": 2, "truck": 0, "bus": 0}
    assert "tracker" in cascade["latency_ms"] and "tracker" not in tiled["latency_ms"]
    for session in sessions:
        assert session.closed and session.kwargs["enable_worker"] is False
        assert session.cfg["fullframe"]["scan_interval"] == 3
        assert session.cfg["runtime"]["provider"] == "cpu"
        assert session.cfg["m1"]["arch"] == session.cfg["m3"]["arch"] == "auto"
        assert session.kwargs["m1_model_path"] == tmp_path / "dfine.onnx"
        assert all(call[0] == "image" for call in session.calls)
    text = markdown.read_text(encoding="utf-8")
    assert "| Mode | Frames | FPS |" in text and "| Full-frame − cascade |" in text
    assert "only_in_fullframe" in text and right in text and "Precision" in text


def test_video_replays_frames_and_counts_locks_once(monkeypatch, tmp_path):
    sessions, _ = _install_stub(monkeypatch)
    video = tmp_path / "video.mp4"
    video.touch()
    captures = []

    class Capture:
        def __init__(self, path):
            self.index, self.closed = 0, False
            captures.append(self)

        def isOpened(self):
            return True

        def get(self, prop):
            assert prop == cv2.CAP_PROP_FPS
            return 25

        def read(self):
            self.index += 1
            return True, np.zeros((24, 48, 3), np.uint8)

        def release(self):
            self.closed = True

    monkeypatch.setattr("scripts.eval.eval_e2e_video.cv2.VideoCapture", Capture)
    args = compare.build_parser().parse_args(["--source", str(video), "--max-frames", "3", "--view-mode", "rear"])
    payload = compare.run_comparison(args)
    assert [s.calls for s in sessions] == [[("video", 0), ("video", .04), ("video", .08)]] * 2
    assert all(c.closed and c.index == 3 for c in captures)
    assert all(s.cfg["camera"]["view_mode"] == "rear" for s in sessions)
    assert all(s.closed for s in sessions)
    assert [r["locked_track_count"] for r in payload["results"]] == [2, 3]
    assert [r["total_plate_reads"] for r in payload["results"]] == [9, 12]
    assert "gt_plate_count" not in payload["results"][0]


def test_single_mode_image_and_no_cross_image_gt_matches(monkeypatch, tmp_path):
    _install_stub(monkeypatch)
    first = _image(tmp_path / "a.png")
    _image(tmp_path / "b.png")
    manifest = tmp_path / "labels.tsv"
    manifest.write_text("a.png\t99A11111\nb.png\t30K12345\n", encoding="utf-8")
    args = compare.build_parser().parse_args([
        "--source", str(tmp_path), "--manifest", str(manifest), "--modes", "traffic", "--max-frames", "1",
    ])
    report = compare.run_comparison(args)
    assert "comparison" not in report
    row, = report["results"]
    assert row["gt_plate_count"] == 1 and row["matched_plate_count"] == row["e2e_plate_recall"] == 0
    args.source = first
    assert compare.run_comparison(args)["results"][0]["frames_processed"] == 1


def test_comparison_honors_scan_interval_with_real_fullframe_pipeline(monkeypatch, tmp_path):
    original_factory = compare.create_pipeline
    batches = []
    def detect(rois):
        batches.append(len(rois))
        return [[] for _ in rois]
    def factory(cfg, rules, **kwargs):
        cfg["fullframe"].update(grid_cols=1, grid_rows=1)
        return original_factory(
            cfg, rules, **kwargs, vehicle_detector=SimpleNamespace(detect=lambda frame: []),
            plate_detector=SimpleNamespace(detect_batch=detect),
            plate_recognizer=SimpleNamespace(recognize_batch=lambda inputs: []),
        )
    source = tmp_path / "clip.mp4"
    source.touch()
    def frames(*args):
        for i in range(5):
            yield str(source), np.zeros((24, 48, 3), np.uint8), i / 30
    monkeypatch.setattr(compare, "create_pipeline", factory)
    monkeypatch.setattr(compare, "_frames", frames)
    args = compare.build_parser().parse_args([
        "--source", str(source), "--modes", "traffic_fullframe", "--scan-interval", "3",
    ])
    row, = compare.run_comparison(args)["results"]
    assert row["frames_processed"] == 5 and batches == [1, 1]  # Frames 1 and 3.


def test_missing_manifest_rows_and_decode_failure_are_reported(monkeypatch, tmp_path):
    sessions, _ = _install_stub(monkeypatch)
    image = _image(tmp_path / "image.png")
    manifest = tmp_path / "gt.tsv"
    manifest.write_text("another.png\t30K12345\n", encoding="utf-8")
    assert compare.main(["--source", str(image), "--manifest", str(manifest)]) == 2
    assert not sessions
    monkeypatch.setattr(compare.cv2, "imread", lambda *a: None)
    assert compare.main(["--source", str(image)]) == 2
    assert len(sessions) == 1 and sessions[0].closed


@pytest.mark.parametrize("args", [
    ["--modes", "traffic,traffic"], ["--scan-interval", "0"], ["--max-frames", "0"],
])
def test_cli_rejects_invalid_options(args):
    with pytest.raises(SystemExit):
        compare.build_parser().parse_args(["--source", "unused.mp4", *args])
