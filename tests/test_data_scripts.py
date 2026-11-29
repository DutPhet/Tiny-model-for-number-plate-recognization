"""Synthetic-only tests for data split, audit, calibration and dataset scripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import jsonschema
import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import calibrate_hood
import calibrate_roi
import calibrate_sharpness
import check_leakage
import make_m2_dataset
import make_m3_dataset
import make_splits
from edge_alpr.config import load_config
from edge_alpr.detect.plate import compute_plate_sharpness
from _common import canonical_json_bytes


def _write_image(path: Path, image: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), image)
    return path


def _simple_split(image_path: Path) -> dict:
    def row(split: str) -> dict:
        return {
            "id": split,
            "group_id": split,
            "video_id": split,
            "image_path": str(image_path),
            "vehicle_class": "car",
            "vehicle_box_xyxy": [40.0, 40.0, 360.0, 280.0],
            "m1_box_xyxy": [42.0, 42.0, 358.0, 275.0],
            "plate_box_xyxy": [160.0, 220.0, 240.0, 245.0],
            "plate_layout": "plate_2line",
            "clean": "30K12345",
            "read_correct": True,
            "day_night": "day" if split != "test" else "night",
            "device_id": "dashcam-a",
        }

    return {"schema_version": 3, "splits": {name: [row(name)] for name in ("train", "val", "test")}}


def test_all_seven_scripts_expose_seeded_argparse_cli():
    modules = (
        make_splits, check_leakage, calibrate_hood, calibrate_roi,
        calibrate_sharpness, make_m2_dataset, make_m3_dataset,
    )
    for module in modules:
        parser = module.build_parser()
        assert any("--seed" in action.option_strings for action in parser._actions), module.__name__


def test_make_splits_keeps_groups_together_falls_back_to_default_strata_and_hashes():
    records = [
        {"video_id": f"video-{idx}", "group_id": f"group-{idx // 2}", "frame": idx}
        for idx in range(40)
    ]
    first = make_splits.assign_splits(records, seed=123)
    second = make_splits.assign_splits(records, seed=123)
    assert first == second
    group_locations = {}
    for split_name, rows in first.items():
        for row in rows:
            group_locations.setdefault(row["group_id"], set()).add(split_name)
    assert all(len(splits) == 1 for splits in group_locations.values())
    assert sum(map(len, first.values())) == len(records)
    assert {name: len({row["group_id"] for row in rows}) for name, rows in first.items()} == {
        "train": 14, "val": 3, "test": 3,
    }

    payload = make_splits.json_with_sha256({"seed": 123, "splits": first})
    digest = payload.pop("sha256")
    assert digest == __import__("hashlib").sha256(canonical_json_bytes(payload)).hexdigest()


def test_make_splits_strict_strata_requires_three_test_videos():
    records = [{"video_id": f"v{idx}", "group_id": f"g{idx}"} for idx in range(100)]
    split = make_splits.assign_splits(records, seed=7, strict_strata=True)
    assert {name: len(rows) for name, rows in split.items()} == {"train": 70, "val": 15, "test": 15}
    assert make_splits._stratum({}) == ("default", "default", "default", "default")
    with pytest.raises(ValueError, match=">= 3 videos"):
        make_splits.assign_splits(records[:2], seed=7, strict_strata=True)


def test_check_leakage_reads_yolo_layout_and_m3_text_indexes_and_finds_hashes(tmp_path):
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    cv2.rectangle(image, (6, 8), (50, 40), (255, 255, 255), thickness=2)
    modules = {}
    for name in ("module1_vehicle_det", "module2_plate_det", "module3_ocr"):
        modules[name] = tmp_path / name
    train_image = _write_image(modules["module1_vehicle_det"] / "train/images" / "a.jpg", image)
    val_image = _write_image(modules["module2_plate_det"] / "val/images" / "copy.jpg", image)
    ocr_train = _write_image(modules["module3_ocr"] / "images/train" / "ocr-a.jpg", image)
    ocr_val = _write_image(modules["module3_ocr"] / "images/val" / "ocr-b.jpg", image)
    (modules["module3_ocr"] / "train_ctc_48x224.txt").write_text(
        f"images/train/{ocr_train.name}\t30K12345\n", encoding="utf-8"
    )
    (modules["module3_ocr"] / "val_ctc_48x224.txt").write_text(
        f"images/val/{ocr_val.name}\t30-K12345\n", encoding="utf-8"
    )
    findings = check_leakage.scan_leakage(modules, max_hamming=6)
    assert train_image.exists() and val_image.exists()
    assert any("SHA-256 duplicate" in item for item in findings)
    assert any("dHash" in item or "pHash" in item for item in findings)
    assert any("plate text leakage 30K12345" in item for item in findings)


def test_hood_calibration_finds_lowest_static_bottom_band_from_300_frames():
    frames = []
    for idx in range(300):
        frame = np.full((60, 80), 130, dtype=np.uint8)
        frame[:45, :] = (idx * 17) % 255
        frames.append(frame)
    row_std, count = calibrate_hood.row_temporal_std(frames, max_width=480)
    start, end = calibrate_hood.find_static_bottom_band(row_std, threshold=5.0, min_band_px=5)
    assert count == 300
    assert (start, end) == (45, 60)
    assert start / len(row_std) == 0.75


def test_roi_calibration_uses_train_pairs_and_emits_schema_supported_values(tmp_path):
    frame_path = _write_image(tmp_path / "frame.jpg", np.zeros((300, 400, 3), dtype=np.uint8))
    split_path = tmp_path / "split.json"
    payload = {
        "splits": {
            "train": [{
                "image_path": str(frame_path),
                "vehicle_class": "car",
                "vehicle_box_xyxy": [50, 50, 350, 250],
                "plate_box_xyxy": [150, 90, 250, 120],
            } for _ in range(4)],
            "val": [], "test": [],
        }
    }
    split_path.write_text(json.dumps(payload), encoding="utf-8")
    pairs = calibrate_roi.load_train_pairs(split_path)
    result = calibrate_roi.calibrate_pairs(pairs, seed=9, jitter_samples=30)
    assert set(result) == {"car"}
    assert 0 <= result["car"]["top_trim_ratio"] <= 0.9
    assert 0 <= result["car"]["pad_ratio"] <= 0.5

    profile = {"schema_version": 3, "roi": {"per_class": result}}
    schema = json.loads(Path("configs/schemas/profile_override.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(profile, schema)


def test_sharpness_calibration_uses_exact_serve_metric_and_optional_metadata(tmp_path):
    crop = np.zeros((32, 120, 3), dtype=np.uint8)
    cv2.putText(crop, "30K12345", (3, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    crop_a = _write_image(tmp_path / "day.jpg", crop)
    crop_b = _write_image(tmp_path / "night.jpg", crop // 2)
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps({"splits": {"train": [], "test": [], "val": [
        {"crop_path": str(crop_a), "read_correct": True, "day_night": "day", "device_id": "camera-1"},
        {"crop_path": str(crop_b), "ocr_text": "30K12345", "clean": "30K12345", "day_night": "night", "device_id": "camera-1"},
        {"crop_path": str(crop_a), "read_correct": False, "day_night": "day", "device_id": "camera-1"},
        {"crop_path": str(crop_a), "read_correct": True},
    ]}}), encoding="utf-8")
    grouped = calibrate_sharpness.collect_sharpness(split_path)
    assert set(grouped) == {("camera-1", "day"), ("camera-1", "night"), ("default", "default")}
    assert grouped[("camera-1", "day")] == [compute_plate_sharpness(cv2.imread(str(crop_a)))]
    assert calibrate_sharpness.profile_file_stem("camera-1", "night") == "camera-1_night"
    assert calibrate_sharpness.profile_file_stem("camera-1", "default") == "camera-1"


def test_m2_dataset_uses_shared_roi_and_letterbox_and_keeps_variants_train_only(tmp_path, config_dir, monkeypatch):
    image = np.zeros((300, 400, 3), dtype=np.uint8)
    cv2.rectangle(image, (160, 220), (240, 245), (255, 255, 255), thickness=-1)
    image_path = _write_image(tmp_path / "road.png", image)
    split = _simple_split(image_path)
    cfg = load_config(config_dir).inference
    seen_roi = []
    shared_roi = make_m2_dataset.extract_plate_search_roi

    def spy(*args, **kwargs):
        seen_roi.append(args[1])
        return shared_roi(*args, **kwargs)

    monkeypatch.setattr(make_m2_dataset, "extract_plate_search_roi", spy)
    result = make_m2_dataset.generate_dataset(
        split, split_path=tmp_path / "split.json", config=cfg, out_dir=tmp_path / "m2-out",
        seed=4, box_sources=["gt_jitter", "m1_pred", "hood_clipped"], gt_jitter_count=1,
    )
    assert result["counts"] == {"train": 3, "val": 1, "test": 1}
    assert len(seen_roi) == 5
    sample = result["manifest"]["samples"][0]
    generated = cv2.imread(str(result["out_dir"] / sample["image"]))
    assert generated.shape[:2] == (320, 320)
    label = (result["out_dir"] / sample["label"]).read_text(encoding="utf-8").strip().split()
    assert label[0] == "1"
    assert len(label) == 5
    payload = dict(result["manifest"])
    digest = payload.pop("sha256")
    assert digest == __import__("hashlib").sha256(canonical_json_bytes(payload)).hexdigest()


def test_m3_dataset_uses_shared_unwrap_and_augments_train_only_reproducibly(tmp_path, config_dir):
    crop = np.full((72, 140, 3), 220, dtype=np.uint8)
    cv2.putText(crop, "30K", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(crop, "12345", (5, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    crop_path = _write_image(tmp_path / "plate.png", crop)
    row = {"crop_path": str(crop_path), "plate_layout": "plate_2line", "clean": "30K12345", "group_id": "g"}
    split = {"splits": {"train": [row], "val": [row], "test": [row]}}
    cfg = load_config(config_dir).inference
    first = make_m3_dataset.generate_dataset(
        split, split_path=tmp_path / "split.json", config=cfg, out_dir=tmp_path / "m3-a",
        seed=5, augmentations_per_sample=1,
    )
    second = make_m3_dataset.generate_dataset(
        split, split_path=tmp_path / "split.json", config=cfg, out_dir=tmp_path / "m3-b",
        seed=5, augmentations_per_sample=1,
    )
    assert first["counts"] == {"train": 2, "val": 1, "test": 1}
    assert first["manifest"]["sha256"] == second["manifest"]["sha256"]
    assert {item["augmentation"] for item in first["manifest"]["samples"] if item["split"] == "train"} == {"raw", "aug000"}
    assert all(item["augmentation"] == "raw" for item in first["manifest"]["samples"] if item["split"] != "train")
    generated = cv2.imread(str(first["out_dir"] / first["manifest"]["samples"][0]["image"]))
    assert generated.shape[:2] == (48, 224)
