from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from edge_alpr.backend import ModelMeta, OnnxBackend
from edge_alpr.exceptions import ContractMismatchError
from edge_alpr.types import PLATE_CHARSET, VEHICLE_CLASSES
from scripts.data import prepare_m1_data, prepare_m3_data
from scripts.eval import verify_onnx_contracts
from scripts.export import export_onnx, export_ppocr
from scripts.train import train_ppocr

prepare_datasets = prepare_m1_data


def _make_backend(monkeypatch, *, corrupt: str | None = None):
    def factory(path, *, expected_module, expected_input_hw, expected_classes, expected_charset, provider):
        del path, provider
        arch = "dfine" if expected_module == "m1_vehicle" and expected_input_hw == (640, 640) else (
            "lprnet" if expected_charset and expected_input_hw == (24, 94) else
            "ppocr" if expected_charset else "yolo"
        )
        meta = SimpleNamespace(
            module=expected_module, arch=arch, input_hw=expected_input_hw,
            class_names=tuple(expected_classes) if expected_classes is not None else None,
            charset=expected_charset,
        )

        class Backend:
            def __init__(self):
                self.meta = meta

            def run_outputs(self, batch):
                logits = np.ones((1, 300, 4), dtype=np.float32)
                boxes = np.full((1, 300, 4), 0.5, dtype=np.float32)
                if corrupt == "dfine_shape":
                    boxes = boxes[:, :, :3]
                return {"logits": logits, "boxes": boxes}

            def run(self, batch):
                size = int(batch.shape[0])
                if arch == "lprnet":
                    result = np.zeros((size, 18, 32), dtype=np.float32)
                    return result[:, :17] if corrupt == "lprnet_shape" else result
                if arch == "ppocr":
                    return np.zeros((size, 21, 32), dtype=np.float32)
                if expected_input_hw == (384, 384):
                    return np.zeros((size, 6, 3024), dtype=np.float32)
                if expected_input_hw == (128, 128):
                    return np.zeros((size, 10), dtype=np.float32)
                if expected_input_hw == (384, 640):
                    return np.zeros((size, 5, 5040), dtype=np.float32)
                return np.zeros((size, 8, 5040), dtype=np.float32)

        return Backend()

    monkeypatch.setattr(verify_onnx_contracts, "OnnxBackend", factory)


@pytest.mark.parametrize("key", ["m1_dfine", "m3_lprnet"])
def test_verifier_runs_comparison_model_contract_and_batch_profiles(monkeypatch, tmp_path, key):
    _make_backend(monkeypatch)
    spec = next(item for item in verify_onnx_contracts.COMPARISON_SPECS if item.key == key)
    (tmp_path / spec.filename).write_bytes(b"synthetic onnx placeholder")
    result = verify_onnx_contracts.verify_one(tmp_path, spec, repeats=1, warmup=0)
    assert result["status"] == "PASS"
    assert result["arch"] == spec.arch
    assert result["input_hw"] == list(spec.input_hw)
    assert [profile["batch"] for profile in result["profiles"]] == list(spec.batch_profiles)
    assert all(set(profile["latency_ms"]) == {"p50", "p95", "mean"} for profile in result["profiles"])
    profile_one = next(profile for profile in result["profiles"] if profile["batch"] == 1)
    assert result["latency"] == profile_one["latency_ms"]
    assert result["latency_ms"] == profile_one["latency_ms"]["mean"]


@pytest.mark.parametrize(
    ("key", "corrupt", "message"),
    [("m1_dfine", "dfine_shape", "D-FINE outputs"), ("m3_lprnet", "lprnet_shape", "LPRNet output")],
)
def test_verifier_rejects_bad_comparison_output_shape(monkeypatch, tmp_path, key, corrupt, message):
    _make_backend(monkeypatch, corrupt=corrupt)
    spec = next(item for item in verify_onnx_contracts.COMPARISON_SPECS if item.key == key)
    result = verify_onnx_contracts.verify_one(tmp_path, spec, repeats=1, warmup=0)
    assert result["status"] == "FAIL"
    assert message in result["error"]


def _sidecar(module: str, *, names=None, charset=None) -> dict:
    payload = {
        "module": module,
        "input_hw": [640, 640] if module == "m1_vehicle" else [24, 94],
        "output_layout": "dfine_logits_boxes" if module == "m1_vehicle" else "ctc_probs_NTC",
        "input": {"name": "images", "shape": [1, 3, 640, 640] if module == "m1_vehicle" else ["batch", 3, 24, 94]},
        "output": {"name": "output", "shape": [1, 300, 4] if module == "m1_vehicle" else ["batch", 18, 32]},
        "preprocess": {"resize_mode": "letterbox" if module == "m1_vehicle" else "stretch",
                       "pad_value": 114, "color_order": "RGB" if module == "m1_vehicle" else "BGR",
                       "mean": 0.0 if module == "m1_vehicle" else 0.5,
                       "std": 1.0 if module == "m1_vehicle" else 0.5, "scale": 1 / 255},
        "postprocess": {"use_nms": False, "blank_idx": 0, "min_timesteps": 18},
    }
    if names is not None:
        payload["class_names"] = names
    if charset is not None:
        payload["charset"] = charset
    return payload


@pytest.mark.parametrize("bad_names", [list(VEHICLE_CLASSES)[::-1], ["car"]])
def test_metadata_rejects_wrong_vehicle_class_names(tmp_path, bad_names):
    path = tmp_path / "vehicle.meta.json"
    path.write_text(json.dumps(_sidecar("m1_vehicle", names=bad_names)), encoding="utf-8")
    backend = object.__new__(OnnxBackend)
    backend.meta = ModelMeta.from_path(path)
    with pytest.raises(ContractMismatchError, match="class_names"):
        backend._validate_expected("m1_vehicle", (640, 640), VEHICLE_CLASSES, None)


def test_metadata_rejects_wrong_lprnet_charset(tmp_path):
    path = tmp_path / "lpr.meta.json"
    path.write_text(json.dumps(_sidecar("m3_ocr", charset=PLATE_CHARSET[:-1] + "W")), encoding="utf-8")
    backend = object.__new__(OnnxBackend)
    backend.meta = ModelMeta.from_path(path)
    with pytest.raises(ContractMismatchError, match="charset"):
        backend._validate_expected("m3_ocr", (24, 94), None, PLATE_CHARSET)


def test_prepare_m1_writes_shared_yolo_dfine_data_yaml_with_video_disjoint_splits(tmp_path):
    root = tmp_path / "m1"
    for video in ("video_a", "video_b", "video_c", "video_d"):
        image_dir, label_dir = root / "images" / "all" / video, root / "labels" / "all" / video
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for frame in range(2):
            name = f"{frame:03d}.png"
            assert cv2.imwrite(str(image_dir / name), np.full((40, 80, 3), 80, dtype=np.uint8))
            (label_dir / f"{frame:03d}.txt").write_text("2 0.5 0.5 0.5 0.5\n", encoding="utf-8")

    report = prepare_datasets.prepare_yolo_dataset(root, "m1", seed=9)
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    assert data["names"] == list(VEHICLE_CLASSES)
    assert data["nc"] == 4
    assert Path(data["train"]).is_file() and Path(data["val"]).is_file() and Path(data["test"]).is_file()
    split_ids = {split: set(value["video_ids"]) for split, value in report["splits"].items()}
    assert not split_ids["train"] & split_ids["val"]
    assert not split_ids["train"] & split_ids["test"]
    assert not split_ids["val"] & split_ids["test"]
    from scripts.train.dfine_utils import read_yolo_split
    assert len(read_yolo_split(root / "data.yaml", "train")) == report["splits"]["train"]["images"]


def test_prepare_ocr_shared_video_split_exports_ppocr_and_lprnet_manifests(tmp_path):
    raw = tmp_path / "plate_crops"
    raw.mkdir()
    rows: list[str] = []
    for video_index, video in enumerate(("cam_a", "cam_b", "cam_c", "cam_d")):
        folder = raw / video
        folder.mkdir()
        for frame in range(3):
            image = folder / f"{frame}.png"
            assert cv2.imwrite(str(image), np.full((38, 120, 3), 90 + frame, dtype=np.uint8))
            layout = "plate_2line" if frame == 0 else "plate_1line"
            rows.append(f"{video}/{frame}.png\t30K12345\t{layout}\n")
    source = tmp_path / "labels.tsv"
    source.write_text("".join(rows), encoding="utf-8")
    output = tmp_path / "prepared"
    report = prepare_m3_data.prepare_ocr_dataset(
        source, output, images_dir=raw, val_ratio=0.15, test_ratio=0.15, seed=9,
    )
    split_video_ids = {split: set(summary["video_ids"]) for split, summary in report["splits"].items()}
    assert set(split_video_ids) == {"train", "val", "test"}
    assert not split_video_ids["train"] & split_video_ids["val"]
    assert not split_video_ids["train"] & split_video_ids["test"]
    assert not split_video_ids["val"] & split_video_ids["test"]
    assert all(len((output / f"{split}.tsv").read_text(encoding="utf-8").splitlines()[0].split("\t")) == 3
               for split in ("train", "val", "test"))
    assert all(len((output / f"{split}.txt").read_text(encoding="utf-8").splitlines()[0].split("\t")) == 2
               for split in ("train", "val", "test"))
    from scripts.train.train_lprnet import load_manifest
    assert len(load_manifest(output / "train.tsv", raw)) == report["train"]
    assert len(load_manifest(output / "val.tsv", raw)) == report["val"]


def test_ocr_legacy_two_column_manifest_still_writes_legacy_lists(tmp_path):
    labels = tmp_path / "legacy.tsv"
    labels.write_text("cam_a/1.png\t30K12345\ncam_b/2.png\t30K12345\n", encoding="utf-8")
    report = prepare_m3_data.prepare_ocr_dataset(
        labels, tmp_path / "out", rules_path=Path("configs/plate_rules.yaml"), val_ratio=0.5,
    )
    assert report["accepted"] == 2
    assert (tmp_path / "out" / "train.txt").is_file()
    assert (tmp_path / "out" / "val.txt").is_file()


def test_export_onnx_metadata_adds_arch_preprocess_and_postprocess_for_three_modules():
    expected_arch = {"m1": "yolo", "m2": "yolo", "m3": "ppocr"}
    for task, arch in expected_arch.items():
        values = export_onnx._metadata_values(task)
        assert values["arch"] == arch
        assert json.loads(values["preprocess"])["scale"] == 1 / 255
        assert "use_nms" in json.loads(values["postprocess"])
        assert values["version"] == "5.1"
    assert len(verify_onnx_contracts.specs_for_mode("all")) == 3
    assert len(verify_onnx_contracts.specs_for_mode("all", include_comparison=True)) == 5


def test_train_ppocr_dry_run_uses_pretrained_latin_model_and_vn_ctc_contract(tmp_path, capsys):
    images = tmp_path / "raw"
    images.mkdir()
    manifest_rows = []
    for index, layout in enumerate(("plate_1line", "plate_2line")):
        path = images / f"{index}.png"
        assert cv2.imwrite(str(path), np.full((40, 120, 3), 90, dtype=np.uint8))
        manifest_rows.append(f"{path.name}\t30K12345\t{layout}\n")
    manifest = tmp_path / "train.tsv"
    manifest.write_text("".join(manifest_rows), encoding="utf-8")
    assert train_ppocr.main([
        "--train-manifest", str(manifest), "--val-manifest", str(manifest),
        "--images-dir", str(images), "--pretrained", str(tmp_path / "missing.pdparams"),
        "--dry-run",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["model_name"] == "latin_PP-OCRv5_mobile_rec"
    assert report["charset"] == PLATE_CHARSET and report["num_classes"] == 32 and report["blank_idx"] == 0
    assert report["input_hw"] == [48, 224]
    assert report["train_samples"] == report["val_samples"] == 2


def test_ppocr_materialization_and_export_parity_keep_both_layouts(tmp_path):
    one = tmp_path / "one.png"
    two = tmp_path / "two.png"
    assert cv2.imwrite(str(one), np.full((36, 140, 3), (10, 50, 220), dtype=np.uint8))
    assert cv2.imwrite(str(two), np.full((64, 120, 3), 180, dtype=np.uint8))
    manifest = train_ppocr._materialize(
        [(one, "30K12345", "plate_1line"), (two, "30K12345", "plate_2line")],
        tmp_path / "prepared",
    )
    rows = manifest.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2
    for row in rows:
        image_path = Path(row.split("\t", 1)[0])
        assert cv2.imread(str(image_path)).shape[:2] == (48, 224)
    prepared_color = cv2.imread(rows[0].split("\t", 1)[0])[10, 10]
    np.testing.assert_array_equal(prepared_color, [10, 50, 220])
    parity_manifest = tmp_path / "val.tsv"
    parity_manifest.write_text(f"{one}\t30K12345\tplate_1line\n{two}\t30K12345\tplate_2line\n", encoding="utf-8")
    samples = export_ppocr._read_val_crops(parity_manifest, minimum=2)
    assert [sample[2] for sample in samples] == ["plate_1line", "plate_2line"]


def test_ppocr_resolved_config_updates_train_and_eval_batch_size(tmp_path):
    base = {
        "Global": {"model_name": "latin_PP-OCRv5_mobile_rec"},
        "Train": {"dataset": {"transforms": [
                      {"DecodeImage": {"img_mode": "RGB"}},
                      {"RecResizeImg": {"image_shape": [3, 48, 224]}},
                  ]},
                  "loader": {"batch_size_per_card": 2}},
        "Eval": {"dataset": {"transforms": [
                     {"DecodeImage": {"img_mode": "RGB"}},
                     {"RecResizeImg": {"image_shape": [3, 48, 224]}},
                 ]},
                 "loader": {"batch_size_per_card": 2}},
    }
    resolved = train_ppocr._resolved_config(
        base, output_dir=tmp_path / "run",
        train_list=tmp_path / "train.txt", val_list=tmp_path / "val.txt",
        pretrained=tmp_path / "pretrained.pdparams", epochs=4, batch_size=17, device="cpu",
        lr=0.0001, seed=42, amp=False, workers=0,
    )
    assert resolved["Train"]["loader"]["batch_size_per_card"] == 17
    assert resolved["Eval"]["loader"]["batch_size_per_card"] == 17
    assert resolved["Global"]["save_model_dir"] == (tmp_path / "run" / "weights").resolve().as_posix()
    assert resolved["Train"]["dataset"]["transforms"][0]["DecodeImage"]["img_mode"] == "BGR"
    assert resolved["Eval"]["dataset"]["transforms"][0]["DecodeImage"]["img_mode"] == "BGR"


def test_ppocr_config_and_resolved_config_use_bgr_for_train_and_eval(tmp_path):
    base = yaml.safe_load((Path("configs/training/m3_rec.yml")).read_text(encoding="utf-8"))
    for section in ("Train", "Eval"):
        decode = next(item["DecodeImage"] for item in base[section]["dataset"]["transforms"] if "DecodeImage" in item)
        assert decode["img_mode"] == "BGR"

    resolved = train_ppocr._resolved_config(
        base, output_dir=tmp_path / "run", train_list=tmp_path / "train.txt",
        val_list=tmp_path / "val.txt", pretrained=tmp_path / "pretrained.pdparams",
        epochs=1, batch_size=4, device="cpu", lr=0.0001, seed=42, amp=False, workers=0,
    )
    for section in ("Train", "Eval"):
        decode = next(item["DecodeImage"] for item in resolved[section]["dataset"]["transforms"] if "DecodeImage" in item)
        assert decode["img_mode"] == "BGR"
    assert export_ppocr._resolve_color_order(resolved) == "BGR"


def test_ppocr_checkpoint_resolution_prefers_weights_subdirectory(tmp_path):
    run_dir = tmp_path / "run"
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True)
    (weights_dir / "best_accuracy.pdparams").write_bytes(b"checkpoint")
    args = SimpleNamespace(checkpoint="auto", checkpoint_path=None)
    resolved = export_ppocr._resolve_checkpoint(args, {}, run_dir)
    assert resolved == weights_dir / "best_accuracy"


def test_ppocr_cleanup_removes_only_epoch_intermediate_files(tmp_path):
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    for filename in (
        "iter_epoch_5.pdopt", "iter_epoch_5.pdparams", "iter_epoch_5.states",
        "best_accuracy.pdparams", "latest.pdparams",
    ):
        (weights_dir / filename).write_bytes(b"artifact")
    removed = train_ppocr._remove_intermediate_checkpoints(weights_dir)
    assert {path.name for path in removed} == {
        "iter_epoch_5.pdopt", "iter_epoch_5.pdparams", "iter_epoch_5.states",
    }
    assert (weights_dir / "best_accuracy.pdparams").is_file()
    assert (weights_dir / "latest.pdparams").is_file()


def test_export_ocr_checkpoint_delegates_pdparams_without_rewriting_contract(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(export_ppocr, "export", lambda args: calls.append(args))
    monkeypatch.setattr(export_onnx, "_write_contract", lambda *args, **kwargs: pytest.fail("contract must be written by export_ppocr"))
    args = SimpleNamespace(
        checkpoint=tmp_path / "checkpoint.pdparams", output=tmp_path / "out.onnx",
        opset=17, paddleocr_dir=None, m3_config=tmp_path / "m3.yml", dynamic=False,
        static_batch=False, force=False, val_list=None, images_dir=None, parity_samples=0,
    )
    export_onnx._export_ocr_checkpoint(args)
    assert len(calls) == 1
    assert calls[0].images_dir is None


@pytest.mark.parametrize(
    ("task", "input_shape", "output_shape"),
    [
        ("m2", [2, 3, 384, 384], [2, 6, 3024]),
        ("m3", [2, 3, 48, "width"], [2, 21, 32]),
    ],
)
def test_export_graph_shapes_reject_static_batch_in_dynamic_mode(task, input_shape, output_shape):
    with pytest.raises(ValueError, match="input batch symbolic"):
        export_onnx._validate_graph_shapes(task, input_shape, output_shape, batch_size=2)

    valid_dynamic_input = ["batch", *input_shape[1:]]
    with pytest.raises(ValueError, match="output"):
        export_onnx._validate_graph_shapes(task, valid_dynamic_input, output_shape, batch_size=2)


def test_export_onnx_rejects_dynamic_and_static_batch_together(tmp_path, capsys):
    result = export_onnx.main([
        "--task", "m2", "--checkpoint", str(tmp_path / "missing.pt"),
        "--output", str(tmp_path / "model.onnx"), "--dynamic", "--static-batch",
    ])
    assert result == 2
    assert "Không thể truyền đồng thời --dynamic và --static-batch" in capsys.readouterr().err


def test_prepare_yolo_flat_video_manifest_accepts_all_path_forms(tmp_path):
    root = tmp_path / "flat"
    image_dir, label_dir = root / "images" / "all", root / "labels" / "all"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    manifest_rows = []
    for index in range(3):
        name = f"{index:03d}.png"
        image = image_dir / name
        assert cv2.imwrite(str(image), np.full((20, 30, 3), 80, dtype=np.uint8))
        (label_dir / f"{index:03d}.txt").write_text("", encoding="utf-8")
        path_ref = name if index == 0 else (f"images/all/{name}" if index == 1 else str(image.resolve()))
        manifest_rows.append(f"{path_ref}\tvideo_{index}\n")
    manifest = tmp_path / "video_ids.tsv"
    manifest.write_text("".join(manifest_rows), encoding="utf-8")

    report = prepare_datasets.prepare_yolo_dataset(root, "m1", video_id_manifest=manifest, seed=1)
    video_ids = {video_id for split in report["splits"].values() for video_id in split["video_ids"]}
    assert video_ids == {"video_0", "video_1", "video_2"}


def test_prepare_yolo_dataset_rejects_invalid_test_labels(tmp_path):
    root = tmp_path / "presplit"
    for split in ("train", "val", "test"):
        image_dir, label_dir = root / "images" / split, root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        assert cv2.imwrite(str(image_dir / "sample.png"), np.full((20, 30, 3), 80, dtype=np.uint8))
        label = "99 0.5 0.5 0.4 0.4\n" if split == "test" else "2 0.5 0.5 0.4 0.4\n"
        (label_dir / "sample.txt").write_text(label, encoding="utf-8")

    with pytest.raises(ValueError, match=r"labels[/\\]test[/\\]sample.txt.*class_id"):
        prepare_datasets.prepare_yolo_dataset(root, "m1")


def test_split_by_group_keeps_two_video_groups_disjoint_at_high_val_ratio():
    rows = [
        {"image": "video_a/001.png", "video_id": "video_a"},
        {"image": "video_b/001.png", "video_id": "video_b"},
    ]
    train_rows, val_rows = prepare_m3_data._split_by_group(rows, val_ratio=0.95, seed=7)
    train_groups = {row["video_id"] for row in train_rows}
    val_groups = {row["video_id"] for row in val_rows}
    assert train_groups and val_groups
    assert not train_groups & val_groups
