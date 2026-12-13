from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.export import export_lprnet_onnx
from scripts.train import lprnet_arch, train_lprnet
from edge_alpr.types import PLATE_CHARSET


@pytest.fixture(scope="module", autouse=True)
def _limit_torch_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def _make_mini_data(root: Path) -> tuple[Path, Path, Path]:
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[str]] = {"train": [], "val": []}
    for split in ("train", "val"):
        for index, (label, layout) in enumerate((
            ("30K12345", "plate_1line"),
            ("30L12345", "plate_2line"),
        )):
            height, width = (40, 150) if layout == "plate_1line" else (60, 150)
            image = np.full((height, width, 3), 80 + 20 * index, dtype=np.uint8)
            cv2.putText(image, label, (5, max(20, height // 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
            name = f"{split}_{index}.png"
            assert cv2.imwrite(str(images_dir / name), image)
            row = f"{name}\t{label}" if layout == "plate_1line" else f"{name}\t{label}\t{layout}"
            rows[split].append(row)
    train_manifest, val_manifest = root / "train.txt", root / "val.txt"
    train_manifest.write_text("\n".join(rows["train"]) + "\n", encoding="utf-8")
    val_manifest.write_text("\n".join(rows["val"]) + "\n", encoding="utf-8")
    return train_manifest, val_manifest, images_dir


@pytest.fixture(scope="module")
def trained_mini(tmp_path_factory):
    root = tmp_path_factory.mktemp("lprnet-mini")
    train_manifest, val_manifest, images_dir = _make_mini_data(root)
    output_dir = root / "run"
    dry_output_dir = root / "dry-run-output"
    assert train_lprnet.main([
        "--train-manifest", str(train_manifest),
        "--val-manifest", str(val_manifest),
        "--images-dir", str(images_dir),
        "--batch-size", "2",
        "--device", "cpu",
        "--output-dir", str(dry_output_dir),
        "--dry-run",
    ]) == 0
    assert not dry_output_dir.exists()
    result = train_lprnet.main([
        "--train-manifest", str(train_manifest),
        "--val-manifest", str(val_manifest),
        "--images-dir", str(images_dir),
        "--epochs", "1",
        "--batch-size", "2",
        "--lr", "0.0001",
        "--freeze-backbone-epochs", "0",
        "--device", "cpu",
        "--output-dir", str(output_dir),
        "--seed", "7",
    ])
    assert result == 0
    return {
        "root": root,
        "best": output_dir / "weights" / "best.pt",
        "last": output_dir / "weights" / "last.pt",
        "config": output_dir / "config.yaml",
        "metrics": output_dir / "train_metrics.json",
        "val_manifest": val_manifest,
        "images_dir": images_dir,
    }


def test_lprnet_forward_wrapper_and_probabilities():
    assert PLATE_CHARSET == "0123456789ABCDEFGHKLMNPRSTUVXYZ"
    assert len(PLATE_CHARSET) == 31
    model = lprnet_arch.LPRNet(num_classes=32).eval()
    sample = torch.zeros((2, 3, 24, 94), dtype=torch.float32)
    with torch.no_grad():
        logits = model(sample)
        probabilities = lprnet_arch.LPRNetOnnxExportWrapper(model)(sample)
    assert logits.shape == (2, 32, 18)
    assert probabilities.shape == (2, 18, 32)
    torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones((2, 18)), atol=1e-6, rtol=0)


def test_lprnet_context_normalization_is_independent_per_sample():
    torch.manual_seed(5103)
    model = lprnet_arch.LPRNet(num_classes=32).eval()
    first = torch.randn((1, 3, 24, 94), dtype=torch.float32)
    second = torch.randn((1, 3, 24, 94), dtype=torch.float32) * 3.0 + 2.0
    with torch.no_grad():
        alone = model(first)
        together = model(torch.cat((first, second), dim=0))[0:1]
    torch.testing.assert_close(together, alone, atol=1e-5, rtol=0)


def test_lprnet_train_epoch_keeps_frozen_backbone_batchnorm_in_eval(monkeypatch):
    model = lprnet_arch.LPRNet(num_classes=32)
    images = torch.randn((1, 3, 24, 94), dtype=torch.float32)
    targets = torch.tensor([1], dtype=torch.long)
    target_lengths = torch.tensor([1], dtype=torch.long)
    loader = [(images, targets, target_lengths, ("0",), ("plate_1line",))]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = torch.nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    observed_training_state: list[bool] = []
    original = train_lprnet._set_backbone_frozen

    def observe_then_freeze(subject, frozen):
        observed_training_state.append(subject.training)
        return original(subject, frozen)

    monkeypatch.setattr(train_lprnet, "_set_backbone_frozen", observe_then_freeze)
    loss = train_lprnet._train_epoch(
        model, loader, optimizer, criterion, torch.device("cpu"), freeze_backbone=True,
        scaler=torch.amp.GradScaler("cuda", enabled=False), grad_accum=1, amp=False,
    )
    assert np.isfinite(loss)
    assert observed_training_state == [True]
    assert model.backbone[1].training is False


def test_load_pretrained_lprnet_keeps_feature_weights_and_skips_classifier(tmp_path):
    source = lprnet_arch.LPRNet(num_classes=68)
    target = lprnet_arch.LPRNet(num_classes=32)
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.fill_(0.125)
    checkpoint = tmp_path / "pretrained.pth"
    torch.save({"model_state_dict": {f"module.{key}": value for key, value in source.state_dict().items()}}, checkpoint)

    loaded_keys, skipped_keys = lprnet_arch.load_pretrained_lprnet(target, checkpoint)
    assert "backbone.0.weight" in loaded_keys
    assert "backbone.17.running_var" in loaded_keys
    feature_keys = {
        key for key in source.state_dict()
        if key.startswith("backbone.") and int(key.split(".")[1]) < 18
    }
    assert feature_keys.issubset(set(loaded_keys))
    assert any(key.startswith("backbone.17.") for key in loaded_keys)
    assert "backbone.20.weight" in skipped_keys
    assert "backbone.21.weight" in skipped_keys
    assert "container.0.weight" in skipped_keys
    torch.testing.assert_close(target.backbone[0].weight, torch.full_like(target.backbone[0].weight, 0.125))


def test_lprnet_export_rejects_incomplete_finetuned_checkpoint():
    model = lprnet_arch.LPRNet(num_classes=32)
    complete_keys = list(model.state_dict())
    export_lprnet_onnx._require_complete_checkpoint(model, complete_keys, [])
    with pytest.raises(ValueError, match="chưa đầy đủ"):
        export_lprnet_onnx._require_complete_checkpoint(model, complete_keys[:-1], [])
    with pytest.raises(ValueError, match="chưa đầy đủ"):
        export_lprnet_onnx._require_complete_checkpoint(model, complete_keys, ["backbone.0.weight"])


def test_train_lprnet_mini_manifests_writes_best_and_metrics(trained_mini):
    assert trained_mini["best"].is_file()
    assert trained_mini["last"].is_file()
    assert trained_mini["config"].is_file()
    with (trained_mini["root"] / "run" / "results.csv").open(encoding="utf-8") as stream:
        assert "exact_match" in stream.readline()
    payload = json.loads(trained_mini["metrics"].read_text(encoding="utf-8"))
    assert payload["charset"] == PLATE_CHARSET
    assert payload["blank_idx"] == 0
    epoch = payload["history"][0]
    assert epoch["validation"]["overall"]["count"] == 2
    assert epoch["validation"]["plate_1line"]["count"] == 1
    assert epoch["validation"]["plate_2line"]["count"] == 1
    checkpoint = torch.load(trained_mini["best"], map_location="cpu", weights_only=True)
    assert checkpoint["arch"] == "lprnet"
    assert checkpoint["blank_idx"] == 0


_HAS_ONNX_STACK = bool(importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"))


@pytest.mark.skipif(not _HAS_ONNX_STACK, reason="LPRNet ONNX integration cần onnx và onnxruntime")
def test_export_lprnet_contract_parity_metadata_and_runtime_recognizer(trained_mini):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    output = trained_mini["root"] / "plate_rec_lprnet.onnx"
    assert export_lprnet_onnx.main([
        "--weights", str(trained_mini["best"]),
        "--output", str(output),
        "--opset", "17",
        "--device", "cpu",
        "--val-manifest", str(trained_mini["val_manifest"]),
        "--images-dir", str(trained_mini["images_dir"]),
    ]) == 0
    sidecar = output.with_suffix(".meta.json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    assert meta["module"] == "m3_ocr" and meta["arch"] == "lprnet"
    assert meta["charset"] == PLATE_CHARSET and meta["blank_idx"] == 0
    assert meta["output"]["shape"] == ["batch", "T>=18", 32]
    assert meta["preprocess"]["resize_mode"] == "stretch"
    assert meta["preprocess"]["color_order"] == "BGR"
    assert meta["postprocess"]["min_timesteps"] == 18
    assert meta["onnx_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()

    graph = onnx.load(str(output))
    embedded = {item.key: item.value for item in graph.metadata_props}
    for key, value in (("module", "m3_ocr"), ("arch", "lprnet"), ("charset", PLATE_CHARSET)):
        assert embedded[key] == embedded[f"edge_alpr.{key}"] == value
    assert meta["export"]["parity_max_abs_diff"]["1"] < 1e-4
    assert meta["export"]["parity_max_abs_diff"]["4"] < 1e-4
    assert meta["export"]["val_list_parity"]["samples"] == 2

