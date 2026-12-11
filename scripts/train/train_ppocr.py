"""Fine-tune latin_PP-OCRv5_mobile_rec on raw Vietnamese plate crops."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Sequence

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
try:
    from scripts.train.train_utils import EpochProgress, resolve_output_dir
except ImportError:
    from train_utils import EpochProgress, resolve_output_dir
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from edge_alpr.plate.rules import normalize_plate_text, validate_vn_plate
from edge_alpr.plate.unwrap import prepare_ocr_image
from edge_alpr.types import PLATE_CHARSET


EXPECTED_CHARSET = "0123456789ABCDEFGHKLMNPRSTUVXYZ"
INPUT_HW = (48, 224)
PRETRAINED_NAME = "latin_PP-OCRv5_mobile_rec"


def _path(value: str | Path) -> Path:
    result = Path(value).expanduser()
    return result.resolve() if result.is_absolute() else (ROOT / result).resolve()


def _load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or not isinstance(value.get("Global"), dict):
        raise ValueError(f"PP-OCR config must contain a Global mapping: {path}")
    if value["Global"].get("model_name") != PRETRAINED_NAME:
        raise ValueError(f"PP-OCR config model_name must be {PRETRAINED_NAME}")
    return value


def _read_list(path: Path, image_root: Path | None, rules: dict[str, Any]) -> list[tuple[Path, str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    rows: list[tuple[Path, str, str]] = []
    errors: list[str] = []
    allowed = set(PLATE_CHARSET)
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) not in (2, 3, 4):
            errors.append(f"line {line_no}: expected image_path<TAB>label[<TAB>layout[<TAB>video_id]]")
            continue
        image_value, raw_label = fields[0].strip(), fields[1].strip()
        layout = fields[2].strip() if len(fields) >= 3 and fields[2].strip() in {"plate_1line", "plate_2line"} else "plate_1line"
        image = Path(image_value).expanduser()
        image = image.resolve() if image.is_absolute() else ((image_root or path.parent) / image).resolve()
        if not image.is_file():
            errors.append(f"line {line_no}: image not found: {image}")
            continue
        text = normalize_plate_text(raw_label)
        unsupported = sorted(set(text) - allowed)
        validation = validate_vn_plate(text, rules)
        if not text or unsupported or not validation.valid:
            reason = f"unsupported characters: {''.join(unsupported)}" if unsupported else getattr(validation, "rejected_reason", None) or "invalid Vietnamese plate"
            errors.append(f"line {line_no}: {reason}")
            continue
        rows.append((image, text, layout))
    if errors:
        raise ValueError(f"Invalid PP-OCR manifest {path}:\n" + "\n".join(errors[:20]))
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    return rows


_read_manifest = _read_list


def _materialize(rows: list[tuple[Path, str, str]], output_dir: Path) -> Path:
    """Use the runtime unwrap/preprocess helper once, then save exact-size RGB pixels."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "labels.txt"
    lines: list[str] = []
    for index, (source, text, layout) in enumerate(rows):
        plate = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if plate is None:
            raise ValueError(f"OpenCV could not decode {source}")
        tensor = prepare_ocr_image(
            plate, layout, target_hw=INPUT_HW, resize_mode="pad_right", color_order="RGB",
            mean=0.5, std=0.5, scale=1.0 / 255.0,
        )
        # Undo normalization so Paddle's standard loader sees the same RGB tensor.
        pixels = np.clip((tensor.transpose(1, 2, 0) * 0.5 + 0.5) * 255.0, 0, 255).round().astype(np.uint8)
        pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        destination = image_dir / f"{index:08d}.png"
        if not cv2.imwrite(str(destination), pixels):
            raise OSError(f"Could not write prepared PP-OCR image: {destination}")
        lines.append(f"{destination.resolve().as_posix()}\t{text}\n")
    manifest.write_text("".join(lines), encoding="utf-8")
    return manifest


def _resolved_config(
    base: dict[str, Any], *, output_dir: Path,
    train_list: Path, val_list: Path,
    pretrained: Path, epochs: int, batch_size: int,
    device: str, lr: float, seed: int, amp: bool, workers: int,
) -> dict[str, Any]:
    value = copy.deepcopy(base)
    global_cfg = value["Global"]
    global_cfg.update({
        "pretrained_model": pretrained.resolve().as_posix(),
        "save_model_dir": (output_dir.resolve() / "weights").as_posix(),
        "epoch_num": int(epochs),
        "use_gpu": device != "cpu",
        "character_dict_path": (ROOT / "configs" / "training" / "plate_dict.txt").resolve().as_posix(),
        "max_text_length": 10,
        "seed": int(seed),
        "use_amp": bool(amp),
        "use_space_char": False,
        "d2s_train_image_shape": [3, *INPUT_HW],
    })
    for section, manifest in (("Train", train_list), ("Eval", val_list)):
        section_cfg = value.get(section, {})
        dataset = section_cfg.get("dataset")
        if not isinstance(dataset, dict):
            raise ValueError(f"PP-OCR config missing {section}.dataset")
        loader = section_cfg.get("loader")
        if isinstance(loader, dict):
            loader["batch_size_per_card"] = int(batch_size)
            loader["num_workers"] = int(workers)
        dataset["data_dir"] = "."
        dataset["label_file_list"] = [manifest.resolve().as_posix()]
        for transform in dataset.get("transforms", []):
            if isinstance(transform, dict) and "DecodeImage" in transform:
                decode = transform["DecodeImage"]
                if isinstance(decode, dict):
                    decode["img_mode"] = "RGB"
            if isinstance(transform, dict) and "RecResizeImg" in transform:
                transform["RecResizeImg"]["image_shape"] = [3, *INPUT_HW]
    optimizer = value.get("Optimizer", {})
    lr_config = optimizer.get("lr") if isinstance(optimizer, dict) else None
    if isinstance(lr_config, dict):
        lr_config["learning_rate"] = float(lr)
    global_cfg["checkpoints"] = None
    return value


def _parse_training_log(path: Path) -> list[dict[str, float | int]]:
    import re

    epoch_pattern = re.compile(r"epoch\s*[:=]\s*\[?\s*(\d+)\s*[/|]\s*(\d+)", re.IGNORECASE)
    number = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    field_pattern = re.compile(rf"\b(loss|norm_edit_dis|acc|lr)\s*[:=]\s*{number}", re.IGNORECASE)
    rows: dict[int, dict[str, float | int]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = epoch_pattern.search(line)
        if not match:
            continue
        epoch = int(match.group(1))
        row = rows.setdefault(epoch, {"epoch": epoch})
        for field, value in field_pattern.findall(line):
            key = {"loss": "train_loss", "norm_edit_dis": "norm_edit_dis", "acc": "accuracy", "lr": "learning_rate"}[field.lower()]
            row[key] = float(value)
    return [rows[key] for key in sorted(rows)]


def _write_training_metrics(output_dir: Path, rows: list[dict[str, float | int]], args: argparse.Namespace) -> None:
    import csv

    payload = {
        "arch": "ppocr", "train_list": str(_path(args.train_list)), "val_list": str(_path(args.val_list)),
        "history": rows, "log_parser": "PaddleOCR epoch summaries",
    }
    (output_dir / "train_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    fields = ["epoch", "train_loss", "norm_edit_dis", "accuracy", "learning_rate"]
    with (output_dir / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _remove_intermediate_checkpoints(weights_dir: Path) -> list[Path]:
    """Remove Paddle's periodic epoch snapshots while keeping best/latest exports."""
    removed: list[Path] = []
    for path in weights_dir.glob("iter_epoch_*"):
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed.append(path)
    return removed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-list", "--train-manifest", dest="train_list", type=Path, required=True, help="File danh sách ảnh/nhãn OCR")
    parser.add_argument("--val-list", "--val-manifest", dest="val_list", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, help="Base for relative image paths")
    parser.add_argument("--config", type=Path, default=Path("configs/training/m3_rec.yml"))
    parser.add_argument("--pretrained", type=Path, default=Path("weights/pretrained/latin_PP-OCRv5_mobile_rec_pretrained.pdparams"))
    parser.add_argument("--paddleocr-dir", type=Path, help="PaddleOCR 3.x source checkout")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/train/m3_plate_ppocrv5"))
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Validate manifests/config and print resolved training contract")
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    if PLATE_CHARSET != EXPECTED_CHARSET or len(PLATE_CHARSET) != 31:
        raise ValueError("PLATE_CHARSET must be the 31-character VN contract with CTC blank at class 0")
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or not np.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("epochs and batch-size must be positive")
    config_path = _path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"PP-OCR training config not found: {config_path}")
    base_config = _load_config(config_path)
    dictionary = ROOT / "configs" / "training" / "plate_dict.txt"
    if not dictionary.is_file() or dictionary.read_text(encoding="utf-8-sig").splitlines() != list(PLATE_CHARSET):
        raise ValueError("plate_dict.txt must contain exactly PLATE_CHARSET in order")
    images_dir = _path(args.images_dir) if args.images_dir else None
    rules_path = ROOT / "configs" / "plate_rules.yaml"
    rules = yaml.safe_load(rules_path.read_text(encoding="utf-8-sig"))
    train_rows = _read_list(_path(args.train_list), images_dir, rules)
    val_rows = _read_list(_path(args.val_list), images_dir, rules)
    pretrained = _path(args.pretrained)
    output_dir = resolve_output_dir(args.output_dir)
    if args.device == "cuda":
        device = "cuda"
    elif args.device == "cpu":
        device = "cpu"
    else:
        device = "auto"
    if args.dry_run:
        return {
            "dry_run": True, "model_name": PRETRAINED_NAME, "pretrained": str(pretrained),
            "pretrained_exists": pretrained.is_file(), "charset": PLATE_CHARSET,
            "num_classes": len(PLATE_CHARSET) + 1, "blank_idx": 0, "input_hw": list(INPUT_HW),
            "train_samples": len(train_rows), "val_samples": len(val_rows), "device": device,
        }
    if not pretrained.is_file():
        raise FileNotFoundError(f"Pretrained PP-OCRv5 checkpoint not found: {pretrained}")
    paddleocr_dir = args.paddleocr_dir or (Path(os.environ["PADDLEOCR_DIR"]) if os.environ.get("PADDLEOCR_DIR") else None)
    if paddleocr_dir is None:
        raise ValueError("Pass --paddleocr-dir or set PADDLEOCR_DIR to a PaddleOCR 3.x checkout")
    train_entry = paddleocr_dir.expanduser().resolve() / "tools" / "train.py"
    if not train_entry.is_file():
        raise FileNotFoundError(f"PaddleOCR train entry point not found: {train_entry}")
    if device == "auto":
        try:
            import paddle
        except ImportError as exc:
            raise RuntimeError("PP-OCR fine-tuning requires PaddlePaddle from the training environment") from exc
        device = "cuda" if paddle.device.is_compiled_with_cuda() else "cpu"
    elif device == "cuda":
        try:
            import paddle
        except ImportError as exc:
            raise RuntimeError("PP-OCR fine-tuning requires PaddlePaddle from the training environment") from exc
        if not paddle.device.is_compiled_with_cuda():
            raise ValueError("--device cuda selected but PaddlePaddle has no CUDA support")

    output_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = output_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    source_train_list, source_val_list = _path(args.train_list), _path(args.val_list)
    resume_path = None
    if args.resume:
        resume_path = _path(args.resume)
        if resume_path.is_dir():
            candidates = (resume_path / "weights" / "latest", resume_path / "latest")
            resume_path = next((candidate for candidate in candidates if candidate.with_suffix(".pdparams").is_file()), candidates[0])
        elif resume_path.suffix.lower() == ".pdparams":
            resume_path = resume_path.with_suffix("")
    recorded_config = _resolved_config(
        base_config, output_dir=output_dir,
        train_list=source_train_list, val_list=source_val_list, pretrained=pretrained,
        epochs=args.epochs, batch_size=args.batch_size, device=device,
        lr=args.lr, seed=args.seed, amp=args.amp, workers=args.workers,
    )
    if resume_path is not None:
        recorded_config["Global"]["checkpoints"] = resume_path.resolve().as_posix()
    (output_dir / "config.yml").write_text(
        "# Resolved training settings. The script materializes the source manifests to a temporary directory before calling PaddleOCR.\n"
        + yaml.safe_dump(recorded_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    log_path = output_dir / "train.log"
    with tempfile.TemporaryDirectory(prefix=f"edge_alpr_ppocr_{output_dir.name}_") as temporary_root:
        prepared_root = Path(temporary_root)
        train_list = _materialize(train_rows, prepared_root / "train")
        val_list = _materialize(val_rows, prepared_root / "val")
        runtime_config = _resolved_config(
            base_config, output_dir=output_dir,
            train_list=train_list, val_list=val_list, pretrained=pretrained,
            epochs=args.epochs, batch_size=args.batch_size, device=device,
            lr=args.lr, seed=args.seed, amp=args.amp, workers=args.workers,
        )
        if resume_path is not None:
            runtime_config["Global"]["checkpoints"] = resume_path.resolve().as_posix()
        runtime_config_path = prepared_root / "runtime_config.yml"
        runtime_config_path.write_text(
            yaml.safe_dump(runtime_config, sort_keys=False, allow_unicode=True), encoding="utf-8",
        )
        command = [sys.executable, str(train_entry), "-c", str(runtime_config_path)]
        with log_path.open("a" if args.resume else "w", encoding="utf-8", buffering=1) as log:
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            return_code = process.wait()
    parsed_rows = _parse_training_log(log_path)
    _write_training_metrics(output_dir, parsed_rows, args)
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)
    removed_checkpoints = _remove_intermediate_checkpoints(weights_dir)
    return {
        "dry_run": False, "model_name": PRETRAINED_NAME, "output_dir": str(output_dir),
        "resolved_config": str(output_dir / "config.yml"), "train_samples": len(train_rows), "val_samples": len(val_rows),
        "train_list": str(source_train_list), "val_list": str(source_val_list), "train_log": str(log_path),
        "checkpoint_dir": str(weights_dir), "removed_intermediate_checkpoints": len(removed_checkpoints),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        output_dir = resolve_output_dir(args.output_dir)
        if args.dry_run:
            result = run(args)
        else:
            result = run(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"train_ppocr: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
