"""Fine-tune latin_PP-OCRv5_mobile_rec on raw Vietnamese plate crops."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from scripts.train.train_utils import resolve_output_dir
except ImportError:
    from train_utils import resolve_output_dir

from edge_alpr.plate.rules import normalize_plate_text, validate_vn_plate
from edge_alpr.plate.unwrap import prepare_ocr_image
from edge_alpr.types import PLATE_CHARSET


EXPECTED_CHARSET = "0123456789ABCDEFGHKLMNPRSTUVXYZ"
INPUT_HW = (48, 224)
PRETRAINED_NAME = "latin_PP-OCRv5_mobile_rec"
DEFAULT_PRETRAINED_URL = (
    "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/"
    "latin_PP-OCRv5_mobile_rec_pretrained.pdparams"
)
DEFAULT_PRETRAINED_CACHE = ROOT / "tmp" / "weights" / "pretrained" / "latin_PP-OCRv5_mobile_rec_pretrained.pdparams"
DEFAULT_OUTPUT_DIR = Path("runs/train/m3_plate_ppocrv5_bgr")
DEFAULT_ONNX_OUTPUT = Path("weights/plate_rec_ppocrv5.onnx")
_AUTO_EXPORT_ONNX = Path("__auto_weights__")

_EPOCH_RE = re.compile(r"epoch\s*[:=]\s*\[?\s*(\d+)\s*[/|]\s*(\d+)", re.IGNORECASE)
_CUR_METRIC_RE = re.compile(r"\bcur\s+metric\b", re.IGNORECASE)
_BEST_METRIC_RE = re.compile(r"\bbest\s+metric\b", re.IGNORECASE)
_EVAL_FIELD_RE = re.compile(
    r"\b(acc|norm_edit_dis)\s*[:=]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)


def _configure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _path(value: str | Path) -> Path:
    result = Path(value).expanduser()
    return result.resolve() if result.is_absolute() else (ROOT / result).resolve()


def _resolve_pretrained(value: str | Path, *, allow_download: bool = True) -> Path:
    raw = str(value).strip()
    if raw.lower() == "auto":
        url = DEFAULT_PRETRAINED_URL
        dest = DEFAULT_PRETRAINED_CACHE
    elif raw.startswith(("http://", "https://")):
        url = raw
        filename = Path(urllib.parse.urlparse(url).path).name or "ppocrv5_pretrained.pdparams"
        dest = ROOT / "tmp" / "weights" / "pretrained" / filename
    else:
        return _path(raw)

    if dest.is_file() and dest.stat().st_size > 10_000:
        return dest
    if not allow_download:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    print(f"Đang tải pretrained PP-OCRv5 từ {url} -> {dest} ...", flush=True)
    try:
        urllib.request.urlretrieve(url, str(tmp_path))
        if not tmp_path.is_file() or tmp_path.stat().st_size <= 10_000:
            raise RuntimeError("Tệp tải về không hợp lệ hoặc quá nhỏ")
        tmp_path.replace(dest)
        return dest
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Không tải được pretrained PP-OCRv5 từ {url}: {exc}. "
            "Kiểm tra mạng hoặc tải thủ công rồi truyền đường dẫn qua --pretrained."
        ) from exc


def _guard_output_dir(output_dir: Path, *, resume: bool, exist_ok: bool) -> None:
    if resume or exist_ok or not output_dir.exists():
        return
    artifacts = (
        output_dir / "weights" / "best_accuracy.pdparams",
        output_dir / "weights" / "latest.pdparams",
        output_dir / "weights" / "best_model",
        output_dir / "train_metrics.json",
    )
    if any(path.exists() for path in artifacts):
        raise FileExistsError(
            f"Thư mục đầu ra đã chứa kết quả train cũ: {output_dir}. "
            "Truyền --resume để tiếp tục, --exist-ok để ghi đè, hoặc chọn --output-dir khác."
        )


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
        raw_layout = fields[2].strip() if len(fields) >= 3 else ""
        layout = raw_layout or "plate_1line"
        if layout not in {"plate_1line", "plate_2line"}:
            errors.append(f"line {line_no}: invalid layout {layout!r} (expected 'plate_1line' or 'plate_2line')")
            continue
        image = Path(image_value).expanduser()
        if not image.is_absolute():
            local = ((image_root or path.parent) / image).resolve()
            image = (ROOT / image).resolve() if image_root is None and not local.is_file() else local
        else:
            image = image.resolve()
        if not image.is_file():
            errors.append(f"line {line_no}: image not found: {image}")
            continue
        text = normalize_plate_text(raw_label)
        unsupported = sorted(set(text) - allowed)
        validation = validate_vn_plate(text, rules)
        if not text or unsupported or not validation.valid:
            reason = (
                f"unsupported characters: {''.join(unsupported)}"
                if unsupported
                else getattr(validation, "rejected_reason", None) or "invalid Vietnamese plate"
            )
            errors.append(f"line {line_no}: {reason}")
            continue
        rows.append((image, text, layout))
    if errors:
        preview = "\n".join(errors[:20])
        suffix = f"\n... and {len(errors) - 20} more errors" if len(errors) > 20 else ""
        raise ValueError(f"Invalid PP-OCR manifest {path}:\n{preview}{suffix}")
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    return rows


_read_manifest = _read_list


def _materialize(rows: list[tuple[Path, str, str]], output_dir: Path) -> Path:
    """Use the runtime unwrap/preprocess helper once, then save exact-size BGR pixels."""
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
            plate,
            layout,
            target_hw=INPUT_HW,
            resize_mode="pad_right",
            color_order="BGR",
            mean=0.5,
            std=0.5,
            scale=1.0 / 255.0,
        )
        # Undo normalization so OpenCV writes exact BGR pixels for Paddle's BGR loader.
        pixels = np.clip((tensor.transpose(1, 2, 0) * 0.5 + 0.5) * 255.0, 0, 255).round().astype(np.uint8)
        destination = image_dir / f"{index:08d}.png"
        if not cv2.imwrite(str(destination), pixels):
            raise OSError(f"Could not write prepared PP-OCR image: {destination}")
        lines.append(f"{destination.resolve().as_posix()}\t{text}\n")
    manifest.write_text("".join(lines), encoding="utf-8")
    return manifest


def _resolved_config(
    base: dict[str, Any],
    *,
    output_dir: Path,
    train_list: Path,
    val_list: Path,
    pretrained: Path,
    epochs: int,
    batch_size: int,
    device: str,
    lr: float,
    seed: int,
    amp: bool,
    workers: int,
    train_count: int | None = None,
    eval_batch_step: int = 0,
) -> dict[str, Any]:
    value = copy.deepcopy(base)
    global_cfg = value["Global"]
    global_cfg.update({
        "pretrained_model": pretrained.resolve().as_posix(),
        "save_model_dir": (output_dir.resolve() / "weights").as_posix(),
        "save_res_path": (output_dir.resolve() / "predicts.txt").as_posix(),
        "epoch_num": int(epochs),
        "use_gpu": device != "cpu",
        "character_dict_path": (ROOT / "configs" / "training" / "plate_dict.txt").resolve().as_posix(),
        "max_text_length": 10,
        "seed": int(seed),
        "use_amp": bool(amp),
        "use_space_char": False,
        "d2s_train_image_shape": [3, *INPUT_HW],
    })
    if amp:
        global_cfg.setdefault("amp_level", "O1")
        global_cfg.setdefault("use_dynamic_loss_scaling", True)

    train_drop_last: bool | None = None
    if train_count is not None and train_count > 0:
        train_drop_last = train_count >= int(batch_size)
        if eval_batch_step > 0:
            step = int(eval_batch_step)
        else:
            step = (
                max(1, train_count // int(batch_size))
                if train_drop_last
                else max(1, math.ceil(train_count / int(batch_size)))
            )
        global_cfg["eval_batch_step"] = [0, step]
    elif eval_batch_step > 0:
        global_cfg["eval_batch_step"] = [0, int(eval_batch_step)]

    for section, manifest in (("Train", train_list), ("Eval", val_list)):
        section_cfg = value.get(section, {})
        dataset = section_cfg.get("dataset")
        if not isinstance(dataset, dict):
            raise ValueError(f"PP-OCR config missing {section}.dataset")
        loader = section_cfg.get("loader")
        if isinstance(loader, dict):
            loader["batch_size_per_card"] = int(batch_size)
            loader["num_workers"] = int(workers)
            if section == "Train" and train_drop_last is not None:
                loader["drop_last"] = train_drop_last
        dataset["data_dir"] = "."
        dataset["label_file_list"] = [manifest.resolve().as_posix()]
        for transform in dataset.get("transforms", []):
            if isinstance(transform, dict) and "DecodeImage" in transform:
                decode = transform["DecodeImage"]
                if isinstance(decode, dict):
                    decode["img_mode"] = "BGR"
            if isinstance(transform, dict) and "RecResizeImg" in transform:
                transform["RecResizeImg"]["image_shape"] = [3, *INPUT_HW]
    optimizer = value.get("Optimizer", {})
    lr_config = optimizer.get("lr") if isinstance(optimizer, dict) else None
    if isinstance(lr_config, dict):
        lr_config["learning_rate"] = float(lr)
    global_cfg["checkpoints"] = None
    return value


def _stop_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _parse_training_log(path: Path) -> list[dict[str, float | int]]:
    epoch_pattern = re.compile(r"epoch\s*[:=]\s*\[?\s*(\d+)\s*[/|]\s*(\d+)", re.IGNORECASE)
    number = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    field_pattern = re.compile(rf"\b(loss|norm_edit_dis|acc|lr)\s*[:=]\s*{number}", re.IGNORECASE)
    cur_metric_pattern = re.compile(r"\bcur\s+metric\b", re.IGNORECASE)
    best_metric_pattern = re.compile(r"\bbest\s+metric\b", re.IGNORECASE)

    rows: dict[int, dict[str, float | int]] = {}
    current_epoch: int | None = None

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        epoch_match = epoch_pattern.search(line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1))
            row = rows.setdefault(current_epoch, {"epoch": current_epoch})
            for field, value in field_pattern.findall(line):
                key_map = {
                    "loss": "train_loss",
                    "lr": "learning_rate",
                    "acc": "train_acc",
                    "norm_edit_dis": "train_norm_edit_dis",
                }
                row[key_map[field.lower()]] = float(value)
            continue

        if cur_metric_pattern.search(line) and current_epoch is not None:
            row = rows.setdefault(current_epoch, {"epoch": current_epoch})
            for field, value in field_pattern.findall(line):
                name = field.lower()
                if name == "acc":
                    row["accuracy"] = float(value)
                elif name == "norm_edit_dis":
                    row["norm_edit_dis"] = float(value)
            continue

        if best_metric_pattern.search(line):
            continue

    return [rows[key] for key in sorted(rows)]


def _extract_best_validation(rows: Sequence[dict[str, float | int]]) -> dict[str, float | int | None]:
    best_acc = -1.0
    best_ned = -1.0
    best_epoch: int | None = None
    for row in rows:
        acc = row.get("accuracy")
        if acc is None:
            continue
        acc_val = float(acc)
        ned_val = float(row.get("norm_edit_dis", -1.0))
        if acc_val > best_acc or (math.isclose(acc_val, best_acc) and ned_val > best_ned):
            best_acc = acc_val
            best_ned = ned_val
            best_epoch = int(row["epoch"])
    if best_epoch is None:
        return {"epoch": None, "accuracy": None, "norm_edit_dis": None}
    return {
        "epoch": best_epoch,
        "accuracy": best_acc,
        "norm_edit_dis": best_ned if best_ned >= 0.0 else None,
    }


def _write_training_metrics(
    output_dir: Path,
    rows: list[dict[str, float | int]],
    args: argparse.Namespace,
    *,
    stopped_early: bool = False,
) -> None:
    best_validation = _extract_best_validation(rows)
    payload = {
        "arch": "ppocr",
        "color_order": "BGR",
        "train_list": str(_path(args.train_list)),
        "val_list": str(_path(args.val_list)),
        "stopped_early": bool(stopped_early),
        "patience": int(args.patience),
        "min_delta": float(args.min_delta),
        "best_validation": best_validation,
        "history": rows,
        "log_parser": "PaddleOCR epoch + cur metric summaries",
    }
    (output_dir / "train_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    fields = ["epoch", "train_loss", "train_acc", "accuracy", "norm_edit_dis", "learning_rate"]
    with (output_dir / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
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


def _resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return resolve_output_dir(args.output_dir)
    if args.resume is not None:
        target = _path(args.resume)
        if target.is_dir():
            return target
        return target.parent.parent if target.parent.name == "weights" else target.parent
    return resolve_output_dir(DEFAULT_OUTPUT_DIR)


def _resolve_onnx_output(export_arg: Path) -> Path:
    if export_arg == _AUTO_EXPORT_ONNX:
        return resolve_output_dir(DEFAULT_ONNX_OUTPUT)
    resolved = resolve_output_dir(export_arg)
    if resolved.suffix.lower() != ".onnx":
        return resolved / DEFAULT_ONNX_OUTPUT.name
    return resolved


def _export_best(
    *,
    paddleocr_dir: Path,
    config_path: Path,
    run_dir: Path,
    export_arg: Path,
    val_list: Path,
    images_dir: Path | None = None,
) -> Path:
    output_path = _resolve_onnx_output(export_arg)
    command = [
        sys.executable,
        str(ROOT / "scripts" / "export" / "export_ppocr.py"),
        "--paddleocr-dir",
        str(paddleocr_dir.expanduser().resolve()),
        "--config",
        str(config_path),
        "--run-dir",
        str(run_dir),
        "--checkpoint",
        "auto",
        "--out",
        str(output_path),
        "--val-list",
        str(val_list),
        "--force",
    ]
    if images_dir is not None:
        command.extend(["--images-dir", str(images_dir)])
    print(f"Đang export PP-OCRv5 ONNX -> {output_path} ...", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-list", "--train-manifest", dest="train_list", type=Path, required=True, help="File danh sách ảnh/nhãn OCR")
    parser.add_argument("--val-list", "--val-manifest", dest="val_list", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, help="Base for relative image paths")
    parser.add_argument("--config", type=Path, default=Path("configs/training/m3_rec.yml"))
    parser.add_argument(
        "--pretrained",
        default="tmp/weights/pretrained/latin_PP-OCRv5_mobile_rec_pretrained.pdparams",
        help='Đường dẫn file .pdparams, URL trực tiếp, hoặc "auto" để tự tải bản chính thức',
    )
    parser.add_argument("--paddleocr-dir", type=Path, help="PaddleOCR 3.x source checkout")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Thư mục đầu ra (mặc định runs/train/m3_plate_ppocrv5_bgr, hoặc tự theo thư mục --resume)",
    )
    parser.add_argument("--exist-ok", action="store_true", help="Cho phép ghi đè nếu output-dir đã có kết quả cũ")
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--eval-batch-step", type=int, default=0, help="Số step giữa các lần eval (0 = tự động 1 lần/epoch)")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Dừng sớm sau N lần eval liên tiếp không cải thiện val acc (0 để tắt; mặc định 15)",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.0,
        help="Mức tăng tối thiểu của val acc để tính là có cải thiện (mặc định 0.0)",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--export-onnx",
        nargs="?",
        const=_AUTO_EXPORT_ONNX,
        default=None,
        type=Path,
        help="Xuất checkpoint tốt nhất tới ONNX sau khi train (mặc định weights/plate_rec_ppocrv5.onnx)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate manifests/config and print resolved training contract")
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    if PLATE_CHARSET != EXPECTED_CHARSET or len(PLATE_CHARSET) != 31:
        raise ValueError("PLATE_CHARSET must be the 31-character VN contract with CTC blank at class 0")
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.workers < 0
        or args.eval_batch_step < 0
        or args.patience < 0
        or not np.isfinite(args.lr)
        or args.lr <= 0
        or not np.isfinite(args.min_delta)
        or args.min_delta < 0
    ):
        raise ValueError(
            "epochs, batch-size, and lr must be positive; "
            "workers, eval-batch-step, patience, and min-delta must be non-negative"
        )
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
    pretrained = _resolve_pretrained(args.pretrained, allow_download=not args.dry_run)
    output_dir = _resolve_run_dir(args)

    if args.device == "cuda":
        device = "cuda"
    elif args.device == "cpu":
        device = "cpu"
    else:
        device = "auto"

    if args.dry_run:
        return {
            "dry_run": True,
            "model_name": PRETRAINED_NAME,
            "color_order": "BGR",
            "pretrained": str(pretrained),
            "pretrained_exists": pretrained.is_file(),
            "charset": PLATE_CHARSET,
            "num_classes": len(PLATE_CHARSET) + 1,
            "blank_idx": 0,
            "input_hw": list(INPUT_HW),
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "device": device,
        }

    if not pretrained.is_file():
        raise FileNotFoundError(
            f"Pretrained PP-OCRv5 checkpoint not found: {pretrained}. "
            'Truyền --pretrained auto để tự tải hoặc chỉ định đúng file .pdparams.'
        )
    paddleocr_dir = args.paddleocr_dir or (Path(os.environ["PADDLEOCR_DIR"]) if os.environ.get("PADDLEOCR_DIR") else None)
    if paddleocr_dir is None:
        raise ValueError("Pass --paddleocr-dir or set PADDLEOCR_DIR to a PaddleOCR 3.x checkout")
    train_entry = paddleocr_dir.expanduser().resolve() / "tools" / "train.py"
    if not train_entry.is_file():
        raise FileNotFoundError(f"PaddleOCR train entry point not found: {train_entry}")

    resume_path: Path | None = None
    if args.resume:
        resume_path = _path(args.resume)
        if resume_path.is_dir():
            candidates = (resume_path / "weights" / "latest", resume_path / "latest")
            resume_path = next((candidate for candidate in candidates if candidate.with_suffix(".pdparams").is_file()), candidates[0])
        elif resume_path.suffix.lower() == ".pdparams":
            resume_path = resume_path.with_suffix("")
        if not resume_path.with_suffix(".pdparams").is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint resume PP-OCR: {resume_path.with_suffix('.pdparams')}")

    _guard_output_dir(output_dir, resume=bool(resume_path), exist_ok=bool(args.exist_ok))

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

    recorded_config = _resolved_config(
        base_config,
        output_dir=output_dir,
        train_list=source_train_list,
        val_list=source_val_list,
        pretrained=pretrained,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=device,
        lr=args.lr,
        seed=args.seed,
        amp=args.amp,
        workers=args.workers,
        train_count=len(train_rows),
        eval_batch_step=args.eval_batch_step,
    )
    if resume_path is not None:
        recorded_config["Global"]["checkpoints"] = resume_path.resolve().as_posix()
    (output_dir / "config.yaml").write_text(
        "# Resolved training settings. The script materializes the source manifests to a temporary directory before calling PaddleOCR.\n"
        + yaml.safe_dump(recorded_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    log_path = output_dir / "train.log"
    child_env = os.environ.copy()
    child_env.setdefault("PYTHONIOENCODING", "utf-8")

    best_acc = -1.0
    best_ned = -1.0
    no_improve_evals = 0
    if resume_path is not None and log_path.is_file():
        prev_best = _extract_best_validation(_parse_training_log(log_path))
        if prev_best.get("accuracy") is not None:
            best_acc = float(prev_best["accuracy"])
        if prev_best.get("norm_edit_dis") is not None:
            best_ned = float(prev_best["norm_edit_dis"])

    stopped_early = False
    pending_early_stop = False
    early_stop_epoch: int | None = None
    current_epoch: int | None = None
    patience = int(args.patience)
    min_delta = float(args.min_delta)

    with tempfile.TemporaryDirectory(prefix=f"edge_alpr_ppocr_{output_dir.name}_") as temporary_root:
        prepared_root = Path(temporary_root)
        train_list = _materialize(train_rows, prepared_root / "train")
        val_list = _materialize(val_rows, prepared_root / "val")
        runtime_config = _resolved_config(
            base_config,
            output_dir=output_dir,
            train_list=train_list,
            val_list=val_list,
            pretrained=pretrained,
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=device,
            lr=args.lr,
            seed=args.seed,
            amp=args.amp,
            workers=args.workers,
            train_count=len(train_rows),
            eval_batch_step=args.eval_batch_step,
        )
        if resume_path is not None:
            runtime_config["Global"]["checkpoints"] = resume_path.resolve().as_posix()
        runtime_config_path = prepared_root / "runtime_config.yml"
        runtime_config_path.write_text(
            yaml.safe_dump(runtime_config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        command = [sys.executable, str(train_entry), "-c", str(runtime_config_path)]
        with log_path.open("a" if args.resume else "w", encoding="utf-8", buffering=1) as log:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)

                epoch_match = _EPOCH_RE.search(line)
                if epoch_match:
                    current_epoch = int(epoch_match.group(1))

                if patience > 0 and _CUR_METRIC_RE.search(line):
                    fields = {k.lower(): float(v) for k, v in _EVAL_FIELD_RE.findall(line)}
                    if "acc" in fields:
                        cur_acc = fields["acc"]
                        cur_ned = fields.get("norm_edit_dis", -1.0)
                        improved = (
                            cur_acc > best_acc + min_delta
                            or (
                                math.isclose(cur_acc, best_acc, abs_tol=max(min_delta, 1e-9))
                                and cur_ned > best_ned + 1e-6
                            )
                        )
                        if improved:
                            best_acc = cur_acc
                            best_ned = cur_ned
                            no_improve_evals = 0
                        else:
                            no_improve_evals += 1
                            if no_improve_evals >= patience:
                                pending_early_stop = True
                                early_stop_epoch = current_epoch
                    continue

                if pending_early_stop and _BEST_METRIC_RE.search(line):
                    stopped_early = True
                    msg = (
                        f"[train_ppocr] Early stopping tại epoch {early_stop_epoch or '?'}: "
                        f"val acc không cải thiện sau {no_improve_evals} lần eval liên tiếp "
                        f"(best acc={best_acc:.6f}, norm_edit_dis={best_ned:.6f}).\n"
                    )
                    print(msg, end="", flush=True)
                    log.write(msg)
                    _stop_process(process)
                    break

            process.stdout.close()
            return_code = process.wait()

    parsed_rows = _parse_training_log(log_path)
    _write_training_metrics(output_dir, parsed_rows, args, stopped_early=stopped_early)
    if return_code and not stopped_early:
        raise subprocess.CalledProcessError(return_code, command)

    removed_checkpoints = _remove_intermediate_checkpoints(weights_dir)
    duplicate_best = weights_dir / "best_model"
    best_accuracy_file = weights_dir / "best_accuracy.pdparams"
    if duplicate_best.is_dir() and best_accuracy_file.is_file() and best_accuracy_file.stat().st_size > 0:
        shutil.rmtree(duplicate_best)

    exported_onnx: Path | None = None
    if args.export_onnx is not None:
        exported_onnx = _export_best(
            paddleocr_dir=paddleocr_dir,
            config_path=config_path,
            run_dir=output_dir,
            export_arg=args.export_onnx,
            val_list=source_val_list,
            images_dir=images_dir,
        )

    best_validation = _extract_best_validation(parsed_rows)
    result: dict[str, Any] = {
        "dry_run": False,
        "model_name": PRETRAINED_NAME,
        "color_order": "BGR",
        "output_dir": str(output_dir),
        "resolved_config": str(output_dir / "config.yaml"),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "train_list": str(source_train_list),
        "val_list": str(source_val_list),
        "train_log": str(log_path),
        "checkpoint_dir": str(weights_dir),
        "best_validation": best_validation,
        "stopped_early": stopped_early,
        "removed_intermediate_checkpoints": len(removed_checkpoints),
    }
    if exported_onnx is not None:
        result["exported_onnx"] = str(exported_onnx)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8_console()
    args = build_parser().parse_args(argv)
    try:
        result = run(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"train_ppocr: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
