"""Fine-tune pretrained D-FINE-N on the shared four-class M1 YOLO split."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import csv
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from typing import Any, Sequence
import warnings

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

try:
    from scripts.train.train_utils import EpochProgress, resolve_output_dir, tee_to_log
except ImportError:
    from train_utils import EpochProgress, resolve_output_dir, tee_to_log

try:
    from scripts.train.dfine_utils import (
        DEFAULT_PRETRAINED, DFINE_INPUT_HW, YoloRecord, build_dfine_model,
        load_yolo_targets, prepare_dfine_image_and_targets, read_yolo_split,
        save_dfine_checkpoint,
    )
except ImportError:  # Direct execution with scripts/train as sys.path[0].
    from dfine_utils import (
        DEFAULT_PRETRAINED, DFINE_INPUT_HW, YoloRecord, build_dfine_model,
        load_yolo_targets, prepare_dfine_image_and_targets, read_yolo_split,
        save_dfine_checkpoint,
    )

from edge_alpr.types import VEHICLE_CLASSES


DEFAULT_NAME = "m1_vehicle_dfine_n"
DEFAULT_ONNX_OUTPUT = Path("weights/vehicle_dfine_n.onnx")
_AUTO_EXPORT_ONNX = Path("__auto_weights__")
IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)


def _configure_cli_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _class_names(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, Mapping):
        try:
            return [str(value[index] if index in value else value[str(index)]) for index in range(len(value))]
        except (KeyError, TypeError) as exc:
            raise ValueError("data.yaml names phải có ID liên tục bắt đầu từ 0") from exc
    raise ValueError("data.yaml cần names là danh sách hoặc mapping")


def validate_m1_dataset(data_yaml: str | Path) -> dict[str, Any]:
    """Validate that data.yaml matches the four-class M1 contract."""
    path = Path(data_yaml).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy data.yaml: {path}")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"data.yaml không hợp lệ: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("data.yaml phải là YAML mapping")

    expected = list(VEHICLE_CLASSES)
    try:
        nc = int(payload["nc"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("data.yaml cần nc khớp với hợp đồng M1") from exc
    names = _class_names(payload.get("names"))
    if nc != len(expected) or names != expected:
        raise ValueError(
            f"data.yaml lệch hợp đồng M1: cần nc={len(expected)}, names={expected}; "
            f"nhận nc={nc}, names={names}"
        )
    for split in ("train", "val"):
        if split not in payload or not payload[split]:
            raise ValueError(f"data.yaml thiếu đường dẫn {split}")
    return {"data": str(path), "nc": nc, "names": names}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="data.yaml của split YOLO M1 dùng chung")
    parser.add_argument("--pretrained", default=DEFAULT_PRETRAINED, help="HF model ID hoặc thư mục pretrained D-FINE")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", "--batch", dest="batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=3)
    parser.add_argument("--warmup-epochs", type=int, default=2, help="Số epoch tăng dần LR đầu giai đoạn train")
    parser.add_argument("--patience", type=int, default=20, help="Số epoch không cải thiện mAP50 trước khi dừng sớm (0 = tắt)")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="auto", help='"auto", "cpu", "cuda", "0", ...')
    parser.add_argument("--output-dir", type=Path, default=None, help="Thư mục run đầy đủ, neo vào gốc repo (mặc định runs/train/m1_vehicle_dfine_n)")
    parser.add_argument("--project", type=Path, default=Path("runs/train"))
    parser.add_argument("--name", default=None, help="Tên run (mặc định m1_vehicle_dfine_n)")
    parser.add_argument(
        "--exist-ok",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Cho phép ghi đè thư mục run đã có checkpoint (mặc định chặn để tránh mất kết quả cũ)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Đường dẫn tới last.pt / last_checkpoint.pt hoặc thư mục run cũ để chạy tiếp",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", "--num-workers", dest="workers", type=int, default=2)
    parser.add_argument(
        "--export-onnx",
        nargs="?",
        const=_AUTO_EXPORT_ONNX,
        default=None,
        type=Path,
        help="Xuất weights/best/ tới ONNX sau khi train (mặc định weights/vehicle_dfine_n.onnx ở gốc dự án)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Kiểm tra dữ liệu và chạy một forward/loss/backward")
    return parser


def _torch_device(value: str):
    import torch

    normalized = value.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized in {"", "cpu"}:
        return torch.device("cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda được chọn nhưng CUDA không khả dụng")
        return torch.device("cuda")
    if normalized.isdigit():
        if not torch.cuda.is_available():
            raise RuntimeError(f"--device {value} được chọn nhưng CUDA không khả dụng")
        return torch.device(f"cuda:{normalized}")
    if normalized.startswith("cuda:") and normalized[5:].isdigit():
        if not torch.cuda.is_available():
            raise RuntimeError(f"--device {value} được chọn nhưng CUDA không khả dụng")
        return torch.device(normalized)
    raise ValueError('--device nhận "auto", "cpu", "cuda", "cuda:N" hoặc chỉ số GPU như "0"')


def _backbone(model: Any) -> Any:
    for candidate in (getattr(getattr(model, "model", None), "backbone", None), getattr(model, "backbone", None)):
        if candidate is not None:
            return candidate
    raise ValueError("Không tìm thấy backbone trong DFineForObjectDetection")


def _set_backbone_frozen(model: Any, frozen: bool) -> None:
    backbone = _backbone(model)
    for parameter in backbone.parameters():
        parameter.requires_grad_(not frozen)
    if frozen:
        backbone.eval()


def _make_lr_lambda(total_epochs: int, warmup_epochs: int, min_lr_ratio: float = 0.01):
    warmup = min(max(0, warmup_epochs), max(0, total_epochs - 1))
    decay_epochs = max(1, total_epochs - warmup)

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return 0.1 + 0.9 * (epoch / warmup)
        progress = min(1.0, max(0.0, (epoch - warmup) / decay_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return lr_lambda


def _check_output_dir_safe(output_dir: Path, *, resume: Path | None, exist_ok: bool) -> None:
    if resume is not None or exist_ok:
        return
    existing_artifacts = (
        output_dir / "weights" / "best",
        output_dir / "weights" / "last.pt",
        output_dir / "weights" / "last_checkpoint.pt",
        output_dir / "best",
    )
    if any(path.exists() for path in existing_artifacts):
        raise FileExistsError(
            f"Thư mục run đã chứa checkpoint cũ: {output_dir}. "
            "Hãy đổi --output-dir mới, dùng --resume để chạy tiếp, hoặc thêm --exist-ok để ghi đè."
        )


class DFineDataset:
    def __init__(self, records: Sequence[YoloRecord], *, augment: bool):
        self.records = list(records)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        import cv2
        import torch

        record = self.records[index]
        image = cv2.imread(str(record.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Không đọc được ảnh: {record.image_path}")
        class_ids, boxes = load_yolo_targets(record.label_path)
        tensor, class_ids, boxes = prepare_dfine_image_and_targets(
            image, class_ids, boxes, augment=self.augment
        )
        labels = {
            "class_labels": torch.as_tensor(class_ids, dtype=torch.long),
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
        }
        return torch.from_numpy(tensor), labels


def _dataset_type():
    return DFineDataset


def _collate(batch: Sequence[tuple[Any, Any]]):
    import torch

    images, labels = zip(*batch)
    return torch.stack(images, dim=0), list(labels)


def _box_xyxy(boxes):
    import torch

    cx, cy, width, height = boxes.unbind(-1)
    return torch.stack((cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2), dim=-1)


def _box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if boxes.size == 0:
        return np.empty((0,), dtype=np.float32)
    left_top = np.maximum(box[:2], boxes[:, :2])
    right_bottom = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.prod(np.maximum(right_bottom - left_top, 0.0), axis=1)
    area_a = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_b = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0) * np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    return intersection / np.maximum(area_a + area_b - intersection, 1e-12)


def _average_precision(matches: np.ndarray, positives: int) -> float:
    if positives <= 0:
        return float("nan")
    if matches.size == 0:
        return 0.0
    true_positive = np.cumsum(matches.astype(np.float64))
    false_positive = np.cumsum(1.0 - matches.astype(np.float64))
    recall = true_positive / positives
    precision = true_positive / np.maximum(true_positive + false_positive, 1e-12)
    return float(np.mean([np.max(precision[recall >= threshold], initial=0.0) for threshold in np.linspace(0.0, 1.0, 101)]))


def evaluate(model: Any, loader: Any, device: Any, *, amp: bool = True) -> dict[str, Any]:
    import torch

    model.eval()
    total_loss = 0.0
    count = 0
    predictions: list[tuple[int, float, np.ndarray, int]] = []
    num_classes = len(VEHICLE_CLASSES)
    positives = np.zeros(num_classes, dtype=np.int64)
    target_sets: list[tuple[np.ndarray, np.ndarray]] = []
    image_offset = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels_device = [{key: value.to(device, non_blocking=True) for key, value in item.items()} for item in labels]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
                output = model(pixel_values=images, labels=labels_device)
            batch = int(images.shape[0])
            total_loss += float(output.loss.detach().item()) * batch
            count += batch
            logits = output.logits[..., :num_classes].detach().float().sigmoid().cpu().numpy()
            pred_boxes = _box_xyxy(output.pred_boxes.detach().float()).cpu().numpy()
            for batch_index, target in enumerate(labels):
                target_classes = target["class_labels"].numpy()
                target_boxes = _box_xyxy(target["boxes"]).numpy()
                target_sets.append((target_classes, target_boxes))
                positives += np.bincount(target_classes, minlength=num_classes)
                for query in range(logits.shape[1]):
                    cls_id = int(np.argmax(logits[batch_index, query]))
                    predictions.append((
                        cls_id,
                        float(logits[batch_index, query, cls_id]),
                        pred_boxes[batch_index, query],
                        image_offset + batch_index,
                    ))
            image_offset += batch

    num_thresholds = len(IOU_THRESHOLDS)
    per_class_ap50: dict[str, float | None] = {}
    per_class_ap50_95: dict[str, float | None] = {}

    for class_id, class_name in enumerate(VEHICLE_CLASSES):
        pos = int(positives[class_id])
        if pos <= 0:
            per_class_ap50[class_name] = None
            per_class_ap50_95[class_name] = None
            continue
        class_predictions = [item for item in predictions if item[0] == class_id]
        class_predictions.sort(key=lambda item: -item[1])
        if not class_predictions:
            per_class_ap50[class_name] = 0.0
            per_class_ap50_95[class_name] = 0.0
            continue

        gt_by_image: dict[int, np.ndarray] = {}
        matched_by_image: dict[int, np.ndarray] = {}
        for img_idx, (target_classes, target_boxes) in enumerate(target_sets):
            select = np.flatnonzero(target_classes == class_id)
            if select.size:
                gt_by_image[img_idx] = target_boxes[select]
                matched_by_image[img_idx] = np.zeros((num_thresholds, select.size), dtype=bool)

        matches = np.zeros((len(class_predictions), num_thresholds), dtype=bool)
        for pred_idx, (_, _, box, img_idx) in enumerate(class_predictions):
            gt_boxes = gt_by_image.get(img_idx)
            if gt_boxes is None:
                continue
            ious = _box_iou(box, gt_boxes)
            if float(np.max(ious)) < 0.5:
                continue
            img_matched = matched_by_image[img_idx]
            for t_idx, thresh in enumerate(IOU_THRESHOLDS):
                available = ~img_matched[t_idx]
                if not np.any(available):
                    continue
                cand_ious = np.where(available, ious, -1.0)
                best_pos = int(np.argmax(cand_ious))
                if cand_ious[best_pos] >= thresh:
                    img_matched[t_idx, best_pos] = True
                    matches[pred_idx, t_idx] = True

        aps = [_average_precision(matches[:, t_idx], pos) for t_idx in range(num_thresholds)]
        per_class_ap50[class_name] = float(aps[0])
        per_class_ap50_95[class_name] = float(np.mean(aps))

    valid_ap50 = [v for v in per_class_ap50.values() if v is not None and math.isfinite(v)]
    valid_ap50_95 = [v for v in per_class_ap50_95.values() if v is not None and math.isfinite(v)]
    return {
        "val_loss": total_loss / max(1, count),
        "map50": float(np.mean(valid_ap50)) if valid_ap50 else 0.0,
        "map50_95": float(np.mean(valid_ap50_95)) if valid_ap50_95 else 0.0,
        "per_class_ap50": per_class_ap50,
        "per_class_ap50_95": per_class_ap50_95,
    }


def _train_one_epoch(model: Any, loader: Any, optimizer: Any, scaler: Any, device: Any, *, grad_accum: int, amp: bool, freeze_backbone: bool) -> float:
    import torch
    import torch.nn.utils as nn_utils

    model.train()
    _set_backbone_frozen(model, freeze_backbone)
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    samples = 0
    num_batches = len(loader)
    for batch_index, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = [{key: value.to(device, non_blocking=True) for key, value in item.items()} for item in labels]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            output = model(pixel_values=images, labels=labels)
            loss = output.loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"D-FINE loss không hữu hạn: {loss.detach().item()}")
        scaler.scale(loss / grad_accum).backward()
        total_loss += float(loss.detach().item()) * len(images)
        samples += len(images)
        step_now = (batch_index + 1) % grad_accum == 0 or batch_index + 1 == num_batches
        if step_now:
            remainder = (batch_index + 1) % grad_accum
            if remainder:
                correction = grad_accum / remainder
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(correction)
            scaler.unscale_(optimizer)
            nn_utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        if (batch_index + 1) % 50 == 0 or batch_index + 1 == num_batches:
            print(f"  batch {batch_index + 1}/{num_batches} | loss={total_loss / max(samples, 1):.4f}", flush=True)
    return total_loss / max(samples, 1)


def _save_last_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    import torch

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def _resolve_resume_target(resume_arg: Path | None) -> tuple[Path | None, Path | None]:
    if resume_arg is None:
        return None, None
    target = resolve_output_dir(resume_arg)
    if not target.exists():
        raise FileNotFoundError(f"Không tìm thấy đường dẫn resume: {target}")
    if target.is_file():
        return target, None
    for ckpt_candidate in (
        target / "weights" / "last.pt",
        target / "weights" / "last_checkpoint.pt",
        target / "last_checkpoint.pt",
    ):
        if ckpt_candidate.is_file():
            return ckpt_candidate, None
    if (target / "weights" / "best").is_dir() or (target / "best").is_dir():
        return None, target
    raise FileNotFoundError(f"Thư mục {target} không chứa weights/last.pt hoặc weights/best/")


def _resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return resolve_output_dir(args.output_dir)
    if args.resume is not None:
        ckpt_file, legacy_resume_dir = _resolve_resume_target(args.resume)
        if ckpt_file is not None:
            return ckpt_file.parent.parent if ckpt_file.parent.name == "weights" else ckpt_file.parent
        if legacy_resume_dir is not None:
            return legacy_resume_dir
    project = getattr(args, "project", Path("runs/train"))
    run_name = getattr(args, "name", None) or DEFAULT_NAME
    return resolve_output_dir(project) / run_name


def _run_config(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in vars(args).items():
        payload[key] = str(resolve_output_dir(value)) if isinstance(value, Path) else value
    payload["output_dir"] = str(output_dir)
    payload["checkpoint_dir"] = str(output_dir / "weights")
    payload["input_hw"] = list(DFINE_INPUT_HW)
    payload["class_names"] = list(VEHICLE_CLASSES)
    return payload


def _write_results_csv(output_dir: Path, history: Sequence[dict[str, Any]]) -> None:
    class_fields = [f"ap50_{name}" for name in VEHICLE_CLASSES]
    fields = ["epoch", "train_loss", "val_loss", "map50", "map50_95", *class_fields, "learning_rate", "backbone_frozen"]
    with (output_dir / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in history:
            validation = row.get("validation", {})
            per_class = validation.get("per_class_ap50", {}) or {}
            rates = row.get("lr", [])
            record: dict[str, Any] = {
                "epoch": row.get("epoch"),
                "train_loss": row.get("train_loss"),
                "val_loss": validation.get("val_loss"),
                "map50": validation.get("map50"),
                "map50_95": validation.get("map50_95"),
                "learning_rate": rates[-1] if rates else None,
                "backbone_frozen": row.get("backbone_frozen"),
            }
            for name in VEHICLE_CLASSES:
                record[f"ap50_{name}"] = per_class.get(name)
            writer.writerow(record)


def _format_class_ap(per_class_ap50: Mapping[str, float | None]) -> str:
    parts = []
    for name in VEHICLE_CLASSES:
        val = per_class_ap50.get(name)
        parts.append(f"{name}={val:.4f}" if isinstance(val, (int, float)) and math.isfinite(val) else f"{name}=n/a")
    return " ".join(parts)


def _resolve_onnx_output(export_arg: Path) -> Path:
    if export_arg == _AUTO_EXPORT_ONNX:
        return resolve_output_dir(DEFAULT_ONNX_OUTPUT)
    resolved = resolve_output_dir(export_arg)
    if resolved.suffix.lower() != ".onnx":
        return resolved / DEFAULT_ONNX_OUTPUT.name
    return resolved


def _export_best(best_dir: Path, export_arg: Path, *, val_data: Path | None = None) -> Path:
    if not best_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy checkpoint best/ để export ONNX: {best_dir}")
    output_path = _resolve_onnx_output(export_arg)
    command = [
        sys.executable,
        str(ROOT / "scripts" / "export" / "export_dfine_onnx.py"),
        "--weights",
        str(best_dir),
        "--output",
        str(output_path),
    ]
    if val_data is not None:
        command.extend(["--val-data", str(val_data)])
    print(f"Đang export D-FINE ONNX -> {output_path} ...", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    return output_path


def _is_better_checkpoint(
    map50: float, map50_95: float, loss: float,
    best_map: float, best_map50_95: float, best_loss: float,
) -> bool:
    """Use the same validation ranking for live training and historical resume."""
    return (
        map50 > best_map
        or (math.isclose(map50, best_map) and map50_95 > best_map50_95)
        or (
            math.isclose(map50, best_map)
            and math.isclose(map50_95, best_map50_95)
            and loss < best_loss
        )
    )


def run_training(args: argparse.Namespace) -> int:
    import torch
    from torch.utils.data import DataLoader

    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1 or args.workers < 0:
        raise ValueError("epochs, batch-size, grad-accum phải dương và workers không âm")
    if args.lr <= 0 or args.backbone_lr_mult <= 0 or args.weight_decay < 0:
        raise ValueError("lr và backbone-lr-mult phải dương; weight-decay không âm")
    if args.freeze_backbone_epochs < 0 or args.warmup_epochs < 0 or args.patience < 0:
        raise ValueError("freeze-backbone-epochs, warmup-epochs và patience không được âm")

    output_dir = _resolve_run_dir(args)
    if not args.dry_run:
        _check_output_dir_safe(output_dir, resume=args.resume, exist_ok=args.exist_ok)

    ckpt_file, legacy_resume_dir = _resolve_resume_target(args.resume)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = _torch_device(args.device)
    args.data = resolve_output_dir(args.data)
    validate_m1_dataset(args.data)
    train_records = read_yolo_split(args.data, "train")
    val_records = read_yolo_split(args.data, "val")

    if legacy_resume_dir is not None:
        best_dir = legacy_resume_dir / "weights" / "best"
        if not best_dir.is_dir():
            best_dir = legacy_resume_dir / "best"
        model_source = str(best_dir)
        local_only = True
    else:
        model_source = (
            str(resolve_output_dir(args.pretrained))
            if Path(args.pretrained).suffix and resolve_output_dir(args.pretrained).exists()
            else args.pretrained
        )
        local_only = Path(model_source).exists()

    model = build_dfine_model(model_source, local_files_only=local_only).to(device)
    train_dataset_type = _dataset_type()
    pin_memory = device.type == "cuda"
    persistent_workers = args.workers > 0 and not args.dry_run
    train_loader = DataLoader(
        train_dataset_type(train_records, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        collate_fn=_collate,
    )
    val_loader = DataLoader(
        train_dataset_type(val_records, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        collate_fn=_collate,
    )
    backbone_parameters = list(_backbone(model).parameters())
    backbone_ids = {id(parameter) for parameter in backbone_parameters}
    optimizer = torch.optim.AdamW([
        {"params": [p for p in backbone_parameters if p.requires_grad], "lr": args.lr * args.backbone_lr_mult},
        {"params": [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids], "lr": args.lr},
    ], weight_decay=args.weight_decay)
    scaler_enabled = args.amp and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    if args.dry_run:
        _train_one_epoch(
            model, [next(iter(train_loader))], optimizer, scaler, device,
            grad_accum=1, amp=False, freeze_backbone=False,
        )
        print(json.dumps({
            "dry_run": True,
            "data": str(args.data),
            "train_images": len(train_records),
            "val_images": len(val_records),
            "device": str(device),
            "effective_batch_size": args.batch_size * args.grad_accum,
            "output_dir": str(output_dir),
        }, ensure_ascii=False, indent=2), flush=True)
        return 0

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=_make_lr_lambda(args.epochs, args.warmup_epochs),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = output_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(_run_config(args, output_dir), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    metrics: dict[str, Any] = {
        "arch": "dfine",
        "class_names": list(VEHICLE_CLASSES),
        "input_hw": list(DFINE_INPUT_HW),
        "pretrained": str(args.pretrained),
        "seed": args.seed,
        "history": [],
        "best_epoch": None,
    }
    start_epoch = 0
    best_map, best_map50_95, best_loss = -1.0, -1.0, float("inf")
    epochs_without_improve = 0

    if ckpt_file is not None:
        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"])
        try:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        except (KeyError, ValueError):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                for _ in range(start_epoch):
                    scheduler.step()
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"])
        if "numpy_rng_state" in ckpt:
            np.random.set_state(ckpt["numpy_rng_state"])
        if "python_rng_state" in ckpt:
            random.setstate(ckpt["python_rng_state"])
        best_map = float(ckpt.get("best_map", -1.0))
        best_map50_95 = float(ckpt.get("best_map50_95", -1.0))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        epochs_without_improve = int(ckpt.get("epochs_without_improve", 0))
        if isinstance(ckpt.get("metrics"), dict):
            metrics = ckpt["metrics"]
        print(
            f"Resumed full state from {ckpt_file} at epoch {start_epoch}/{args.epochs} (best_map50={best_map:.4f})",
            flush=True,
        )
    elif legacy_resume_dir is not None:
        metrics_path = legacy_resume_dir / "train_metrics.json"
        if metrics_path.is_file():
            loaded_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if isinstance(loaded_metrics, dict):
                metrics = loaded_metrics
                history = metrics.get("history", [])
                if history:
                    start_epoch = int(history[-1].get("epoch", len(history)))
                    for row in history:
                        val_info = row.get("validation", {})
                        map50 = float(val_info.get("map50", -1.0))
                        map50_95 = float(val_info.get("map50_95", -1.0))
                        vloss = float(val_info.get("val_loss", float("inf")))
                        if _is_better_checkpoint(map50, map50_95, vloss, best_map, best_map50_95, best_loss):
                            best_map, best_map50_95, best_loss = map50, map50_95, vloss
                            metrics["best_epoch"] = int(row.get("epoch", 0))
                    if metrics.get("best_epoch"):
                        epochs_without_improve = max(0, start_epoch - int(metrics["best_epoch"]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for _ in range(start_epoch):
                scheduler.step()
        print(
            f"Resumed weights & metrics from {legacy_resume_dir} at epoch {start_epoch}/{args.epochs} (best_map50={best_map:.4f})",
            flush=True,
        )

    _write_results_csv(output_dir, metrics.get("history", []))
    if start_epoch >= args.epochs:
        print(f"Training already completed ({start_epoch}/{args.epochs} epochs).", flush=True)
        if args.export_onnx is not None:
            _export_best(weights_dir / "best", args.export_onnx, val_data=args.data)
        return 0

    progress = EpochProgress(args.epochs, "D-FINE")
    try:
        for epoch in range(start_epoch, args.epochs):
            frozen = epoch < args.freeze_backbone_epochs
            current_lrs = [float(group["lr"]) for group in optimizer.param_groups]
            train_loss = _train_one_epoch(
                model, train_loader, optimizer, scaler, device,
                grad_accum=args.grad_accum, amp=args.amp, freeze_backbone=frozen,
            )
            val = evaluate(model, val_loader, device, amp=args.amp)
            scheduler.step()
            row = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation": val,
                "backbone_frozen": frozen,
                "lr": current_lrs,
            }
            metrics["history"].append(row)
            _write_results_csv(output_dir, metrics["history"])

            current_map = float(val["map50"])
            current_map50_95 = float(val["map50_95"])
            current_loss = float(val["val_loss"])
            progress.update(
                epoch + 1,
                loss=train_loss,
                metrics={"val_loss": current_loss, "mAP50": current_map, "mAP50-95": current_map50_95},
                lr=current_lrs[-1],
            )
            print(
                f"  val Ep {epoch + 1}/{args.epochs} | loss={current_loss:.4f} "
                f"mAP50={current_map:.4f} mAP50-95={current_map50_95:.4f} | "
                f"{_format_class_ap(val['per_class_ap50'])}",
                flush=True,
            )

            improved = _is_better_checkpoint(
                current_map, current_map50_95, current_loss, best_map, best_map50_95, best_loss
            )
            if improved:
                best_map, best_map50_95, best_loss = current_map, current_map50_95, current_loss
                epochs_without_improve = 0
                metrics["best_epoch"] = epoch + 1
                save_dfine_checkpoint(
                    model,
                    weights_dir / "best",
                    metadata={"epoch": epoch + 1, "map50": best_map, "map50_95": best_map50_95},
                )
            else:
                epochs_without_improve += 1

            (output_dir / "train_metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _save_last_checkpoint(
                weights_dir / "last.pt",
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "torch_rng_state": torch.get_rng_state(),
                    "numpy_rng_state": np.random.get_state(),
                    "python_rng_state": random.getstate(),
                    "best_map": best_map,
                    "best_map50_95": best_map50_95,
                    "best_loss": best_loss,
                    "epochs_without_improve": epochs_without_improve,
                    "metrics": metrics,
                },
            )
            if args.patience > 0 and epochs_without_improve >= args.patience:
                print(
                    f"Early stopping at epoch {epoch + 1}/{args.epochs} "
                    f"(không cải thiện {args.patience} epoch; best_epoch={metrics['best_epoch']}, best_map50={best_map:.4f}).",
                    flush=True,
                )
                break
    finally:
        progress.close()
    if args.export_onnx is not None:
        _export_best(weights_dir / "best", args.export_onnx, val_data=args.data)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    _configure_cli_encoding()
    args = build_parser().parse_args(argv)
    try:
        if not args.dry_run:
            output_dir = _resolve_run_dir(args)
            _check_output_dir_safe(output_dir, resume=args.resume, exist_ok=args.exist_ok)
            output_dir.mkdir(parents=True, exist_ok=True)
            with tee_to_log(output_dir / "train.log", append=bool(args.resume)):
                return run_training(args)
        return run_training(args)
    except (ArithmeticError, OSError, RuntimeError, ValueError, yaml.YAMLError, subprocess.CalledProcessError) as exc:
        print(f"train_dfine: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
