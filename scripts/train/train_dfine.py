"""Fine-tune pretrained D-FINE-N on the shared four-class M1 YOLO split."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Sequence
import warnings

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
try:
    from scripts.train.train_utils import EpochProgress, resolve_output_dir, tee_to_log
except ImportError:
    from train_utils import EpochProgress, resolve_output_dir, tee_to_log
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

try:
    from scripts.train.dfine_utils import (
        DEFAULT_PRETRAINED, DFINE_INPUT_HW, YoloRecord, build_dfine_model,
        load_yolo_targets, prepare_dfine_image_and_targets, read_yolo_split,
        save_dfine_checkpoint,
    )
except ImportError:  # Direct execution with scripts/ as sys.path[0].
    from dfine_utils import (
        DEFAULT_PRETRAINED, DFINE_INPUT_HW, YoloRecord, build_dfine_model,
        load_yolo_targets, prepare_dfine_image_and_targets, read_yolo_split,
        save_dfine_checkpoint,
    )

from edge_alpr.types import VEHICLE_CLASSES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="data.yaml của split YOLO M1 dùng chung")
    parser.add_argument("--pretrained", default=DEFAULT_PRETRAINED, help="HF model ID hoặc thư mục pretrained D-FINE")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=3)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/train/m1_vehicle_dfine_n"))
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Đường dẫn tới last_checkpoint.pt hoặc thư mục run cũ (ví dụ: runs/train/m1_vehicle_dfine_n) để chạy tiếp",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", "--num-workers", dest="workers", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Kiểm tra dữ liệu và chạy một forward/loss/backward")
    return parser


def _torch_device(value: str):
    import torch

    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda được chọn nhưng CUDA không khả dụng")
    return torch.device(value)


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


def _average_precision(scores: list[float], matches: list[bool], positives: int) -> float:
    if positives <= 0:
        return float("nan")
    if not scores:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="stable")
    true_positive = np.cumsum(np.asarray(matches, dtype=np.float64)[order])
    false_positive = np.cumsum(1.0 - np.asarray(matches, dtype=np.float64)[order])
    recall = true_positive / positives
    precision = true_positive / np.maximum(true_positive + false_positive, 1e-12)
    return float(np.mean([np.max(precision[recall >= threshold], initial=0.0) for threshold in np.linspace(0.0, 1.0, 101)]))


def evaluate(model: Any, loader: Any, device: Any) -> dict[str, float]:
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
                    predictions.append((cls_id, float(logits[batch_index, query, cls_id]), pred_boxes[batch_index, query], image_offset + batch_index))
            image_offset += batch

    class_aps: list[float] = []
    for class_id in range(num_classes):
        class_predictions = sorted((item for item in predictions if item[0] == class_id), key=lambda item: -item[1])
        matched: dict[int, set[int]] = {}
        scores: list[float] = []
        correct: list[bool] = []
        for cls, score, box, image_idx in class_predictions:
            scores.append(score)
            candidates = target_sets[image_idx] if image_idx < len(target_sets) else (np.empty((0,), dtype=np.int64), np.empty((0, 4), dtype=np.float32))
            target_classes, target_boxes = candidates
            select = np.flatnonzero(target_classes == class_id)
            ious = _box_iou(box, target_boxes[select])
            best_pos = int(np.argmax(ious)) if ious.size else -1
            is_match = bool(ious.size and ious[best_pos] >= 0.5 and best_pos not in matched.setdefault(image_idx, set()))
            if is_match:
                matched[image_idx].add(best_pos)
            correct.append(is_match)
        class_aps.append(_average_precision(scores, correct, int(positives[class_id])))
    valid_aps = [value for value in class_aps if math.isfinite(value)]
    return {"val_loss": total_loss / max(1, count), "map50": float(np.mean(valid_aps)) if valid_aps else 0.0}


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
    # Prefer the normalized layout, but continue to accept runs produced by
    # older versions of this script.
    for ckpt_candidate in (target / "weights" / "last_checkpoint.pt", target / "last_checkpoint.pt"):
        if ckpt_candidate.is_file():
            return ckpt_candidate, None
    if (target / "weights" / "best").is_dir() or (target / "best").is_dir():
        return None, target
    raise FileNotFoundError(f"Thư mục {target} không chứa weights/last_checkpoint.pt hoặc weights/best/")


def _run_config(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in vars(args).items():
        payload[key] = str(resolve_output_dir(value)) if isinstance(value, Path) else value
    payload["output_dir"] = str(output_dir)
    payload["checkpoint_dir"] = str(output_dir / "weights")
    payload["input_hw"] = list(DFINE_INPUT_HW)
    payload["class_names"] = list(VEHICLE_CLASSES)
    return payload


def run_training(args: argparse.Namespace) -> int:
    import torch
    from torch.utils.data import DataLoader

    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1 or args.workers < 0:
        raise ValueError("epochs, batch-size, grad-accum phải dương và num-workers không âm")
    if args.lr <= 0 or args.backbone_lr_mult <= 0 or args.weight_decay < 0:
        raise ValueError("lr và backbone-lr-mult phải dương; weight-decay không âm")
    if args.freeze_backbone_epochs < 0:
        raise ValueError("freeze-backbone-epochs không được âm")

    ckpt_file, legacy_resume_dir = _resolve_resume_target(args.resume)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = _torch_device(args.device)
    args.data = resolve_output_dir(args.data)
    train_records = read_yolo_split(args.data, "train")
    val_records = read_yolo_split(args.data, "val")

    if legacy_resume_dir is not None:
        best_dir = legacy_resume_dir / "weights" / "best"
        if not best_dir.is_dir():
            best_dir = legacy_resume_dir / "best"
        model_source = str(best_dir)
        local_only = True
    else:
        model_source = str(resolve_output_dir(args.pretrained)) if Path(args.pretrained).suffix and resolve_output_dir(args.pretrained).exists() else args.pretrained
        local_only = Path(model_source).exists()

    model = build_dfine_model(model_source, local_files_only=local_only).to(device)
    train_dataset_type = _dataset_type()
    train_loader = DataLoader(
        train_dataset_type(train_records, augment=True), batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, collate_fn=_collate,
    )
    val_loader = DataLoader(
        train_dataset_type(val_records, augment=False), batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, collate_fn=_collate,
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
    except (AttributeError, TypeError):  # PyTorch before torch.amp.GradScaler.
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    if args.dry_run:
        _train_one_epoch(model, [next(iter(train_loader))], optimizer, scaler, device,
                         grad_accum=1, amp=False, freeze_backbone=False)
        return 0

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    output_dir = resolve_output_dir(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = output_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(_run_config(args, output_dir), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    metrics: dict[str, Any] = {
        "arch": "dfine", "class_names": list(VEHICLE_CLASSES),
        "input_hw": list(DFINE_INPUT_HW), "pretrained": str(args.pretrained), "seed": args.seed,
        "history": [], "best_epoch": None,
    }
    start_epoch = 0
    best_map, best_loss = -1.0, float("inf")

    if ckpt_file is not None:
        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"])
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"])
        if "numpy_rng_state" in ckpt:
            np.random.set_state(ckpt["numpy_rng_state"])
        if "python_rng_state" in ckpt:
            random.setstate(ckpt["python_rng_state"])
        best_map = float(ckpt.get("best_map", -1.0))
        best_loss = float(ckpt.get("best_loss", float("inf")))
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
                        vloss = float(val_info.get("val_loss", float("inf")))
                        if map50 > best_map or (math.isclose(map50, best_map) and vloss < best_loss):
                            best_map, best_loss = map50, vloss
                            metrics["best_epoch"] = int(row.get("epoch", 0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for _ in range(start_epoch):
                scheduler.step()
        print(
            f"Resumed weights & metrics from {legacy_resume_dir} at epoch {start_epoch}/{args.epochs} (best_map50={best_map:.4f})",
            flush=True,
        )

    if start_epoch >= args.epochs:
        print(f"Training already completed ({start_epoch}/{args.epochs} epochs).", flush=True)
        return 0

    progress = EpochProgress(args.epochs, "D-FINE")
    try:
        for epoch in range(start_epoch, args.epochs):
            frozen = epoch < args.freeze_backbone_epochs
            train_loss = _train_one_epoch(
                model, train_loader, optimizer, scaler, device,
                grad_accum=args.grad_accum, amp=args.amp, freeze_backbone=frozen,
            )
            val = evaluate(model, val_loader, device)
            scheduler.step()
            row = {
                "epoch": epoch + 1, "train_loss": train_loss, "validation": val,
                "backbone_frozen": frozen,
                "lr": [float(group["lr"]) for group in optimizer.param_groups],
            }
            metrics["history"].append(row)
            current_map, current_loss = val["map50"], val["val_loss"]
            progress.update(
                epoch + 1, loss=train_loss,
                metrics={"val_loss": current_loss, "mAP50": current_map},
                lr=float(optimizer.param_groups[-1]["lr"]),
            )
            if current_map > best_map or (math.isclose(current_map, best_map) and current_loss < best_loss):
                best_map, best_loss = current_map, current_loss
                metrics["best_epoch"] = epoch + 1
                save_dfine_checkpoint(model, weights_dir / "best", metadata={"epoch": epoch + 1, "map50": best_map})
            (output_dir / "train_metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            _save_last_checkpoint(
                weights_dir / "last_checkpoint.pt",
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
                    "best_loss": best_loss,
                    "metrics": metrics,
                },
            )
    finally:
        progress.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not args.dry_run:
            output_dir = resolve_output_dir(args.output_dir)
            with tee_to_log(output_dir / "train.log", append=bool(args.resume)):
                return run_training(args)
        return run_training(args)
    except (OSError, RuntimeError, ValueError, yaml.YAMLError) as exc:
        print(f"train_dfine: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
