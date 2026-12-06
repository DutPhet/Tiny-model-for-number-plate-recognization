"""Fine-tune LPRNet for Vietnamese plates using the shared M3 image pipeline."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edge_alpr.plate.ocr import ctc_greedy_decode
from edge_alpr.plate.rules import normalize_plate_text
from edge_alpr.plate.unwrap import prepare_ocr_image
from edge_alpr.types import PLATE_CHARSET

try:
    from scripts.lprnet_arch import LPRNet, load_pretrained_lprnet
except ImportError:  # Direct execution with scripts/ as sys.path[0].
    from lprnet_arch import LPRNet, load_pretrained_lprnet


BLANK_IDX = 0
INPUT_HW = (24, 94)
VN_PLATE_CHARSET = "0123456789ABCDEFGHKLMNPRSTUVXYZ"
TOKEN_TO_ID = {character: index + 1 for index, character in enumerate(PLATE_CHARSET)}


@dataclass(frozen=True)
class PlateSample:
    image_path: Path
    text: str
    token_ids: tuple[int, ...]
    layout: str


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_manifest(manifest_path: str | Path, images_dir: str | Path | None = None) -> list[PlateSample]:
    """Read the existing 2-column OCR TSV or the 3-column layout extension."""
    manifest = _resolve_path(manifest_path)
    if not manifest.is_file():
        raise FileNotFoundError(f"Không tìm thấy manifest: {manifest}")
    image_root = _resolve_path(images_dir) if images_dir is not None else manifest.parent
    samples: list[PlateSample] = []
    errors: list[str] = []
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) not in (2, 3):
            errors.append(f"dòng {line_no}: cần image_path<TAB>label[<TAB>layout]")
            continue
        image_ref, raw_label = fields[0].strip(), fields[1].strip()
        layout = fields[2].strip() if len(fields) == 3 else "plate_1line"
        if not image_ref or not raw_label:
            errors.append(f"dòng {line_no}: image_path và label không được rỗng")
            continue
        if layout not in {"plate_1line", "plate_2line"}:
            errors.append(f"dòng {line_no}: layout không hợp lệ {layout!r}")
            continue
        text = normalize_plate_text(raw_label)
        unsupported = sorted(set(text) - set(PLATE_CHARSET))
        if not text:
            errors.append(f"dòng {line_no}: label rỗng sau normalize_plate_text")
            continue
        if unsupported:
            errors.append(f"dòng {line_no}: ký tự ngoài PLATE_CHARSET: {''.join(unsupported)}")
            continue
        target_ids = tuple(TOKEN_TO_ID[character] for character in text)
        required_steps = len(target_ids) + sum(a == b for a, b in zip(target_ids, target_ids[1:]))
        if required_steps > 18:
            errors.append(f"dòng {line_no}: nhãn cần {required_steps} timestep CTC, tối đa là 18")
            continue
        image_path = Path(image_ref).expanduser()
        image_path = image_path.resolve() if image_path.is_absolute() else (image_root / image_path).resolve()
        if not image_path.is_file():
            errors.append(f"dòng {line_no}: không tìm thấy ảnh {image_path}")
            continue
        samples.append(PlateSample(image_path, text, target_ids, layout))
    if errors:
        preview = "\n".join(errors[:20])
        suffix = f"\n... còn {len(errors) - 20} lỗi" if len(errors) > 20 else ""
        raise ValueError(f"Manifest {manifest} không hợp lệ:\n{preview}{suffix}")
    if not samples:
        raise ValueError(f"Manifest không có mẫu: {manifest}")
    return samples


def augment_plate_bgr(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply mild photometric and affine augmentation without horizontal flips."""
    value = np.asarray(image, dtype=np.uint8)
    alpha = float(rng.uniform(0.92, 1.08))
    beta = float(rng.uniform(-8.0, 8.0))
    work = np.clip(value.astype(np.float32) * alpha + beta, 0, 255)
    if rng.random() < 0.50:
        noise = rng.normal(0.0, float(rng.uniform(1.0, 3.0)), work.shape).astype(np.float32)
        work = np.clip(work + noise, 0, 255)
    result = work.astype(np.uint8)
    if rng.random() < 0.15:
        result = cv2.GaussianBlur(result, (3, 3), sigmaX=0.0)
    height, width = result.shape[:2]
    angle = float(rng.uniform(-4.0, 4.0))
    shear = float(rng.uniform(-0.025, 0.025))
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    matrix[0, 1] += shear
    return cv2.warpAffine(
        result,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


class PlateDataset(Dataset[tuple[Tensor, tuple[int, ...], str, str]]):
    def __init__(self, samples: Sequence[PlateSample], *, augment: bool = False, seed: int = 42) -> None:
        self.samples = list(samples)
        self.augment = bool(augment)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, tuple[int, ...], str, str]:
        sample = self.samples[index]
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"OpenCV không đọc được ảnh: {sample.image_path}")
        if self.augment:
            image = augment_plate_bgr(image, self._rng)
        tensor = prepare_ocr_image(
            image,
            sample.layout,
            target_hw=INPUT_HW,
            resize_mode="stretch",
            color_order="BGR",
            mean=0.5,
            std=0.5,
            scale=1.0 / 255.0,
        )
        return torch.from_numpy(tensor), sample.token_ids, sample.text, sample.layout


def _collate_batch(batch: Sequence[tuple[Tensor, tuple[int, ...], str, str]]) -> tuple[Tensor, Tensor, Tensor, list[str], list[str]]:
    images, labels, texts, layouts = zip(*batch)
    targets = [token for label in labels for token in label]
    return (
        torch.stack(images, dim=0),
        torch.tensor(targets, dtype=torch.long),
        torch.tensor([len(label) for label in labels], dtype=torch.long),
        list(texts),
        list(layouts),
    )


def _ctc_loss(
    model: LPRNet,
    images: Tensor,
    targets: Tensor,
    target_lengths: Tensor,
    criterion: nn.CTCLoss,
    device: torch.device,
) -> Tensor:
    images = images.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)
    target_lengths = target_lengths.to(device, non_blocking=True)
    logits = model(images)  # (B, 32, 18)
    log_probs = F.log_softmax(logits, dim=1).permute(2, 0, 1).contiguous()
    input_lengths = torch.full((images.shape[0],), logits.shape[2], dtype=torch.long, device=device)
    return criterion(log_probs, targets, input_lengths, target_lengths)


def _set_backbone_frozen(model: LPRNet, frozen: bool) -> None:
    for index in range(18):
        layer = model.backbone[index]
        for parameter in layer.parameters():
            parameter.requires_grad_(not frozen)
        if frozen:
            layer.eval()


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for row, char_left in enumerate(left, start=1):
        current = [row]
        for column, char_right in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[column] + 1,
                previous[column - 1] + (char_left != char_right),
            ))
        previous = current
    return previous[-1]


def _metric_group(texts: Sequence[str], predictions: Sequence[str]) -> dict[str, float | int]:
    count = len(texts)
    errors = sum(_edit_distance(expected, actual) for expected, actual in zip(texts, predictions))
    characters = sum(len(text) for text in texts)
    exact = sum(expected == actual for expected, actual in zip(texts, predictions))
    return {
        "count": count,
        "exact_match": exact / count if count else 0.0,
        "cer": errors / characters if characters else 0.0,
    }


def evaluate(model: LPRNet, loader: DataLoader[Any], samples: Sequence[PlateSample], device: torch.device) -> dict[str, Any]:
    model.eval()
    predictions: list[str] = []
    with torch.no_grad():
        for images, _targets, _lengths, _texts, _layouts in loader:
            logits = model(images.to(device, non_blocking=True)).detach().cpu().numpy()
            decoded = ctc_greedy_decode(logits, charset=PLATE_CHARSET, blank_idx=BLANK_IDX)
            predictions.extend(item.clean_text for item in decoded)
    texts = [sample.text for sample in samples]
    layouts = [sample.layout for sample in samples]
    metrics: dict[str, Any] = {"overall": _metric_group(texts, predictions)}
    for layout in ("plate_1line", "plate_2line"):
        indices = [index for index, value in enumerate(layouts) if value == layout]
        if indices:
            metrics[layout] = _metric_group(
                [texts[index] for index in indices],
                [predictions[index] for index in indices],
            )
    return metrics


def _train_epoch(
    model: LPRNet,
    loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    criterion: nn.CTCLoss,
    device: torch.device,
    freeze_backbone: bool,
) -> float:
    model.train()
    _set_backbone_frozen(model, freeze_backbone)
    total_loss = 0.0
    seen = 0
    for images, targets, target_lengths, _texts, _layouts in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = _ctc_loss(model, images, targets, target_lengths, criterion, device)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"CTC loss không hữu hạn: {loss.detach().item()}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        count = int(images.shape[0])
        total_loss += float(loss.detach().item()) * count
        seen += count
    return total_loss / max(1, seen)


def _save_checkpoint(
    path: Path,
    model: LPRNet,
    *,
    epoch: int,
    metrics: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    torch.save(
        {
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "epoch": int(epoch),
            "arch": "lprnet",
            "charset": PLATE_CHARSET,
            "blank_idx": BLANK_IDX,
            "input_hw": list(INPUT_HW),
            "validation_metrics": metrics,
            "training_args": {
                "epochs": int(args.epochs),
                "batch_size": int(args.batch_size),
                "lr": float(args.lr),
                "seed": int(args.seed),
                "freeze_backbone_epochs": int(args.freeze_backbone_epochs),
            },
        },
        path,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, help="Gốc chung cho image_path tương đối trong TSV")
    parser.add_argument("--pretrained", type=Path, help="Checkpoint LPRNet pretrained, ví dụ Final_LPRNet_model.pth")
    parser.add_argument("--freeze-backbone-epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/lprnet_vn"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Validate data and run one forward/loss/backward step")
    return parser


def _choose_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda nhưng CUDA không khả dụng")
    return torch.device(value)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    if PLATE_CHARSET != VN_PLATE_CHARSET or len(PLATE_CHARSET) != 31:
        raise ValueError("PLATE_CHARSET runtime lệch bộ 31 ký tự VN yêu cầu")
    if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("epochs, batch-size và lr phải dương")
    if args.freeze_backbone_epochs < 0:
        raise ValueError("freeze-backbone-epochs không được âm")
    _seed_everything(int(args.seed))
    device = _choose_device(str(args.device))
    train_samples = load_manifest(args.train_manifest, args.images_dir)
    val_samples = load_manifest(args.val_manifest, args.images_dir)
    train_data = PlateDataset(train_samples, augment=True, seed=args.seed)
    val_data = PlateDataset(val_samples, augment=False, seed=args.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=int(args.batch_size),
        shuffle=not args.dry_run,
        num_workers=0,
        collate_fn=_collate_batch,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_batch,
    )

    model = LPRNet(num_classes=len(PLATE_CHARSET) + 1).to(device)
    loaded_keys: list[str] = []
    skipped_keys: list[str] = []
    if args.pretrained is not None:
        loaded_keys, skipped_keys = load_pretrained_lprnet(model, _resolve_path(args.pretrained))
    criterion = nn.CTCLoss(blank=BLANK_IDX, reduction="mean", zero_infinity=True)

    if args.dry_run:
        model.train()
        batch = next(iter(train_loader))
        loss = _ctc_loss(model, batch[0], batch[1], batch[2], criterion, device)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Dry-run CTC loss không hữu hạn: {loss.detach().item()}")
        loss.backward()
        return {
            "dry_run": True,
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
            "device": str(device),
            "num_classes": len(PLATE_CHARSET) + 1,
            "blank_idx": BLANK_IDX,
            "loss": float(loss.detach().item()),
            "pretrained_loaded": len(loaded_keys),
            "pretrained_skipped": len(skipped_keys),
        }

    output_dir = _resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(args.epochs))
    best_exact = -1.0
    best_cer = float("inf")
    history: list[dict[str, Any]] = []
    for epoch in range(int(args.epochs)):
        frozen = epoch < int(args.freeze_backbone_epochs)
        train_loss = _train_epoch(
            model, train_loader, optimizer, criterion, device, freeze_backbone=frozen
        )
        val_metrics = evaluate(model, val_loader, val_samples, device)
        overall = val_metrics["overall"]
        exact, cer = float(overall["exact_match"]), float(overall["cer"])
        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "backbone_frozen": frozen,
            "validation": val_metrics,
        }
        history.append(record)
        if exact > best_exact or (math.isclose(exact, best_exact) and cer < best_cer):
            best_exact, best_cer = exact, cer
            _save_checkpoint(output_dir / "best.pt", model, epoch=epoch + 1, metrics=val_metrics, args=args)
        scheduler.step()
        metrics_payload = {
            "arch": "lprnet",
            "charset": PLATE_CHARSET,
            "blank_idx": BLANK_IDX,
            "input_hw": list(INPUT_HW),
            "pretrained": str(_resolve_path(args.pretrained)) if args.pretrained else None,
            "pretrained_loaded_keys": loaded_keys,
            "pretrained_skipped_keys": skipped_keys,
            "best_validation": {"exact_match": best_exact, "cer": best_cer},
            "history": history,
        }
        (output_dir / "train_metrics.json").write_text(
            json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(record, ensure_ascii=False))
    return {
        "output_dir": str(output_dir),
        "best_checkpoint": str(output_dir / "best.pt"),
        "best_exact_match": best_exact,
        "best_cer": best_cer,
        "epochs": len(history),
        "device": str(device),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_training(args)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
        print(f"train_lprnet: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
