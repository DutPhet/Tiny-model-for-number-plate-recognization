"""Fine-tune LPRNet for Vietnamese plates using the shared M3 image pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import sys
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from scripts.train.train_utils import EpochProgress, resolve_output_dir, tee_to_log
except ImportError:
    from train_utils import EpochProgress, resolve_output_dir, tee_to_log

from edge_alpr.plate.ocr import ctc_greedy_decode
from edge_alpr.plate.rules import normalize_plate_text
from edge_alpr.plate.unwrap import prepare_ocr_image
from edge_alpr.types import PLATE_CHARSET

try:
    from scripts.train.lprnet_arch import LPRNet, load_pretrained_lprnet
except ImportError:  # Direct execution with scripts/ as sys.path[0].
    from lprnet_arch import LPRNet, load_pretrained_lprnet


BLANK_IDX = 0
INPUT_HW = (24, 94)
VN_PLATE_CHARSET = "0123456789ABCDEFGHKLMNPRSTUVXYZ"
TOKEN_TO_ID = {character: index + 1 for index, character in enumerate(PLATE_CHARSET)}
DEFAULT_PRETRAINED_URL = (
    "https://raw.githubusercontent.com/sirius-ai/LPRNet_Pytorch/master/weights/Final_LPRNet_model.pth"
)
DEFAULT_PRETRAINED_CACHE = ROOT / "tmp" / "weights" / "pretrained" / "Final_LPRNet_model.pth"
DEFAULT_OUTPUT_DIR = Path("runs/train/m3_plate_lprnet")
DEFAULT_ONNX_OUTPUT = Path("weights/plate_rec_lprnet.onnx")
_AUTO_EXPORT_ONNX = Path("__auto_weights__")


def _configure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


@dataclass(frozen=True)
class PlateSample:
    image_path: Path
    text: str
    token_ids: tuple[int, ...]
    layout: str


def _resolve_pretrained_checkpoint(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw or raw.lower() == "none":
        return None

    if raw.lower() == "auto":
        url = DEFAULT_PRETRAINED_URL
        dest = DEFAULT_PRETRAINED_CACHE
    elif raw.startswith(("http://", "https://")):
        url = raw
        filename = Path(urllib.parse.urlparse(url).path).name or "lprnet_pretrained.pth"
        dest = ROOT / "tmp" / "weights" / "pretrained" / filename
    else:
        local_path = _resolve_path(raw)
        if not local_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint pretrained: {local_path}")
        return local_path

    if dest.is_file() and dest.stat().st_size > 10_000:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    print(f"Đang tải pretrained LPRNet từ {url} -> {dest} ...", flush=True)
    try:
        torch.hub.download_url_to_file(url, str(tmp_path), progress=True)
        if not tmp_path.is_file() or tmp_path.stat().st_size <= 10_000:
            raise RuntimeError("Tệp tải về không hợp lệ hoặc quá nhỏ")
        tmp_path.replace(dest)
        return dest
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Không tải được pretrained LPRNet từ {url}: {exc}. "
            f"Kiểm tra mạng, truyền URL/đường dẫn khác qua --pretrained, hoặc dùng --pretrained none để train từ đầu."
        ) from exc


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _guard_output_dir(output_dir: Path, *, resume: bool, exist_ok: bool) -> None:
    if resume or exist_ok or not output_dir.exists():
        return
    artifacts = (
        output_dir / "weights" / "best.pt",
        output_dir / "weights" / "last.pt",
        output_dir / "train_metrics.json",
    )
    if any(path.is_file() for path in artifacts):
        raise FileExistsError(
            f"Thư mục đầu ra đã chứa kết quả train cũ: {output_dir}. "
            "Truyền --resume để tiếp tục, --exist-ok để ghi đè, hoặc chọn --output-dir khác."
        )


def load_list(list_path: str | Path, images_dir: str | Path | None = None) -> list[PlateSample]:
    """Read the OCR image/label list with optional layout and video_id metadata."""
    list_path = _resolve_path(list_path)
    if not list_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file danh sách: {list_path}")
    image_root = _resolve_path(images_dir) if images_dir is not None else list_path.parent
    samples: list[PlateSample] = []
    errors: list[str] = []
    for line_no, line in enumerate(list_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) not in (2, 3, 4):
            errors.append(f"dòng {line_no}: cần image_path<TAB>label[<TAB>layout[<TAB>video_id]]")
            continue
        image_ref, raw_label = fields[0].strip(), fields[1].strip()
        raw_layout = fields[2].strip() if len(fields) >= 3 else ""
        layout = raw_layout or "plate_1line"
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
        if not image_path.is_absolute():
            local = (image_root / image_path).resolve()
            image_path = (ROOT / image_path).resolve() if images_dir is None and not local.is_file() else local
        else:
            image_path = image_path.resolve()
        if not image_path.is_file():
            errors.append(f"dòng {line_no}: không tìm thấy ảnh {image_path}")
            continue
        samples.append(PlateSample(image_path, text, target_ids, layout))
    if errors:
        preview = "\n".join(errors[:20])
        suffix = f"\n... còn {len(errors) - 20} lỗi" if len(errors) > 20 else ""
        raise ValueError(f"Danh sách {list_path} không hợp lệ:\n{preview}{suffix}")
    if not samples:
        raise ValueError(f"Danh sách không có mẫu: {list_path}")
    return samples


load_manifest = load_list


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
        self._worker_rng: np.random.Generator | None = None
        self._worker_rng_id: int | None = None

    def _get_rng(self) -> np.random.Generator:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else -1
        if self._worker_rng is None or self._worker_rng_id != worker_id:
            if worker_info is not None:
                worker_seed = (int(worker_info.seed) ^ ((worker_id + 1) * 0x9E3779B9)) & 0xFFFFFFFF
            else:
                worker_seed = self.seed & 0xFFFFFFFF
            self._worker_rng = np.random.default_rng(worker_seed)
            self._worker_rng_id = worker_id
        return self._worker_rng

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, tuple[int, ...], str, str]:
        sample = self.samples[index]
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"OpenCV không đọc được ảnh: {sample.image_path}")
        if self.augment:
            image = augment_plate_bgr(image, self._get_rng())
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


def _collate_batch(
    batch: Sequence[tuple[Tensor, tuple[int, ...], str, str]],
) -> tuple[Tensor, Tensor, Tensor, list[str], list[str]]:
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
    # Keep CTC log-softmax and loss strictly in FP32 to avoid Half precision errors/NaNs under AMP.
    with torch.autocast(device_type=device.type, enabled=False):
        log_probs = F.log_softmax(logits.float(), dim=1).permute(2, 0, 1).contiguous()
        input_lengths = torch.full((images.shape[0],), logits.shape[2], dtype=torch.long, device=device)
        return criterion(log_probs, targets, input_lengths, target_lengths)


def _set_backbone_frozen(model: LPRNet, frozen: bool) -> None:
    limit = min(18, len(model.backbone))
    for index in range(limit):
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


def evaluate(
    model: LPRNet,
    loader: DataLoader[Any],
    samples: Sequence[PlateSample],
    device: torch.device,
    criterion: nn.CTCLoss | None = None,
) -> dict[str, Any]:
    model.eval()
    predictions: list[str] = []
    total_loss = 0.0
    seen = 0
    with torch.no_grad():
        for images, targets, target_lengths, _texts, _layouts in loader:
            gpu_images = images.to(device, non_blocking=True)
            logits = model(gpu_images)
            if criterion is not None:
                log_probs = F.log_softmax(logits.float(), dim=1).permute(2, 0, 1).contiguous()
                input_lengths = torch.full((gpu_images.shape[0],), logits.shape[2], dtype=torch.long, device=device)
                batch_loss = criterion(
                    log_probs,
                    targets.to(device, non_blocking=True),
                    input_lengths,
                    target_lengths.to(device, non_blocking=True),
                )
                if torch.isfinite(batch_loss):
                    count = int(gpu_images.shape[0])
                    total_loss += float(batch_loss.detach().item()) * count
                    seen += count
            decoded = ctc_greedy_decode(logits.detach().cpu().numpy(), charset=PLATE_CHARSET, blank_idx=BLANK_IDX)
            predictions.extend(item.clean_text for item in decoded)
    texts = [sample.text for sample in samples]
    layouts = [sample.layout for sample in samples]
    metrics: dict[str, Any] = {"overall": _metric_group(texts, predictions)}
    if criterion is not None and seen > 0:
        metrics["val_loss"] = total_loss / seen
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
    *,
    scaler: torch.amp.GradScaler,
    grad_accum: int,
    amp: bool,
) -> float:
    model.train()
    _set_backbone_frozen(model, freeze_backbone)
    total_loss = 0.0
    seen = 0
    optimizer.zero_grad(set_to_none=True)
    batches = len(loader)
    use_amp = bool(amp and device.type == "cuda")
    for batch_index, (images, targets, target_lengths, _texts, _layouts) in enumerate(loader):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = _ctc_loss(model, images, targets, target_lengths, criterion, device)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"CTC loss không hữu hạn: {loss.detach().item()}")
        scaler.scale(loss / grad_accum).backward()
        count = int(images.shape[0])
        total_loss += float(loss.detach().item()) * count
        seen += count
        step_now = (batch_index + 1) % grad_accum == 0 or batch_index + 1 == batches
        if step_now:
            remainder = (batch_index + 1) % grad_accum
            if remainder:
                correction = grad_accum / remainder
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(correction)
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
    return total_loss / max(1, seen)


def _save_checkpoint(
    path: Path,
    model: LPRNet,
    *,
    epoch: int,
    metrics: dict[str, Any],
    args: argparse.Namespace,
    extra_state: dict[str, Any] | None = None,
) -> None:
    payload = {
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
            "grad_accum": int(args.grad_accum),
            "backbone_lr_mult": float(args.backbone_lr_mult),
            "patience": int(args.patience),
            "amp": bool(args.amp),
        },
    }
    if extra_state:
        payload.update(extra_state)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _run_config(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in vars(args).items():
        payload[key] = str(_resolve_path(value)) if isinstance(value, Path) else value
    payload.update({
        "output_dir": str(output_dir),
        "checkpoint_dir": str(output_dir / "weights"),
        "input_hw": list(INPUT_HW),
        "charset": PLATE_CHARSET,
    })
    return payload


def _resume_checkpoint(path: Path) -> Path:
    source = _resolve_path(path)
    if source.is_dir():
        candidates = (
            source / "weights" / "last.pt",
            source / "weights" / "last_checkpoint.pt",
            source / "last_checkpoint.pt",
        )
        source = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
    return source


def _resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return resolve_output_dir(args.output_dir)
    if args.resume is not None:
        resume_ckpt = _resume_checkpoint(args.resume)
        return resume_ckpt.parent.parent if resume_ckpt.parent.name == "weights" else resume_ckpt.parent
    return resolve_output_dir(DEFAULT_OUTPUT_DIR)


def _resolve_onnx_output(export_arg: Path) -> Path:
    if export_arg == _AUTO_EXPORT_ONNX:
        return resolve_output_dir(DEFAULT_ONNX_OUTPUT)
    resolved = resolve_output_dir(export_arg)
    if resolved.suffix.lower() != ".onnx":
        return resolved / DEFAULT_ONNX_OUTPUT.name
    return resolved


def _export_best(
    best_checkpoint: Path,
    export_arg: Path,
    *,
    val_list: Path | None = None,
    images_dir: Path | None = None,
) -> Path:
    if not best_checkpoint.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint best.pt để export ONNX: {best_checkpoint}")
    output_path = _resolve_onnx_output(export_arg)
    command = [
        sys.executable,
        str(ROOT / "scripts" / "export" / "export_lprnet_onnx.py"),
        "--weights",
        str(best_checkpoint),
        "--output",
        str(output_path),
    ]
    if val_list is not None:
        command.extend(["--val-list", str(_resolve_path(val_list))])
    if images_dir is not None:
        command.extend(["--images-dir", str(_resolve_path(images_dir))])
    print(f"Đang export LPRNet ONNX -> {output_path} ...", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    return output_path


def _write_results_csv(output_dir: Path, history: Sequence[dict[str, Any]]) -> None:
    fields = [
        "epoch",
        "train_loss",
        "val_loss",
        "exact_match",
        "cer",
        "plate_1line_exact_match",
        "plate_1line_cer",
        "plate_2line_exact_match",
        "plate_2line_cer",
        "learning_rate",
        "backbone_lr",
        "backbone_frozen",
    ]
    with (output_dir / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in history:
            val = row.get("validation", {})
            overall = val.get("overall", {})
            line1 = val.get("plate_1line", {})
            line2 = val.get("plate_2line", {})
            writer.writerow({
                "epoch": row.get("epoch"),
                "train_loss": row.get("train_loss"),
                "val_loss": val.get("val_loss"),
                "exact_match": overall.get("exact_match"),
                "cer": overall.get("cer"),
                "plate_1line_exact_match": line1.get("exact_match"),
                "plate_1line_cer": line1.get("cer"),
                "plate_2line_exact_match": line2.get("exact_match"),
                "plate_2line_cer": line2.get("cer"),
                "learning_rate": row.get("learning_rate"),
                "backbone_lr": row.get("backbone_lr"),
                "backbone_frozen": row.get("backbone_frozen"),
            })


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-list", "--train-manifest", dest="train_list", type=Path, required=True)
    parser.add_argument("--val-list", "--val-manifest", dest="val_list", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, help="Gốc chung cho image_path tương đối trong TSV")
    parser.add_argument(
        "--pretrained",
        default="auto",
        help='Đường dẫn file .pth, URL trực tiếp, "auto" để tự tải Final_LPRNet_model.pth, hoặc "none" để train từ đầu',
    )
    parser.add_argument("--freeze-backbone-epochs", type=int, default=3)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.2)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15, help="Dừng sớm sau N epoch sau khi mở khóa backbone không cải thiện (0 để tắt)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Thư mục đầu ra (mặc định runs/train/m3_plate_lprnet, hoặc tự theo thư mục --resume)",
    )
    parser.add_argument("--exist-ok", action="store_true", help="Cho phép ghi đè nếu output-dir đã có kết quả cũ")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--export-onnx",
        nargs="?",
        const=_AUTO_EXPORT_ONNX,
        default=None,
        type=Path,
        help="Xuất weights/best.pt tới ONNX sau khi train (mặc định weights/plate_rec_lprnet.onnx)",
    )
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
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.grad_accum < 1:
        raise ValueError("epochs, batch-size và grad-accum phải dương; workers không âm")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.backbone_lr_mult) or args.backbone_lr_mult <= 0:
        raise ValueError("lr và backbone-lr-mult phải hữu hạn và dương")
    if args.freeze_backbone_epochs < 0 or args.patience < 0:
        raise ValueError("freeze-backbone-epochs và patience không được âm")

    _seed_everything(int(args.seed))
    device = _choose_device(str(args.device))
    train_samples = load_list(args.train_list, args.images_dir)
    val_samples = load_list(args.val_list, args.images_dir)
    train_data = PlateDataset(train_samples, augment=True, seed=args.seed)
    val_data = PlateDataset(val_samples, augment=False, seed=args.seed)

    train_workers = 0 if args.dry_run else int(args.workers)
    val_workers = 0 if args.dry_run else min(2, int(args.workers))
    pin_memory = device.type == "cuda"
    loader_generator = torch.Generator().manual_seed(int(args.seed))

    train_loader = DataLoader(
        train_data,
        batch_size=int(args.batch_size),
        shuffle=not args.dry_run,
        num_workers=train_workers,
        pin_memory=pin_memory,
        persistent_workers=train_workers > 0,
        generator=loader_generator,
        collate_fn=_collate_batch,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=val_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
        collate_fn=_collate_batch,
    )

    model = LPRNet(num_classes=len(PLATE_CHARSET) + 1).to(device)
    resume_path = _resume_checkpoint(args.resume) if args.resume else None
    if resume_path is not None and not resume_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint resume: {resume_path}")
    pretrained_path = None if resume_path else _resolve_pretrained_checkpoint(args.pretrained)
    loaded_keys: list[str] = []
    skipped_keys: list[str] = []
    if pretrained_path is not None:
        loaded_keys, skipped_keys = load_pretrained_lprnet(model, pretrained_path)
    criterion = nn.CTCLoss(blank=BLANK_IDX, reduction="mean", zero_infinity=True)

    if args.dry_run:
        model.train()
        batch = next(iter(train_loader))
        use_amp = bool(args.amp and device.type == "cuda")
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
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

    output_dir = _resolve_run_dir(args)
    _guard_output_dir(output_dir, resume=bool(resume_path), exist_ok=bool(args.exist_ok))
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = output_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(_run_config(args, output_dir), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    model._edge_backbone_parameters = {id(parameter) for parameter in model.backbone.parameters()}
    backbone_parameters = [parameter for parameter in model.parameters() if id(parameter) in model._edge_backbone_parameters]
    head_parameters = [parameter for parameter in model.parameters() if id(parameter) not in model._edge_backbone_parameters]
    backbone_lr = float(args.lr) * float(args.backbone_lr_mult)
    head_lr = float(args.lr)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": backbone_lr},
            {"params": head_parameters, "lr": head_lr},
        ],
        weight_decay=1e-4,
    )
    eta_min = min(backbone_lr, head_lr) * 0.01
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(args.epochs)), eta_min=eta_min,
    )
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda" if device.type == "cuda" else "cpu", enabled=use_amp)

    best_exact, best_cer = -1.0, float("inf")
    no_improve_epochs = 0
    history: list[dict[str, Any]] = []
    start_epoch = 0
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        start_epoch = int(checkpoint.get("epoch", 0))
        best = checkpoint.get("best_validation", {})
        best_exact = float(best.get("exact_match", -1.0))
        best_cer = float(best.get("cer", float("inf")))
        no_improve_epochs = int(checkpoint.get("no_improve_epochs", 0))
        history = list(checkpoint.get("history", []))
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
            if "torch_rng_state" in checkpoint:
                torch.set_rng_state(checkpoint["torch_rng_state"])
                if torch.cuda.is_available() and checkpoint.get("cuda_rng_state"):
                    torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
            if "numpy_rng_state" in checkpoint:
                np.random.set_state(checkpoint["numpy_rng_state"])
            if "python_rng_state" in checkpoint:
                random.setstate(checkpoint["python_rng_state"])
        print(f"Resumed LPRNet at epoch {start_epoch}/{args.epochs}", flush=True)

    _write_results_csv(output_dir, history)
    progress = EpochProgress(args.epochs, "LPRNet")
    stopped_early = False
    try:
        for epoch in range(start_epoch, int(args.epochs)):
            frozen = epoch < int(args.freeze_backbone_epochs)
            train_loss = _train_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
                frozen,
                scaler=scaler,
                grad_accum=int(args.grad_accum),
                amp=bool(args.amp),
            )
            val_metrics = evaluate(model, val_loader, val_samples, device, criterion=criterion)
            overall = val_metrics["overall"]
            exact, cer = float(overall["exact_match"]), float(overall["cer"])
            current_backbone_lr = float(optimizer.param_groups[0]["lr"])
            current_head_lr = float(optimizer.param_groups[-1]["lr"])
            row = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "learning_rate": current_head_lr,
                "backbone_lr": current_backbone_lr,
                "backbone_frozen": frozen,
                "validation": val_metrics,
            }
            history.append(row)
            _write_results_csv(output_dir, history)

            improved = exact > best_exact or (math.isclose(exact, best_exact) and cer < best_cer)
            if improved:
                best_exact, best_cer = exact, cer
                no_improve_epochs = 0
                _save_checkpoint(
                    weights_dir / "best.pt",
                    model,
                    epoch=epoch + 1,
                    metrics=val_metrics,
                    args=args,
                )
            elif not frozen:
                no_improve_epochs += 1

            scheduler.step()
            metrics_payload = {
                "arch": "lprnet",
                "charset": PLATE_CHARSET,
                "blank_idx": BLANK_IDX,
                "input_hw": list(INPUT_HW),
                "pretrained": str(pretrained_path) if pretrained_path else None,
                "pretrained_loaded_keys": loaded_keys,
                "pretrained_skipped_keys": skipped_keys,
                "best_validation": {"exact_match": best_exact, "cer": best_cer},
                "history": history,
            }
            (output_dir / "train_metrics.json").write_text(
                json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _save_checkpoint(
                weights_dir / "last.pt",
                model,
                epoch=epoch + 1,
                metrics=metrics_payload["best_validation"],
                args=args,
                extra_state={
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "history": history,
                    "best_validation": metrics_payload["best_validation"],
                    "no_improve_epochs": no_improve_epochs,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "numpy_rng_state": np.random.get_state(),
                    "python_rng_state": random.getstate(),
                },
            )
            progress.update(
                epoch + 1,
                loss=train_loss,
                metrics={"exact_match": exact, "CER": cer},
                lr=current_head_lr,
            )
            if int(args.patience) > 0 and not frozen and no_improve_epochs >= int(args.patience):
                stopped_early = True
                print(
                    f"Early stopping tại epoch {epoch + 1}: không cải thiện sau {no_improve_epochs} epoch liên tiếp.",
                    flush=True,
                )
                break
    finally:
        progress.close()
    exported_onnx: Path | None = None
    if args.export_onnx is not None:
        exported_onnx = _export_best(
            weights_dir / "best.pt",
            args.export_onnx,
            val_list=args.val_list,
            images_dir=args.images_dir,
        )
    report: dict[str, Any] = {
        "output_dir": str(output_dir),
        "best_checkpoint": str(weights_dir / "best.pt"),
        "best_exact_match": best_exact,
        "best_cer": best_cer,
        "epochs": len(history),
        "stopped_early": stopped_early,
        "device": str(device),
        "last_checkpoint": str(weights_dir / "last.pt"),
    }
    if exported_onnx is not None:
        report["exported_onnx"] = str(exported_onnx)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8_console()
    args = build_parser().parse_args(argv)
    try:
        if not args.dry_run:
            output_dir = _resolve_run_dir(args)
            _guard_output_dir(output_dir, resume=bool(args.resume), exist_ok=bool(args.exist_ok))
            with tee_to_log(output_dir / "train.log", append=bool(args.resume)):
                report = run_training(args)
        else:
            report = run_training(args)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
        print(f"train_lprnet: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
