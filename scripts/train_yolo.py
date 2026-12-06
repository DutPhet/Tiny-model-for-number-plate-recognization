"""Fine-tune YOLO11n for the M1, M2, and M4 detection contracts."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from edge_alpr.types import PLATE_LAYOUTS, VEHICLE_CLASSES


TASK_CLASSES: dict[str, tuple[str, ...]] = {
    "m1": VEHICLE_CLASSES,
    "m2": PLATE_LAYOUTS,
    "m4": ("face",),
}
DEFAULT_NAMES = {
    "m1": "m1_vehicle_yolo11n",
    "m2": "m2_plate_yolo11n",
    "m4": "m4_face_yolo11n",
}
DEFAULT_IMGSZ = {"m1": 640, "m2": 384, "m4": 640}
RECTANGULAR_TASKS = {"m1", "m4"}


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


def _resolve_data_path(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def validate_dataset(data_yaml: str | Path, task: str) -> dict[str, Any]:
    """Validate the task class contract and the train/val image sources."""
    path = Path(data_yaml).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy data.yaml: {path}")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"data.yaml không hợp lệ: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("data.yaml phải là YAML mapping")

    expected = TASK_CLASSES[task]
    try:
        nc = int(payload["nc"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("data.yaml cần nc khớp với hợp đồng của task") from exc
    names = _class_names(payload.get("names"))
    normalized_names = [name.lower() for name in names] if task == "m4" else names
    if nc != len(expected) or normalized_names != list(expected):
        raise ValueError(
            f"data.yaml lệch hợp đồng {task}: cần nc={len(expected)}, names={list(expected)}; "
            f"nhận nc={nc}, names={names}"
        )

    root_value = payload.get("path", path.parent)
    root = _resolve_data_path(root_value, path.parent)
    resolved_splits: dict[str, list[Path]] = {}
    for split in ("train", "val"):
        if split not in payload:
            raise ValueError(f"data.yaml thiếu đường dẫn {split}")
        raw_sources = payload[split]
        sources = raw_sources if isinstance(raw_sources, list) else [raw_sources]
        if not sources:
            raise ValueError(f"data.yaml {split} không được rỗng")
        resolved: list[Path] = []
        for source_value in sources:
            if not isinstance(source_value, (str, Path)):
                raise ValueError(f"data.yaml {split} phải chứa đường dẫn dạng chuỗi")
            source = _resolve_data_path(source_value, root)
            if not (source.is_dir() or (source.is_file() and source.suffix.lower() == ".txt")):
                raise FileNotFoundError(f"Thiếu thư mục ảnh hoặc danh sách ảnh {split}: {source}")
            resolved.append(source)
        resolved_splits[split] = resolved

    # The repository validator covers label syntax/class IDs for the canonical
    # Ultralytics layout. Other layouts are still accepted after path checks.
    canonical = all(
        (root / "images" / split).is_dir() and (root / "labels" / split).is_dir()
        for split in ("train", "val")
    ) and all(
        any(source == (root / "images" / split).resolve() for source in resolved_splits[split])
        for split in ("train", "val")
    )
    report = None
    if canonical:
        try:
            from scripts.prepare_datasets import check_yolo_dataset
        except ImportError:
            from prepare_datasets import check_yolo_dataset
        report = check_yolo_dataset(root, task)
        if not report["ok"]:
            details = "\n".join(str(item) for item in report["errors"][:20])
            raise ValueError(f"Dataset YOLO không hợp lệ ({task}):\n{details}")

    return {
        "data": str(path),
        "root": str(root),
        "nc": nc,
        "names": names,
        "train": [str(item) for item in resolved_splits["train"]],
        "val": [str(item) for item in resolved_splits["val"]],
        "label_check": report,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("m1", "m2", "m4"), default="m1")
    parser.add_argument("--data", type=Path, required=True, help="Đường dẫn data.yaml")
    parser.add_argument("--pretrained", default="yolo11n.pt", help="Checkpoint khởi tạo YOLO")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", "--batch", dest="batch_size", type=int, default=16)
    parser.add_argument("--imgsz", type=int, help="Ghi đè kích thước ảnh mặc định theo task")
    parser.add_argument("--workers", type=int, default=4, help="Số worker DataLoader (>= 0)")
    parser.add_argument("--device", default="auto", help='"auto", "cpu", "0", "0,1", ...')
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=Path("runs/train"))
    parser.add_argument("--name", help="Tên run (mặc định theo task)")
    parser.add_argument("--resume", type=Path, help="last.pt hoặc thư mục run cần tiếp tục")
    parser.add_argument("--cache", choices=("false", "ram", "disk"), default="false")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true", help="Kiểm tra dữ liệu và load model, không train")
    parser.add_argument("--export-onnx", type=Path, help="Xuất best.pt tới ONNX sau khi train")
    return parser


def _resume_checkpoint(path: Path) -> Path:
    source = path.expanduser().resolve()
    if source.is_dir():
        source = source / "weights" / "last.pt"
    if not source.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint resume: {source}")
    return source


def _resolve_device(device: str) -> str:
    value = device.strip()
    if value.lower() != "auto":
        if value.lower() == "cpu" or value == "" or all(part.isdigit() for part in value.split(",")):
            return value or "cpu"
        raise ValueError('--device nhận "auto", "cpu", "0", "0,1", ...')
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _scalar(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if hasattr(value, "detach"):
            value = value.detach().cpu().item() if getattr(value, "numel", lambda: 0)() == 1 else value.detach().cpu().tolist()
        if isinstance(value, (list, tuple)):
            return None
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, RuntimeError):
        return None


class EpochProgress:
    """Aggregate epoch progress with optional tqdm support."""

    def __init__(self, epochs: int) -> None:
        self.epochs = epochs
        self.started = 0.0
        self.bar: Any = None
        self.tqdm: Any = None

    def on_train_start(self, trainer: Any) -> None:
        self.started = time.perf_counter()
        self.epochs = int(getattr(trainer, "epochs", self.epochs) or self.epochs)
        try:
            from tqdm.auto import tqdm

            self.tqdm = tqdm
            self.bar = tqdm(total=self.epochs, desc="YOLO epochs", unit="epoch", dynamic_ncols=True)
        except ImportError:
            self.bar = None

    def on_fit_epoch_end(self, trainer: Any) -> None:
        completed = min(self.epochs, int(getattr(trainer, "epoch", 0)) + 1)
        elapsed = max(0.0, time.perf_counter() - self.started)
        eta = elapsed / completed * max(0, self.epochs - completed) if completed else 0.0
        metrics = getattr(trainer, "metrics", {}) or {}
        losses = getattr(trainer, "loss_items", None)
        if losses is None:
            losses = getattr(trainer, "tloss", None)
        if hasattr(losses, "detach"):
            try:
                losses = losses.detach().cpu().reshape(-1).tolist()
            except (AttributeError, RuntimeError):
                losses = None
        loss_names = list(getattr(trainer, "loss_names", ()) or ("box_loss", "cls_loss", "dfl_loss"))
        loss_values: dict[str, float] = {}
        if isinstance(losses, (list, tuple)):
            for index, name in enumerate(loss_names[:3]):
                if index < len(losses):
                    value = _scalar(losses[index])
                    if value is not None:
                        loss_values[str(name).replace("_loss", "")] = value

        def metric(*keys: str) -> float | None:
            if not isinstance(metrics, Mapping):
                return None
            for key in keys:
                value = _scalar(metrics.get(key))
                if value is not None:
                    return value
            return None

        values = {
            **loss_values,
            "mAP50": metric("metrics/mAP50(B)", "metrics/mAP50", "mAP50"),
            "mAP50-95": metric("metrics/mAP50-95(B)", "metrics/mAP50-95", "mAP50-95"),
            "ETA_min": eta / 60.0,
        }
        if self.bar is not None:
            self.bar.update(max(0, completed - int(self.bar.n)))
            self.bar.set_postfix({key: f"{value:.4g}" for key, value in values.items() if value is not None})
        else:
            details = " ".join(f"{key}={value:.4g}" for key, value in values.items() if value is not None)
            print(f"Epoch {completed}/{self.epochs} {details}", flush=True)

    def on_train_end(self, _trainer: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.bar is not None:
            self.bar.close()
            self.bar = None


def _cache_value(value: str) -> bool | str:
    return False if value == "false" else value


def _export_best(task: str, best_checkpoint: Path, output: Path) -> None:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "export_onnx.py"),
        "--task", task,
        "--checkpoint", str(best_checkpoint),
        "--output", str(output.expanduser().resolve()),
    ]
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv: Sequence[str] | None = None) -> int:
    _configure_cli_encoding()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.imgsz is not None and args.imgsz < 1:
        parser.error("epochs, batch-size và imgsz phải dương; workers phải >= 0")
    if args.lr0 <= 0 or args.patience < 0:
        parser.error("lr0 phải dương và patience phải >= 0")

    try:
        dataset = validate_dataset(args.data, args.task)
        checkpoint = _resume_checkpoint(args.resume) if args.resume else args.pretrained
        from ultralytics import YOLO

        model = YOLO(str(checkpoint), task="detect")
        resolved_imgsz = args.imgsz or DEFAULT_IMGSZ[args.task]
        rectangular = args.task in RECTANGULAR_TASKS
        run_name = args.name or DEFAULT_NAMES[args.task]
        if args.dry_run:
            print(json.dumps({
                "task": args.task,
                "classes": list(TASK_CLASSES[args.task]),
                "dataset": dataset,
                "pretrained": str(checkpoint),
                "imgsz": resolved_imgsz,
                "rect": rectangular,
                "workers": args.workers,
                "dry_run": True,
            }, ensure_ascii=False, indent=2))
            return 0

        progress = EpochProgress(args.epochs)
        model.add_callback("on_train_start", progress.on_train_start)
        model.add_callback("on_fit_epoch_end", progress.on_fit_epoch_end)
        model.add_callback("on_train_end", progress.on_train_end)
        try:
            model.train(
                data=str(Path(args.data).expanduser().resolve()),
                epochs=args.epochs,
                batch=args.batch_size,
                imgsz=int(resolved_imgsz),
                rect=rectangular,
                workers=args.workers,
                device=_resolve_device(args.device),
                lr0=args.lr0,
                patience=args.patience,
                seed=args.seed,
                project=str(args.project.expanduser()),
                name=run_name,
                cache=_cache_value(args.cache),
                amp=args.amp,
                verbose=True,
                resume=bool(args.resume),
            )
        finally:
            progress.close()

        if args.export_onnx is not None:
            trainer = getattr(model, "trainer", None)
            save_dir = Path(getattr(trainer, "save_dir", args.project / run_name))
            best_checkpoint = save_dir / "weights" / "best.pt"
            if not best_checkpoint.is_file():
                raise FileNotFoundError(f"Không tìm thấy best.pt sau khi train: {best_checkpoint}")
            _export_best(args.task, best_checkpoint, args.export_onnx)
        return 0
    except Exception as exc:
        print(f"train_yolo: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
