"""Fine-tune YOLO11n for the M1 and M2 detection contracts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT, ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from edge_alpr.types import PLATE_LAYOUTS, VEHICLE_CLASSES
try:
    from scripts.train.train_utils import EpochProgress, resolve_output_dir, tee_to_log
except ImportError:
    from train_utils import EpochProgress, resolve_output_dir, tee_to_log


TASK_CLASSES: dict[str, tuple[str, ...]] = {
    "m1": VEHICLE_CLASSES,
    "m2": PLATE_LAYOUTS,
}
DEFAULT_NAMES = {
    "m1": "m1_vehicle_yolo11n_retrain",
    "m2": "m2_plate_yolo11n",
}
DEFAULT_IMGSZ = {"m1": 640, "m2": 384}
DEFAULT_ONNX_OUTPUTS = {
    "m1": Path("weights/vehicle_yolo11n.onnx"),
    "m2": Path("weights/plate_yolo11n.onnx"),
}
_AUTO_EXPORT_ONNX = Path("__auto_weights__")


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
    if nc != len(expected) or names != list(expected):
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
        data_script_dir = str(ROOT / "scripts" / "data")
        if data_script_dir not in sys.path:
            sys.path.insert(0, data_script_dir)
        from scripts.data.prepare_m1_data import check_yolo_dataset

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
    parser.add_argument("--task", choices=("m1", "m2"), default="m1")
    parser.add_argument("--data", type=Path, required=True, help="Đường dẫn data.yaml")
    parser.add_argument("--pretrained", default="yolo11n.pt", help="Checkpoint khởi tạo YOLO")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", "--batch", dest="batch_size", type=int, default=16)
    parser.add_argument("--imgsz", type=int, help="Ghi đè kích thước ảnh mặc định theo task")
    parser.add_argument(
        "--rect",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Bật rectangular batching (tắt mặc định để giữ shuffle=True)",
    )
    parser.add_argument("--workers", "--num-workers", dest="workers", type=int, default=4, help="Số worker DataLoader (>= 0)")
    parser.add_argument("--device", default="auto", help='"auto", "cpu", "cuda", "0", "0,1", ...')
    parser.add_argument("--lr", "--lr0", dest="lr", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, help="Thư mục run đầy đủ, neo vào gốc repo")
    parser.add_argument("--project", type=Path, default=Path("runs/train"))
    parser.add_argument("--name", help="Tên run (mặc định theo task)")
    parser.add_argument(
        "--exist-ok",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Cho phép ghi đè thư mục run đã có checkpoint (mặc định chặn để tránh mất kết quả cũ)",
    )
    parser.add_argument("--resume", type=Path, help="last.pt hoặc thư mục run cần tiếp tục")
    parser.add_argument("--freeze", type=int, default=None, help="Số lớp đầu giữ cố định khi fine-tune")
    parser.add_argument("--cache", choices=("false", "ram", "disk"), default="false")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--plots",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Lưu biểu đồ và ảnh đối chiếu dự đoán/nhãn trong thư mục run",
    )
    parser.add_argument("--dry-run", action="store_true", help="Kiểm tra dữ liệu và load model, không train")
    parser.add_argument(
        "--export-onnx",
        nargs="?",
        const=_AUTO_EXPORT_ONNX,
        default=None,
        type=Path,
        help="Xuất best.pt tới ONNX sau khi train (mặc định vào weights/ ở gốc dự án)",
    )
    return parser


def _resume_checkpoint(path: Path) -> Path:
    source = resolve_output_dir(path)
    if source.is_dir():
        source = source / "weights" / "last.pt"
    if not source.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint resume: {source}")
    return source


def _check_output_dir_safe(run_dir: Path, *, resume: Path | None, exist_ok: bool) -> None:
    if resume is not None or exist_ok:
        return
    existing_artifacts = (
        run_dir / "weights" / "best.pt",
        run_dir / "weights" / "last.pt",
    )
    if any(path.exists() for path in existing_artifacts):
        raise FileExistsError(
            f"Thư mục run đã chứa checkpoint cũ: {run_dir}. "
            "Hãy đổi --output-dir/--name mới, dùng --resume để chạy tiếp, hoặc thêm --exist-ok để ghi đè."
        )


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _resolve_device(device: str) -> str:
    value = device.strip()
    lowered = value.lower()
    if lowered == "auto":
        return "0" if _cuda_available() else "cpu"
    if lowered in {"", "cpu"}:
        return "cpu"
    if lowered == "cuda":
        if not _cuda_available():
            raise RuntimeError("--device cuda được chọn nhưng CUDA không khả dụng")
        return "0"
    if lowered.startswith("cuda:") and lowered[5:].isdigit():
        if not _cuda_available():
            raise RuntimeError(f"--device {value} được chọn nhưng CUDA không khả dụng")
        return lowered[5:]
    if all(part.isdigit() for part in value.split(",")):
        return value
    raise ValueError('--device nhận "auto", "cpu", "cuda", "cuda:N", "0", "0,1", ...')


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


def _cache_value(value: str) -> bool | str:
    return False if value == "false" else value


def _resolve_onnx_output(task: str, export_arg: Path) -> Path:
    default_name = DEFAULT_ONNX_OUTPUTS[task].name
    if export_arg == _AUTO_EXPORT_ONNX:
        return resolve_output_dir(DEFAULT_ONNX_OUTPUTS[task])
    resolved = resolve_output_dir(export_arg)
    if resolved.is_dir() or resolved.suffix.lower() != ".onnx":
        return resolved / default_name
    return resolved


def _export_best(task: str, best_checkpoint: Path, output: Path) -> None:
    resolved_output = _resolve_onnx_output(task, output)
    command = [
        sys.executable,
        str(ROOT / "scripts" / "export" / "export_onnx.py"),
        "--task", task,
        "--checkpoint", str(best_checkpoint),
        "--output", str(resolved_output),
        "--force",
    ]
    subprocess.run(command, cwd=ROOT, check=True)


def _normalize_yolo_run_artifacts(run_dir: Path, task: str, *, keep_plots: bool = False) -> None:
    """Put Ultralytics outputs into the shared run layout and persist metrics."""
    run_dir = Path(run_dir)
    args_path = run_dir / "args.yaml"
    config_path = run_dir / "config.yaml"
    if args_path.is_file():
        if config_path.exists():
            config_path.unlink()
        args_path.replace(config_path)

    results_path = run_dir / "results.csv"
    rows: list[dict[str, Any]] = []
    if results_path.is_file():
        with results_path.open(encoding="utf-8-sig", newline="") as stream:
            for raw in csv.DictReader(stream):
                row: dict[str, Any] = {}
                for key, value in raw.items():
                    normalized_key = key.strip() if isinstance(key, str) else key
                    if value is None:
                        continue
                    value = value.strip()
                    try:
                        parsed: Any = float(value)
                        if parsed.is_integer():
                            parsed = int(parsed)
                    except (TypeError, ValueError):
                        parsed = value
                    row[normalized_key] = parsed
                rows.append(row)
    payload = {
        "arch": "yolo",
        "task": task,
        "history": rows,
        "source": "Ultralytics results.csv",
    }
    (run_dir / "train_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    if not keep_plots:
        for pattern in ("*.jpg", "*.jpeg", "*.png"):
            for preview in run_dir.glob(pattern):
                if preview.is_file():
                    preview.unlink()


def main(argv: Sequence[str] | None = None) -> int:
    _configure_cli_encoding()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.imgsz is not None and args.imgsz < 1:
        parser.error("epochs, batch-size và imgsz phải dương; workers phải >= 0")
    if args.freeze is not None and args.freeze < 0:
        parser.error("--freeze phải >= 0")
    if args.lr <= 0 or args.patience < 0:
        parser.error("lr phải dương và patience phải >= 0")

    try:
        args.data = resolve_output_dir(args.data)
        dataset = validate_dataset(args.data, args.task)
        checkpoint = _resume_checkpoint(args.resume) if args.resume else args.pretrained
        if isinstance(checkpoint, Path):
            checkpoint = resolve_output_dir(checkpoint)
        elif Path(str(checkpoint)).exists() or Path(str(checkpoint)).suffix:
            checkpoint = resolve_output_dir(checkpoint)
        from ultralytics import YOLO

        model = YOLO(str(checkpoint), task="detect")
        resolved_imgsz = args.imgsz or DEFAULT_IMGSZ[args.task]
        rectangular = bool(args.rect)
        default_name = DEFAULT_NAMES[args.task]
        if args.task == "m1" and Path(dataset["root"]).name == "m1_dataset_gemini":
            default_name = "m1_vehicle_yolo11n_gemini_retrain"
        run_name = args.name or default_name
        if args.resume and args.output_dir is None:
            resume_checkpoint = _resume_checkpoint(args.resume)
            run_dir = resume_checkpoint.parent.parent if resume_checkpoint.parent.name == "weights" else resume_checkpoint.parent
        elif args.output_dir is not None:
            run_dir = resolve_output_dir(args.output_dir)
            run_name = run_dir.name
        else:
            run_dir = resolve_output_dir(args.project) / run_name
        if args.dry_run:
            print(json.dumps({
                "task": args.task,
                "classes": list(TASK_CLASSES[args.task]),
                "dataset": dataset,
                "pretrained": str(checkpoint),
                "imgsz": resolved_imgsz,
                "rect": rectangular,
                "workers": args.workers,
                "freeze": args.freeze,
                "plots": args.plots,
                "dry_run": True,
                "output_dir": str(run_dir),
            }, ensure_ascii=False, indent=2))
            return 0

        _check_output_dir_safe(run_dir, resume=args.resume, exist_ok=args.exist_ok)
        run_dir.mkdir(parents=True, exist_ok=True)
        progress = EpochProgress(args.epochs, "YOLO")
        model.add_callback("on_fit_epoch_end", progress.on_yolo_epoch_end)
        try:
            with tee_to_log(run_dir / "train.log", append=bool(args.resume)):
                model.train(
                    data=str(Path(args.data).expanduser().resolve()),
                    epochs=args.epochs,
                    batch=args.batch_size,
                    imgsz=int(resolved_imgsz),
                    rect=rectangular,
                    workers=args.workers,
                    device=_resolve_device(args.device),
                    lr0=args.lr,
                    patience=args.patience,
                    seed=args.seed,
                    project=str(run_dir.parent),
                    name=run_dir.name,
                    exist_ok=True,
                    cache=_cache_value(args.cache),
                    amp=args.amp,
                    freeze=args.freeze,
                    plots=args.plots,
                    verbose=True,
                    resume=bool(args.resume),
                )
        finally:
            progress.close()

        trainer = getattr(model, "trainer", None)
        save_dir = Path(getattr(trainer, "save_dir", run_dir)).resolve()
        _normalize_yolo_run_artifacts(save_dir, args.task, keep_plots=args.plots)

        if args.export_onnx is not None:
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
