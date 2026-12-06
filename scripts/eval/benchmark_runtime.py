"""Benchmark deployed ONNX Runtime wrappers on CPU/GPU, optionally with tiny synthetic graphs."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval.common import ensure_report_dirs, resolve_repo_path, utc_now, write_json


MODEL_SPECS = {
    "m1": {"module": "m1_vehicle", "input_hw": (384, 640), "classes_key": "m1"},
    "m2": {"module": "m2_plate", "input_hw": (384, 384), "classes_key": "m2"},
    "m3": {"module": "m3_ocr", "input_hw": (48, 224), "classes_key": "m3"},
    "m4": {"module": "m4_face", "input_hw": (384, 640), "classes_key": "m4"},
}
DEFAULT_BATCHES = {"m1": (1,), "m2": (1, 2, 4, 8), "m3": (1, 2, 4, 8), "m4": (1,)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark độ trễ, throughput và footprint ONNX Runtime.")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--providers", nargs="+", choices=("cpu", "cuda"), default=("cpu", "cuda"))
    parser.add_argument("--batches", nargs="+", type=int, choices=(1, 2, 4, 8), default=(1, 2, 4, 8))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument("--synthetic", action="store_true", help="Tạo các ONNX graph nhỏ tạm thời khi chưa có weights thật.")
    return parser


def system_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(), "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
    }
    try:
        import psutil
        info["ram_total_gb"] = psutil.virtual_memory().total / (1024 ** 3)
    except ImportError:
        info["ram_total_gb"] = None
    try:
        command = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
        result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=False)
        info["gpu"] = [line.strip() for line in result.stdout.splitlines() if line.strip()] if result.returncode == 0 else []
    except (OSError, subprocess.TimeoutExpired):
        info["gpu"] = []
    try:
        import onnxruntime as ort
        info["onnxruntime"] = ort.__version__
        info["available_execution_providers"] = list(ort.get_available_providers())
    except ImportError:
        info["onnxruntime"] = None
        info["available_execution_providers"] = []
    return info


def _class_contract(task: str, cfg: dict[str, Any]) -> list[str] | None:
    from edge_alpr.types import PLATE_LAYOUTS, VEHICLE_CLASSES

    section = cfg.get(MODEL_SPECS[task]["classes_key"], {})
    if task == "m3":
        return None
    defaults = {"m1": VEHICLE_CLASSES, "m2": PLATE_LAYOUTS, "m4": ("face",)}
    key = "classes"
    names = section.get(key, defaults[task])
    return [str(item) for item in names]


def _synthetic_model(task: str, directory: Path, cfg: dict[str, Any]) -> Path:
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as exc:
        raise RuntimeError("--synthetic requires the optional ONNX package (install edge-alpr[dev]).") from exc
    from edge_alpr.types import PLATE_CHARSET

    spec = MODEL_SPECS[task]
    height, width = spec["input_hw"]
    module = str(spec["module"])
    input_name, output_name = "images", "output"
    output_tail = np.asarray([1, len(PLATE_CHARSET) + 1], dtype=np.int64) if task == "m3" else np.asarray([1], dtype=np.int64)
    initializer = [
        numpy_helper.from_array(np.asarray(0, dtype=np.int64), name="batch_index"),
        numpy_helper.from_array(np.asarray([0], dtype=np.int64), name="unsqueeze_axis"),
        numpy_helper.from_array(output_tail, name="output_tail"),
        numpy_helper.from_array(np.asarray([0.0], dtype=np.float32), name="zero_value"),
    ]
    nodes = [
        helper.make_node("Shape", [input_name], ["input_shape"]),
        helper.make_node("Gather", ["input_shape", "batch_index"], ["batch_dim"], axis=0),
        helper.make_node("Unsqueeze", ["batch_dim", "unsqueeze_axis"], ["batch_vec"]),
        helper.make_node("Concat", ["batch_vec", "output_tail"], ["output_shape"], axis=0),
        helper.make_node("ConstantOfShape", ["output_shape"], [output_name], value=initializer[-1]),
    ]
    graph = helper.make_graph(
        nodes, f"edge_alpr_synthetic_{task}",
        [helper.make_tensor_value_info(input_name, TensorProto.FLOAT, ["N", 3, height, width])],
        [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, ["N", *([1, len(PLATE_CHARSET) + 1] if task == "m3" else [1])])],
        initializer=initializer[:-1],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = min(model.ir_version, 9)
    onnx.checker.check_model(model)
    onnx_path = directory / f"{task}_synthetic.onnx"
    onnx.save(model, onnx_path)
    classes = _class_contract(task, cfg)
    meta = {
        "module": module,
        "input_hw": [height, width],
        "class_names": classes,
        "charset": PLATE_CHARSET if task == "m3" else None,
        "input": {"name": input_name, "shape": ["N", 3, height, width]},
        "output": {"name": output_name, "layout": "synthetic"},
        "output_layout": "synthetic",
    }
    (directory / f"{task}_synthetic.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return onnx_path


def _model_classes(task: str, cfg: dict[str, Any]) -> tuple[list[str] | None, str | None]:
    from edge_alpr.types import PLATE_CHARSET
    return _class_contract(task, cfg), PLATE_CHARSET if task == "m3" else None


def _backend(path: Path, task: str, cfg: dict[str, Any], provider: str):
    from edge_alpr.backend import OnnxBackend

    classes, charset = _model_classes(task, cfg)
    return OnnxBackend(
        path, expected_module=str(MODEL_SPECS[task]["module"]),
        expected_input_hw=tuple(MODEL_SPECS[task]["input_hw"]),
        expected_classes=classes, expected_charset=charset, provider=provider,
    )


def _percentile(values: np.ndarray, quantile: float) -> float:
    return float(np.percentile(values, quantile)) if values.size else 0.0


def _write_tables(rows: list[dict[str, Any]], tables_dir: Path) -> None:
    fields = ["model", "provider", "batch", "file_mb", "batches_per_sec", "samples_per_sec",
              "mean_ms", "std_ms", "p50_ms", "p95_ms", "p99_ms", "error"]
    csv_path = tables_dir / "benchmark_runtime.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in rows)
    lines = ["| Model | Provider | Batch | File MB | Batch/s | Samples/s | Mean ms | p50 ms | p95 ms | p99 ms | Error |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        error = str(row.get("error") or "").replace("|", "\\|")
        def fmt(key: str) -> str:
            value = row.get(key)
            return f"{value:.3f}" if isinstance(value, (int, float)) else "—"
        lines.append(f"| {row['model']} | {row['provider']} | {row['batch']} | {fmt('file_mb')} | {fmt('batches_per_sec')} | {fmt('samples_per_sec')} | {fmt('mean_ms')} | {fmt('p50_ms')} | {fmt('p95_ms')} | {fmt('p99_ms')} | {error} |")
    (tables_dir / "benchmark_runtime.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    from edge_alpr.config import load_config

    if args.runs < 1 or args.warmup < 0:
        raise ValueError("--runs must be >= 1 and --warmup must be >= 0")
    if not args.batches or any(size < 1 for size in args.batches):
        raise ValueError("--batches values must be positive")
    directories = ensure_report_dirs(args.out_dir)
    cfg_loaded = load_config(resolve_repo_path(args.config))
    cfg = cfg_loaded.inference
    weights_dir = resolve_repo_path(args.weights_dir)
    hardware = system_info()
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    temp = tempfile.TemporaryDirectory(prefix="edge-alpr-benchmark-") if args.synthetic else None
    try:
        for task, spec in MODEL_SPECS.items():
            real_path = weights_dir / {
                "m1": "vehicle_yolo11n.onnx", "m2": "plate_yolo11n.onnx",
                "m3": "plate_rec_ppocrv5.onnx", "m4": "face_yolo11n.onnx",
            }[task]
            if args.synthetic:
                model_path = _synthetic_model(task, Path(temp.name), cfg)
            else:
                model_path = real_path
            batches = [size for size in args.batches if size in DEFAULT_BATCHES[task]]
            if task in {"m1", "m4"}:
                batches = [1]
            if not model_path.is_file():
                message = f"Model not found: {model_path}"
                errors.append({"model": task, "error": message})
                for provider in args.providers:
                    rows.append({"model": task, "provider": provider, "batch": None,
                                 "file_mb": None, "error": message})
                continue
            file_mb = model_path.stat().st_size / (1024 * 1024)
            for provider in args.providers:
                for batch_size in batches:
                    row: dict[str, Any] = {"model": task, "provider": provider, "batch": batch_size,
                                           "file_mb": file_mb, "error": None}
                    backend = None
                    try:
                        backend = _backend(model_path, task, cfg, provider)
                        tensor = np.random.default_rng(42).random(
                            (batch_size, 3, *spec["input_hw"]), dtype=np.float32
                        )
                        for _ in range(args.warmup):
                            backend.run(tensor)
                        samples_ms = np.empty(args.runs, dtype=np.float64)
                        for index in range(args.runs):
                            start = time.perf_counter()
                            backend.run(tensor)
                            samples_ms[index] = (time.perf_counter() - start) * 1000.0
                        mean_ms = float(np.mean(samples_ms))
                        row.update({
                            "batches_per_sec": 1000.0 / mean_ms if mean_ms > 0.0 else 0.0,
                            "samples_per_sec": batch_size * 1000.0 / mean_ms if mean_ms > 0.0 else 0.0,
                            "mean_ms": mean_ms, "std_ms": float(np.std(samples_ms)),
                            "p50_ms": _percentile(samples_ms, 50), "p95_ms": _percentile(samples_ms, 95),
                            "p99_ms": _percentile(samples_ms, 99),
                        })
                    except Exception as exc:
                        row["error"] = str(exc)
                        errors.append({"model": task, "provider": provider, "batch": str(batch_size), "error": str(exc)})
                    finally:
                        close = getattr(backend, "close", None)
                        if callable(close):
                            close()
                    rows.append(row)
    finally:
        if temp is not None:
            temp.cleanup()
    payload = {"generated_at": utc_now(), "hardware": hardware, "synthetic": bool(args.synthetic),
               "weights_dir": str(weights_dir), "requested_providers": list(args.providers),
               "batch_sizes": list(args.batches), "warmup": args.warmup, "runs": args.runs,
               "results": rows, "errors": errors}
    write_json(directories["metrics"] / "benchmark_runtime.json", payload)
    _write_tables(rows, directories["tables"])
    if errors:
        (directories["errors"] / "benchmark_runtime.txt").write_text(
            "\n".join(f"{item.get('model')} {item.get('provider', '')} {item.get('batch', '')}: {item['error']}" for item in errors) + "\n",
            encoding="utf-8",
        )
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_benchmark(args)
    except Exception as exc:
        print(f"benchmark_runtime: {exc}", file=sys.stderr)
        return 2
    successful = sum(not row.get("error") for row in result["results"])
    print(f"Completed {successful}/{len(result['results'])} benchmark cases; metrics: {resolve_repo_path(args.out_dir) / 'metrics' / 'benchmark_runtime.json'}")
    return 0 if successful else 2


if __name__ == "__main__":
    raise SystemExit(main())
