"""Benchmark deployed model wrappers or the end-to-end Edge ALPR pipeline."""

from __future__ import annotations

import argparse
from copy import deepcopy
import inspect
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from scripts.eval.common import resolve_repo_path, utc_now, write_json
from scripts.eval_e2e_video import (
    _matrix_variants,
    _parse_resolution,
    _single_variant,
    create_runtime_pipeline,
    iter_video_frames,
)

MODEL_CASES = {
    "m1_yolo": ("m1", "yolo", "vehicle_yolo11n.onnx", (384, 640)),
    "m2": ("m2", None, "plate_yolo11n.onnx", (384, 384)),
    "m3_ppocr": ("m3", "ppocr", "plate_rec_ppocrv5.onnx", (48, 224)),
    "m4": ("m4", None, "face_yolo11n.onnx", (384, 640)),
    "m1_dfine": ("m1", "dfine", "vehicle_dfine_n.onnx", (640, 640)),
    "m3_lprnet": ("m3", "lprnet", "plate_rec_lprnet.onnx", (24, 94)),
}
DEFAULT_CASES = ("m1_yolo", "m2", "m3_ppocr", "m4")
COMPARISON_CASES = ("m1_dfine", "m3_lprnet")


def _percentiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
    return {"p50": float(np.percentile(array, 50)), "p95": float(np.percentile(array, 95)), "mean": float(array.mean())}


def _environment(selected_provider: Sequence[str]) -> dict[str, Any]:
    import onnxruntime as ort

    return {
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "onnxruntime_version": ort.__version__,
        "available_providers": list(ort.get_available_providers()),
        "selected_provider": selected_provider,
    }


def _runtime_provider(model: Any, fallback: str) -> str:
    session = getattr(getattr(model, "backend", None), "session", None)
    getter = getattr(session, "get_providers", None)
    providers = getter() if callable(getter) else []
    return str(providers[0]) if providers else fallback


def _peak_rss_mb() -> float | None:
    current_rss = None
    try:
        import psutil

        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)
        current_rss = getattr(info, "rss", None)
        if peak is not None:
            return float(peak) / (1024.0 * 1024.0)
    except ImportError:
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            process = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb)
            if ok:
                return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except (AttributeError, OSError):
            pass
    try:
        import resource

        value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return value / (1024.0 if sys.platform != "darwin" else 1024.0 * 1024.0)
    except (ImportError, OSError, AttributeError):
        return float(current_rss) / (1024.0 * 1024.0) if current_rss is not None else None


def _model_runner(case: str, weights_dir: Path, provider: str) -> tuple[Callable[[int], Any], Any, Path, tuple[int, int]]:
    from edge_alpr.detect.face import FaceDetector
    from edge_alpr.detect.plate import PlateDetector
    from edge_alpr.detect.vehicle import VehicleDetector
    from edge_alpr.plate.ocr import PlateRecognizer
    task, arch, filename, input_hw = MODEL_CASES[case]
    path = weights_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"ONNX weights not found: {path}")
    loaded = __import__("edge_alpr.config", fromlist=["load_config"]).load_config(
        resolve_repo_path("configs/config.yaml"), resolve_repo_path("configs/plate_rules.yaml")
    )
    cfg = deepcopy(loaded.inference)
    cfg["runtime"]["provider"] = provider
    image = np.full((720, 1280, 3), 96, dtype=np.uint8)
    cv2.rectangle(image, (300, 200), (900, 640), (30, 100, 210), -1)
    plate = np.full((50, 180, 3), 240, dtype=np.uint8)
    cv2.putText(plate, "30K12345", (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    if task == "m1":
        cfg["m1"]["arch"] = arch
        model = VehicleDetector(cfg, model_path=path)
        call = lambda batch: [model.detect(image) for _ in range(batch)]
    elif task == "m2":
        model = PlateDetector(cfg, model_path=path)
        call = lambda batch: model.detect_batch([image] * batch)
    elif task == "m3":
        cfg["m3"]["arch"] = arch
        model = PlateRecognizer(cfg, model_path=path)
        call = lambda batch: model.recognize_batch([(plate, "plate_1line")] * batch)
    elif task == "m4":
        model = FaceDetector(cfg, model_path=path)
        call = lambda batch: [model.detect_frame(image) for _ in range(batch)]
    return call, model, path, input_hw


def benchmark_models(args: argparse.Namespace) -> dict[str, Any]:
    weights_dir = resolve_repo_path(args.weights_dir)
    selected_cases = list(DEFAULT_CASES)
    if args.include_comparison:
        selected_cases.extend(COMPARISON_CASES)
    providers = [args.provider] if args.provider else list(args.providers or ("cpu", "cuda"))
    rows = []
    total_weight_paths: set[Path] = set()
    for case in selected_cases:
        task = MODEL_CASES[case][0]
        batches = (1, 4, 8) if task in {"m2", "m3"} else (1,)
        for provider in providers:
            runner = model = path = None
            completed_batches: set[int] = set()
            try:
                runner, model, path, _input_hw = _model_runner(case, weights_dir, provider)
                total_weight_paths.add(path)
                for batch_size in batches:
                    for _ in range(args.warmup):
                        runner(batch_size)
                    samples: list[float] = []
                    start_all = time.perf_counter()
                    for _ in range(args.frames):
                        started = time.perf_counter()
                        runner(batch_size)
                        samples.append((time.perf_counter() - started) * 1000.0)
                    elapsed = time.perf_counter() - start_all
                    stats = _percentiles(samples)
                    rows.append({
                        "model": case, "task": task, "provider": provider, "batch": batch_size,
                        "selected_provider": _runtime_provider(model, provider),
                        "warmup": args.warmup, "frames": args.frames * batch_size,
                        "fps": args.frames * batch_size / elapsed if elapsed > 0 else 0.0,
                        "latency_ms": stats,
                        "weights_mb": path.stat().st_size / (1024.0 * 1024.0),
                        "error": None,
                    })
                    completed_batches.add(batch_size)
            except Exception as exc:
                for batch_size in batches:
                    if batch_size not in completed_batches:
                        rows.append({"model": case, "task": task, "provider": provider, "batch": batch_size,
                                     "warmup": args.warmup, "frames": 0, "fps": 0.0,
                                     "selected_provider": provider,
                                     "latency_ms": _percentiles([]), "weights_mb": None, "error": str(exc)})
            finally:
                close = getattr(getattr(model, "backend", None), "close", None)
                if callable(close):
                    close()
    selected_providers = sorted({str(row.get("selected_provider", row["provider"])) for row in rows})
    environment = _environment(selected_providers)
    payload = {
        "schema_version": 1, "generated_at": utc_now(), "mode": "models",
        "environment": environment,
        "selected_provider": selected_providers,
        "weights_total_mb": sum(path.stat().st_size for path in total_weight_paths) / (1024.0 * 1024.0),
        "warmup": args.warmup, "frames_per_case": args.frames, "results": rows,
        "peak_rss_mb": _peak_rss_mb(),
    }
    return payload


def _instrument_method(obj: Any, method_name: str, stage_name: str, measurements: dict[str, list[float]]) -> None:
    original = getattr(obj, method_name, None)
    if not callable(original):
        return

    def measured(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            measurements.setdefault(stage_name, []).append((time.perf_counter() - started) * 1000.0)

    setattr(obj, method_name, measured)


def _pipeline_stages(pipeline: Any) -> dict[str, list[float]]:
    samples: dict[str, list[float]] = {}
    _instrument_method(getattr(pipeline, "vehicle_detector", None), "detect", "m1", samples)
    _instrument_method(getattr(pipeline, "tracker", None), "step", "track", samples)
    worker = getattr(pipeline, "worker", None)
    for name, method, stage in (
        ("plate_detector", "detect_batch", "m2"),
        ("plate_recognizer", "recognize_batch", "m3"),
    ):
        model = getattr(pipeline, name, None)
        if model is None and worker is not None:
            model = getattr(worker, name, None)
        _instrument_method(model, method, stage, samples)
    _instrument_method(getattr(pipeline, "face_detector", None), "detect_frame", "m4", samples)
    return samples


def benchmark_pipeline(args: argparse.Namespace, *, pipeline_factory: Any | None = None) -> dict[str, Any]:
    if pipeline_factory is None:
        pipeline_factory = create_runtime_pipeline
    weights_dir = resolve_repo_path(args.weights_dir)
    rules_path = resolve_repo_path(args.rules)
    provider = args.provider or "auto"
    variants = (_matrix_variants(args.config or Path("configs/config.yaml"), weights_dir, rules_path)
                if args.matrix else _single_variant(args.config, weights_dir, rules_path))
    resolution = _parse_resolution(args.resolution)
    results = []
    for variant in variants:
        pipeline = pipeline_factory(variant["inference"], variant["plate_rules"], weights_dir, provider)
        model_providers = {
            name: _runtime_provider(model, provider)
            for name, attribute in (("m1", "vehicle_detector"), ("m2", "plate_detector"),
                                    ("m3", "plate_recognizer"),
                                    ("m4", "face_detector"))
            if (model := getattr(pipeline, attribute, None)) is not None
            or (worker := getattr(pipeline, "worker", None)) is not None
            and (model := getattr(worker, attribute, None)) is not None
        }
        stage_samples = _pipeline_stages(pipeline)
        frame_samples: list[float] = []
        measured = 0
        frame_limit = args.synthetic_frames if args.synthetic_frames > 0 else args.warmup + args.frames
        try:
            process_parameters = inspect.signature(pipeline.process_frame).parameters
            process_supports_sync = "sync" in process_parameters or any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in process_parameters.values()
            )
            frames = iter_video_frames(
                args.video or "<synthetic>", max_frames=frame_limit,
                synthetic_frames=frame_limit if args.video is None else 0,
                resolution=resolution,
            )
            for index, (frame, timestamp) in enumerate(frames):
                frame_started = time.perf_counter()
                if process_supports_sync:
                    result = pipeline.process_frame(frame, timestamp, sync=True)
                else:
                    result = pipeline.process_frame(frame, timestamp)
                if index >= args.warmup:
                    frame_samples.append((time.perf_counter() - frame_started) * 1000.0)
                    measured += 1
                elif index + 1 == args.warmup:
                    for values in stage_samples.values():
                        values.clear()
                if measured >= args.frames:
                    break
        finally:
            shutdown = getattr(pipeline, "shutdown", None)
            if callable(shutdown):
                shutdown()
        if not frame_samples:
            raise ValueError(f"No frames were benchmarked for {variant['name']}")
        selected_weights = _weight_paths(variant["inference"], weights_dir)
        results.append({
            "configuration": variant["name"], "config_source": variant["config_source"],
            "arch": {"m1": variant["inference"].get("m1", {}).get("arch"),
                     "m3": variant["inference"].get("m3", {}).get("arch")},
            "provider": provider, "selected_provider": next(iter(model_providers.values()), provider),
            "model_providers": model_providers, "warmup": args.warmup, "frames": measured,
            "fps": measured / max(1e-12, sum(frame_samples) / 1000.0),
            "latency_ms": _percentiles(frame_samples),
            "stage_latency_ms": {key: _percentiles(values) for key, values in stage_samples.items()},
            "weights_mb": sum(path.stat().st_size for path in selected_weights if path.is_file()) / (1024.0 * 1024.0),
            "peak_rss_mb": _peak_rss_mb(),
        })
    unique_weights = {path for variant in variants for path in _weight_paths(variant["inference"], weights_dir) if path.is_file()}
    actual_providers = sorted({str(row["selected_provider"]) for row in results})
    env = _environment(actual_providers)
    return {
        "schema_version": 1, "generated_at": utc_now(), "mode": "pipeline",
        "environment": env, "requested_provider": provider, "selected_provider": actual_providers,
        "weights_total_mb": sum(path.stat().st_size for path in unique_weights) / (1024.0 * 1024.0),
        "warmup": args.warmup, "frames": args.frames, "video": str(args.video) if args.video else None,
        "synthetic_frames": args.synthetic_frames, "resolution": args.resolution,
        "results": results, "peak_rss_mb": _peak_rss_mb(),
    }


def _weight_paths(cfg: dict[str, Any], weights_dir: Path) -> list[Path]:
    if str(cfg.get("app", {}).get("mode", "traffic")) == "security":
        defaults = (("m4", "face_yolo11n.onnx"),)
    else:
        defaults = [
            ("m1", "vehicle_dfine_n.onnx" if cfg.get("m1", {}).get("arch") == "dfine" else "vehicle_yolo11n.onnx"),
            ("m2", "plate_yolo11n.onnx"),
            ("m3", "plate_rec_lprnet.onnx" if cfg.get("m3", {}).get("arch") == "lprnet" else "plate_rec_ppocrv5.onnx"),
        ]
    paths = []
    for section, default_name in defaults:
        value = cfg.get(section, {}).get("model_path")
        path = Path(value).expanduser() if value else weights_dir / default_name
        paths.append(path.resolve() if path.is_absolute() else resolve_repo_path(path))
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("models", "pipeline"), required=True)
    parser.add_argument("--include-comparison", action="store_true", help="Include D-FINE-N and LPRNet model cases")
    parser.add_argument("--matrix", action="store_true", help="Run pipeline mode with all four M1×M3 configurations")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--rules", type=Path, default=Path("configs/plate_rules.yaml"))
    parser.add_argument("--providers", nargs="+", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--provider", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--synthetic-frames", type=int)
    parser.add_argument("--resolution", default="1280x720")
    parser.add_argument("--json-out", type=Path, default=Path("reports/benchmark_pipeline.json"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "pipeline" and args.video is not None and args.synthetic_frames is not None:
        raise SystemExit("--video and --synthetic-frames cannot be used together in pipeline mode")
    if args.synthetic_frames is None:
        args.synthetic_frames = 0
    if args.warmup < 0 or args.frames < 1 or args.synthetic_frames < 0:
        raise SystemExit("warmup must be >= 0; frames must be >= 1; synthetic-frames must be >= 0")
    if args.mode == "pipeline" and args.providers is not None:
        raise SystemExit("--providers is only valid with --mode models; use --provider for pipeline mode")
    if args.mode == "pipeline" and args.video is None and args.synthetic_frames < args.warmup + args.frames:
        raise SystemExit("pipeline mode needs --video or --synthetic-frames >= warmup + frames")
    if args.mode == "models" and args.matrix:
        raise SystemExit("--matrix is only valid with --mode pipeline")
    if args.mode == "models" and args.synthetic_frames:
        raise SystemExit("--synthetic-frames is only valid with --mode pipeline")
    try:
        payload = benchmark_models(args) if args.mode == "models" else benchmark_pipeline(args)
        write_json(resolve_repo_path(args.json_out), payload)
    except Exception as exc:
        print(f"benchmark_pipeline: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote benchmark JSON: {resolve_repo_path(args.json_out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
