"""Run metadata and tensor-contract smoke tests for M1-M3 and optional D-FINE/LPRNet."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from edge_alpr.backend import OnnxBackend
from edge_alpr.exceptions import ContractMismatchError
from edge_alpr.types import PLATE_CHARSET, PLATE_LAYOUTS, VEHICLE_CLASSES


@dataclass(frozen=True, slots=True)
class ModelSpec:
    key: str
    filename: str
    module: str
    arch: str
    input_hw: tuple[int, int]
    batch: int
    classes: tuple[str, ...] | None = None
    charset: str | None = None
    output_kind: str = "yolo"
    output_channels: int | None = None
    anchors: int | None = None
    dynamic_batch: bool = False

    @property
    def batch_profiles(self) -> tuple[int, ...]:
        return (1, 4, 8) if self.dynamic_batch else (1,)


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec("m1", "vehicle_yolo11n.onnx", "m1_vehicle", "yolo", (384, 640), 1,
              VEHICLE_CLASSES, output_channels=8, anchors=5040),
    ModelSpec("m2", "plate_yolo11n.onnx", "m2_plate", "yolo", (384, 384), 2,
              PLATE_LAYOUTS, output_channels=6, anchors=3024, dynamic_batch=True),
    ModelSpec("m3", "plate_rec_ppocrv5.onnx", "m3_ocr", "ppocr", (48, 224), 2,
              charset=PLATE_CHARSET, output_kind="ctc", dynamic_batch=True),
)

COMPARISON_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec("m1_dfine", "vehicle_dfine_n.onnx", "m1_vehicle", "dfine", (640, 640), 1,
              VEHICLE_CLASSES, output_kind="dfine"),
    ModelSpec("m3_lprnet", "plate_rec_lprnet.onnx", "m3_ocr", "lprnet", (24, 94), 2,
              charset=PLATE_CHARSET, output_kind="lprnet", dynamic_batch=True),
)

TRAFFIC_MODEL_KEYS = frozenset({"m1", "m2", "m3", "m1_dfine", "m3_lprnet"})


def specs_for_mode(mode: str, *, include_comparison: bool = False) -> tuple[ModelSpec, ...]:
    """Return mode models; comparison models are opt-in to preserve v5.0 defaults."""
    specs = (*MODEL_SPECS, *(COMPARISON_SPECS if include_comparison else ()))
    if mode == "all":
        return tuple(specs)
    if mode == "traffic":
        return tuple(spec for spec in specs if spec.key in TRAFFIC_MODEL_KEYS)
    if mode == "traffic_fullframe":
        return tuple(spec for spec in specs if spec.module in {"m2_plate", "m3_ocr"})
    raise ValueError("mode phải là all, traffic hoặc traffic_fullframe")


def _validate_output(spec: ModelSpec, output: Any, batch_size: int) -> None:
    if spec.output_kind == "dfine":
        if not isinstance(output, dict) or not {"logits", "boxes"}.issubset(output):
            raise ContractMismatchError("D-FINE cần outputs logits và boxes")
        logits, boxes = np.asarray(output["logits"]), np.asarray(output["boxes"])
        if logits.shape != (1, 300, 4) or boxes.shape != (1, 300, 4):
            raise ContractMismatchError(f"D-FINE outputs cần (1,300,4)/(1,300,4), nhận {logits.shape}/{boxes.shape}")
        if not np.isfinite(logits).all() or not np.isfinite(boxes).all():
            raise ContractMismatchError("D-FINE outputs chứa NaN/Inf")
        if np.any(boxes < -1e-3) or np.any(boxes > 1.0 + 1e-3):
            raise ContractMismatchError("D-FINE normalized cxcywh boxes phải thuộc [0, 1]")
        return

    value = np.asarray(output)
    if value.ndim == 0 or value.shape[0] != batch_size:
        raise ContractMismatchError(f"output batch phải bằng {batch_size}, nhận {value.shape}")
    if not np.isfinite(value).all():
        raise ContractMismatchError("output chứa NaN/Inf")
    if spec.output_kind == "yolo":
        if value.shape != (batch_size, spec.output_channels, spec.anchors):
            raise ContractMismatchError(
                f"output cần ({batch_size},{spec.output_channels},{spec.anchors}), nhận {value.shape}"
            )
    elif spec.output_kind == "ctc":
        if value.ndim != 3 or value.shape[1] < 21 or value.shape[2] != len(PLATE_CHARSET) + 1:
            raise ContractMismatchError(f"PP-OCR output cần (B,T,32), T>=21; nhận {value.shape}")
    elif spec.output_kind == "lprnet":
        if value.ndim != 3 or value.shape[1] < 18 or value.shape[2] != len(PLATE_CHARSET) + 1:
            raise ContractMismatchError(f"LPRNet output cần (B,T,32), T>=18; nhận {value.shape}")


def _check_runtime_meta(backend: Any, spec: ModelSpec) -> None:
    meta = getattr(backend, "meta", None)
    if meta is None:
        return
    if getattr(meta, "arch", spec.arch) != spec.arch:
        raise ContractMismatchError(f"arch={getattr(meta, 'arch', None)!r}, cần {spec.arch!r}")
    module_aliases = {"m1": "m1_vehicle", "m2": "m2_plate", "m3": "m3_ocr"}
    actual_module = module_aliases.get(getattr(meta, "module", spec.module), getattr(meta, "module", spec.module))
    if actual_module != spec.module:
        raise ContractMismatchError(f"module={getattr(meta, 'module', None)!r}, cần {spec.module!r}")
    if tuple(getattr(meta, "input_hw", spec.input_hw)) != spec.input_hw:
        raise ContractMismatchError(f"input_hw={getattr(meta, 'input_hw', None)!r}, cần {spec.input_hw!r}")


def verify_one(
    weights_dir: Path,
    spec: ModelSpec,
    provider: str = "auto",
    *,
    repeats: int = 10,
    warmup: int = 2,
) -> dict[str, Any]:
    """Run each required batch profile and summarize latency and file size."""
    path = weights_dir / spec.filename
    profile_reports: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "model": spec.key, "file": spec.filename, "arch": spec.arch,
        "input_hw": list(spec.input_hw), "ok": False, "status": "FAIL",
        "size_mb": round(path.stat().st_size / (1024.0 * 1024.0), 4) if path.is_file() else None,
        "latency_ms": 0.0, "latency": {}, "profiles": profile_reports,
        "shape": None, "error": "",
    }
    try:
        sidecar = path.with_suffix(".meta.json")
        if path.is_file() and sidecar.is_file():
            expected = json.loads(sidecar.read_text(encoding="utf-8-sig")).get("onnx_sha256")
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            report["sha256"] = digest.hexdigest()
            if expected is not None and report["sha256"] != expected:
                raise ContractMismatchError("SHA-256 của tệp ONNX khác sidecar")
        backend = OnnxBackend(
            path, expected_module=spec.module, expected_input_hw=spec.input_hw,
            expected_classes=spec.classes, expected_charset=spec.charset, provider=provider,
        )
        _check_runtime_meta(backend, spec)
        active = list(getattr(backend, "providers", []))
        report["providers"] = active
        if provider == "cuda" and active[:1] != ["CUDAExecutionProvider"]:
            raise ContractMismatchError(f"CUDA được yêu cầu nhưng session dùng {active}")
        for batch_size in spec.batch_profiles:
            batch = np.zeros((batch_size, 3, *spec.input_hw), dtype=np.float32)

            def run() -> Any:
                return backend.run_outputs(batch) if spec.output_kind == "dfine" else backend.run(batch)

            result = run()
            _validate_output(spec, result, batch_size)
            for _ in range(max(0, warmup)):
                _validate_output(spec, run(), batch_size)
            measurements: list[float] = []
            for _ in range(max(1, repeats)):
                started = time.perf_counter()
                result = run()
                measurements.append((time.perf_counter() - started) * 1000.0)
                _validate_output(spec, result, batch_size)
            output_shapes = ({key: list(np.asarray(value).shape) for key, value in result.items()}
                             if isinstance(result, dict) else list(np.asarray(result).shape))
            profile_reports.append({
                "batch": batch_size,
                "shape": output_shapes,
                "latency_ms": {
                    "p50": float(np.percentile(measurements, 50)),
                    "p95": float(np.percentile(measurements, 95)),
                    "mean": float(np.mean(measurements)),
                },
            })
        report["ok"] = True
        report["status"] = "PASS"
        batch_one_latency = next(item["latency_ms"] for item in profile_reports if item["batch"] == 1)
        report["latency_ms"] = batch_one_latency["mean"]
        report["latency"] = dict(batch_one_latency)
        report["shape"] = profile_reports[0]["shape"] if profile_reports else None
    except Exception as exc:
        report["error"] = str(exc)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--provider", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--mode", choices=("all", "traffic", "traffic_fullframe"), default="all")
    parser.add_argument("--include-comparison", "--all", dest="include_comparison", action="store_true",
                        help="Also check vehicle_dfine_n.onnx and plate_rec_lprnet.onnx")
    parser.add_argument("--repeats", type=int, default=10, help="Timed executions per batch profile")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--json-out", type=Path, default=Path("report/diagnostics/onnx_contracts.json"), help="Write per-model PASS/FAIL, size and latency summary")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.repeats < 1 or args.warmup < 0:
        print("verify_onnx_contracts: repeats must be >=1 and warmup >=0", file=sys.stderr)
        return 2
    weights_dir = args.weights_dir.expanduser()
    if not weights_dir.is_absolute():
        weights_dir = (ROOT / weights_dir).resolve()
    reports = [verify_one(weights_dir, spec, args.provider, repeats=args.repeats, warmup=args.warmup)
               for spec in specs_for_mode(args.mode, include_comparison=args.include_comparison)]
    print(f"{'Model':<12} {'Status':<7} {'Arch':<9} {'Size MB':>9} {'p50 ms':>10} {'p95 ms':>10} {'Mean ms':>10} Detail")
    print("-" * 110)
    for item in reports:
        latency = item["latency"]
        print(f"{item['model']:<12} {item['status']:<7} {item['arch']:<9} "
              f"{(item['size_mb'] if item['size_mb'] is not None else 0):>9.3f} "
              f"{latency.get('p50', 0):>10.2f} {latency.get('p95', 0):>10.2f} "
              f"{latency.get('mean', 0):>10.2f} {item['error']}")
    if args.json_out is not None:
        output = args.json_out.expanduser()
        if not output.is_absolute():
            output = (ROOT / output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"mode": args.mode, "provider": args.provider, "include_comparison": args.include_comparison,
                                      "models": reports}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if all(item["ok"] for item in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
