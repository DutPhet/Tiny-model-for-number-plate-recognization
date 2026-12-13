"""CUDA-only multi-clip benchmark for VN-EdgeAlpr v5.2 traffic modes.

Clip density labels are qualitative observations of representative frames, not
video ground truth. Voting and provisional-capture counters are operational
telemetry and must not be interpreted as end-to-end ALPR precision/recall.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sysconfig
import sys
import tempfile
import time
from typing import Any, Sequence

import cv2
import numpy as np

# OpenCV/FFmpeg otherwise may allocate a large HEVC decoder thread pool on
# high-core-count machines while the CUDA sessions are resident.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
cv2.setNumThreads(1)

ROOT = Path(__file__).resolve().parents[2]
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from scripts.eval.common import default_model_weight, resolve_repo_path, utc_now

VIDEO_DENSITY = {
    "demo_crowded.mp4": ("đông đúc", "nhiều xe máy/xe con đồng thời trong khung hình"),
    "demo_day1.mp4": ("trung bình", "nhiều xe hiện diện nhưng còn khoảng trống giữa các nhóm"),
    "demo_day2.mp4": ("thoáng", "ít phương tiện đồng thời trong khung hình đại diện"),
    "demo_day3.mp4": ("thoáng", "mật độ thấp trong khung hình đại diện; độ phân giải 1080p"),
    "demo_evening1.mp4": ("trung bình", "nhiều xe rải đều trong khung hình đại diện"),
    "demo_evening2.mp4": ("trung bình", "nhiều phương tiện đồng thời trong khung hình đại diện"),
    "demo_lowlight1.mp4": ("thoáng", "ít phương tiện trong khung hình đại diện, điều kiện thiếu sáng"),
    "demo_lowlight2.mp4": ("trung bình", "nhiều phương tiện rải đều, điều kiện thiếu sáng"),
    "demo_small_road.mp4": ("thoáng", "đường nhỏ với ít phương tiện trong khung hình đại diện"),
}
TRAFFIC_CASES = (
    ("YOLO11n+PP-OCRv5", "yolo", "ppocr"),
    ("D-FINE-N+PP-OCRv5", "dfine", "ppocr"),
    ("YOLO11n+LPRNet", "yolo", "lprnet"),
    ("D-FINE-N+LPRNet", "dfine", "lprnet"),
)
FULLFRAME_CASES = (
    ("traffic_fullframe M2 YOLO11n+PP-OCRv5", "ppocr"),
    ("traffic_fullframe M2 YOLO11n+LPRNet", "lprnet"),
)


def _stats(samples: Sequence[float]) -> dict[str, float]:
    values = np.asarray(samples, dtype=np.float64)
    if not values.size:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    return {"mean": float(values.mean()), "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95))}


def _device_name() -> str:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=10,
        )
        return result.stdout.splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError) as exc:  # pragma: no cover - diagnostic fallback
        return f"unavailable ({exc})"


def _sync_cuda() -> None:
    # ONNX Runtime's session.run returns host outputs synchronously. Also call
    # the CUDA runtime barrier explicitly so timing boundaries include queued
    # CUDA work without importing torch (which can interfere with ORT DLL load).
    global _CUDA_RUNTIME
    if _CUDA_RUNTIME is None:
        site = Path(sysconfig.get_path("purelib"))
        candidates = (
            site / "nvidia" / "cuda_runtime" / "bin" / "cudart64_12.dll",
            site / "torch" / "lib" / "cudart64_12.dll",
        )
        dll_path = next((item for item in candidates if item.is_file()), None)
        if dll_path is None:
            raise RuntimeError("Không tìm thấy cudart64_12.dll để đồng bộ CUDA")
        _CUDA_RUNTIME = ctypes.WinDLL(str(dll_path))
        _CUDA_RUNTIME.cudaDeviceSynchronize.restype = ctypes.c_int
        _CUDA_RUNTIME.cudaDeviceSynchronize.argtypes = []
    status = int(_CUDA_RUNTIME.cudaDeviceSynchronize())
    if status != 0:
        raise RuntimeError(f"cudaDeviceSynchronize failed with status={status}")


_CUDA_RUNTIME: Any = None


def _video_inventory(samples_dir: Path) -> list[dict[str, Any]]:
    videos = []
    for path in sorted(samples_dir.glob("*")):
        if path.suffix.lower() not in {".mp4", ".mov", ".mkv", ".avi", ".m4v"}:
            continue
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            continue
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        density, rationale = VIDEO_DENSITY.get(path.name, ("chưa phân loại", "chưa rà soát định tính"))
        videos.append({"path": str(path.relative_to(ROOT)), "name": path.name,
                       "resolution": f"{width}x{height}", "width": width, "height": height,
                       "fps_original": fps, "frame_count": count,
                       "duration_sec": count / fps if fps > 0 else None,
                       "density_qualitative": density, "density_basis": rationale})
    return videos


def _iter_video_window(path: Path, start_frame: int, frame_count: int, fps: float):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Could not open video: {path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))
        for index in range(int(start_frame), int(start_frame) + int(frame_count)):
            ok, frame = cap.read()
            if not ok:
                break
            yield frame, index / max(float(fps), 1.0)
    finally:
        cap.release()


def _runtime_variants(weights_dir: Path, rules_path: Path) -> list[dict[str, Any]]:
    from edge_alpr.config import load_config
    from edge_alpr.model_paths import apply_dfine_runtime_overrides

    loaded = load_config(resolve_repo_path("configs/config.yaml"), rules_path)
    variants: list[dict[str, Any]] = []
    for name, mode, m1_arch, m3_arch in [
        *((name, "traffic", m1, m3) for name, m1, m3 in TRAFFIC_CASES),
        *((name, "traffic_fullframe", "yolo", m3) for name, m3 in FULLFRAME_CASES),
    ]:
        cfg = deepcopy(loaded.inference)
        cfg["app"]["mode"] = mode
        cfg["runtime"]["provider"] = "cuda"
        cfg["m1"]["arch"] = m1_arch
        cfg["m1"]["model_path"] = str(default_model_weight(weights_dir, "m1", m1_arch))
        cfg["m2"]["model_path"] = str(default_model_weight(weights_dir, "m2", "yolo"))
        cfg["m3"]["arch"] = m3_arch
        cfg["m3"]["model_path"] = str(default_model_weight(weights_dir, "m3", m3_arch))
        if mode == "traffic_fullframe":
            # Full-frame is M2+M3; M1 is not instantiated.
            cfg["fullframe"]["scan_interval"] = 1
        elif m1_arch == "dfine":
            apply_dfine_runtime_overrides(cfg, score_floor=float(cfg["m1"].get("score_floor", 0.35)))
        variants.append({"name": name, "mode": mode, "m1_arch": m1_arch,
                         "m3_arch": m3_arch, "inference": cfg,
                         "plate_rules": deepcopy(loaded.plate_rules)})
    return variants


def _model_provider(model: Any) -> tuple[str, list[str]]:
    session = getattr(getattr(model, "backend", None), "session", None)
    getter = getattr(session, "get_providers", None)
    providers = list(getter()) if callable(getter) else []
    return (providers[0] if providers else "unknown"), providers


def _as_box(value: Any) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (4,) or not np.isfinite(array).all():
        return None
    return tuple(float(x) for x in array)


def _track_to_demo_record(track: Any) -> Any:
    from demo.engine import DemoVehicleRecord

    return DemoVehicleRecord(
        track_id=int(track.track_id), vehicle_class=str(track.vehicle_class),
        class_conf=float(track.class_conf), plate_expected=bool(track.plate_expected),
        plate_text=track.plate_text, plate_display=track.plate_display,
        plate_layout=track.plate_layout, is_locked=bool(track.is_locked),
        votes=int(track.votes), vote_score=float(track.vote_score),
        vehicle_box_xyxy=_as_box(track.vehicle_box_xyxy),
        plate_box_xyxy=_as_box(track.plate_box_xyxy), vehicle_crop_bgr=None,
        plate_crop_bgr=None, raw_text=track.raw_text,
        observed_plate_box_xyxy=_as_box(track.observed_plate_box_xyxy),
        snapshot_score=track.snapshot_score,
        provisional_ready=bool(track.provisional_ready),
        provisional_score=float(track.provisional_score),
    )


def _gate_names(voter: Any, tid: int, vehicle_class: str) -> list[str]:
    state = voter._tracks.get(tid)
    if state is None or not state.candidates:
        return []
    ranked = sorted(state.candidates.values(), key=lambda c: (-c.total_weight, -c.votes, c.text))
    top = ranked[0]
    second_weight = ranked[1].total_weight if len(ranked) > 1 else 0.0
    margin = second_weight <= 0.0 or top.total_weight >= voter._cfg_float("lock_margin_ratio", 1.5) * second_weight
    standard = (top.votes >= voter._cfg_int("lock_min_votes", 3)
                and top.avg_conf_mean >= voter._cfg_float("lock_avg_mean_thresh", 0.85)
                and top.avg_conf_min >= voter._cfg_float("lock_avg_min_thresh", 0.70) and margin)
    strong = (vehicle_class == "motorcycle"
              and top.strong_votes >= voter._cfg_int("motorcycle_lock_min_votes", 2) and margin)
    consensus = (top.votes >= voter._cfg_int("consensus_min_votes", 8)
                 and top.avg_conf_mean >= voter._cfg_float("consensus_avg_mean_thresh", 0.78)
                 and top.avg_conf_min >= voter._cfg_float("consensus_avg_min_thresh", 0.55)
                 and top.total_weight >= voter._cfg_float("consensus_margin_ratio", 1.8) * second_weight)
    names = []
    if standard:
        names.append("standard_ready")
    if strong:
        names.append("strong_moto_ready")
    if consensus:
        names.append("consensus_ready")
    return names


def _run_case(
    variant: dict[str, Any], clip: dict[str, Any], *, weights_dir: Path,
    warmup: int, frames: int, telemetry: bool,
) -> dict[str, Any]:
    from edge_alpr.pipeline import create_pipeline

    pipeline = create_pipeline(variant["inference"], variant["plate_rules"],
                               weights_dir=weights_dir, enable_worker=False)
    try:
        models = {name: getattr(pipeline, attr, None) for name, attr in
                  (("m1", "vehicle_detector"), ("m2", "plate_detector"), ("m3", "plate_recognizer"))}
        providers = {name: _model_provider(model) for name, model in models.items() if model is not None}
        for model in models.values():
            session = getattr(getattr(model, "backend", None), "session", None)
            disable_fallback = getattr(session, "disable_fallback", None)
            if callable(disable_fallback):
                # A CUDA EP error must abort the run, never produce CPU timings.
                disable_fallback()
        if any(provider != "CUDAExecutionProvider" for provider, _ in providers.values()):
            raise RuntimeError(f"CUDA provider was not first for {variant['name']}: {providers}")
        if not any("CUDAExecutionProvider" in all_providers for _, all_providers in providers.values()):
            raise RuntimeError(f"No CUDAExecutionProvider attached to models: {providers}")

        latencies: list[float] = []
        stages: dict[str, list[float]] = {}
        track_ids: set[int] = set()
        voted_tracks: set[int] = set()
        branch_tracks = {name: set() for name in ("standard_ready", "strong_moto_ready", "consensus_ready")}
        branch_exclusive = {name: set() for name in branch_tracks}
        provisional_ready_tracks: set[int] = set()
        provisional_flushed_tracks: set[int] = set()
        locked_texts: set[str] = set()
        capture_history = None
        capture_scope = ("multiclip", variant["name"], clip["name"])
        if telemetry:
            from demo.captures import CaptureHistory

            capture_history = CaptureHistory(Path(tempfile.gettempdir()) / f"edge_alpr_bench_{time.time_ns()}")
            voter = pipeline.voter
            original_update = voter._update_status

            def traced_update(tid: int, obs: Any, ts: float, vehicle_class: str | None):
                status = original_update(tid, obs, ts, vehicle_class)
                if status.accepted and status.votes > 0:
                    voted_tracks.add(int(tid))
                if status.just_locked:
                    names = _gate_names(voter, int(tid), str(vehicle_class or ""))
                    for name in names:
                        branch_tracks[name].add(int(tid))
                    if names:
                        branch_exclusive[names[0]].add(int(tid))
                return status

            voter._update_status = traced_update
            original_enqueue = capture_history._enqueue_pending_capture

            def traced_enqueue(scope: Any, tid: int, pending: Any, ts: float) -> bool:
                duplicate = pending.plate in capture_history._by_plate or tid in capture_history._seen
                success = original_enqueue(scope, tid, pending, ts)
                if success and not duplicate:
                    provisional_flushed_tracks.add(int(tid))
                return success

            capture_history._enqueue_pending_capture = traced_enqueue

        video_path = resolve_repo_path(clip["path"])
        n_total = warmup + frames
        available = max(0, int(clip["frame_count"]))
        target = min(n_total, available)
        start_frame = max(0, (available - target) // 2)
        frame_count = 0
        last_timestamp = 0.0
        for index, (frame, timestamp) in enumerate(
            _iter_video_window(video_path, start_frame, target, clip["fps_original"])
        ):
            last_timestamp = timestamp
            _sync_cuda()
            started = time.perf_counter()
            result = pipeline.process_frame(frame, timestamp, sync=True)
            _sync_cuda()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            frame_count += 1
            if index >= warmup:
                latencies.append(elapsed_ms)
                for stage, value in (result.timing_ms or {}).items():
                    if isinstance(value, (int, float)) and math.isfinite(float(value)):
                        stages.setdefault(str(stage), []).append(float(value))
            elif index + 1 == warmup:
                stages.clear()

            tracks = list(result.tracks)
            for track in tracks:
                tid = int(track.track_id)
                track_ids.add(tid)
                if track.is_locked and track.plate_text:
                    locked_texts.add(str(track.plate_text))
                if bool(getattr(track, "provisional_ready", False)):
                    provisional_ready_tracks.add(tid)
            if capture_history is not None:
                from demo.engine import DemoFrameOutput

                output = DemoFrameOutput(
                    mode="traffic", frame_idx=int(result.frame_idx), timestamp_sec=float(timestamp),
                    fps=float(result.fps), timing_ms=dict(result.timing_ms),
                    annotated_bgr=frame, vehicles=[_track_to_demo_record(track) for track in tracks],
                    blur_plates_active=False, summary_counts={},
                )
                capture_history.observe(capture_scope, frame, output)

        measured_frames = len(latencies)
        if capture_history is not None and target > warmup:
            from demo.engine import DemoFrameOutput

            terminal = DemoFrameOutput(
                mode="traffic", frame_idx=target + 1, timestamp_sec=last_timestamp + 0.61,
                fps=0.0, timing_ms={}, annotated_bgr=np.zeros((1, 1, 3), dtype=np.uint8),
                vehicles=[], blur_plates_active=False, summary_counts={},
            )
            capture_history.observe(capture_scope, terminal.annotated_bgr, terminal)
            capture_history._jobs.join()
        track_count = len(track_ids)
        return {
            "configuration": variant["name"], "mode": variant["mode"],
            "m1_arch": variant["m1_arch"], "m3_arch": variant["m3_arch"],
            "clip": clip["name"], "resolution": clip["resolution"], "fps_original": clip["fps_original"],
            "density_qualitative": clip["density_qualitative"],
            "provider": "CUDAExecutionProvider", "model_providers": {
                name: {"selected": provider, "available": all_providers}
                for name, (provider, all_providers) in providers.items()
            },
            "warmup_requested": warmup, "warmup_actual": min(warmup, frame_count),
            "measured_frames": measured_frames, "frames_processed": frame_count,
            "window_start_frame": start_frame,
            "window_end_frame_exclusive": start_frame + frame_count,
            "window_start_sec": start_frame / max(float(clip["fps_original"]), 1.0),
            "fps_pipeline": measured_frames / (sum(latencies) / 1000.0) if latencies else 0.0,
            "latency_total_ms": _stats(latencies),
            "stage_latency_ms": {name: _stats(values) for name, values in stages.items()},
            "operational_telemetry": ({
                "total_track_ids_observed": track_count,
                "tracks_with_at_least_one_valid_vote": len(voted_tracks),
                "locked_tracks": len({tid for branch in branch_tracks.values() for tid in branch}),
                "lock_branches_non_exclusive": {name: len(ids) for name, ids in branch_tracks.items()},
                "lock_branches_exclusive_standard_then_strong_moto_then_consensus": {
                    name: len(ids) for name, ids in branch_exclusive.items()
                },
                "tracks_provisional_ready_observed": len(provisional_ready_tracks),
                "tracks_saved_by_flush_on_exit": len(provisional_flushed_tracks),
                "unique_locked_plate_texts_observed": len(locked_texts),
                "interpretation": "Operational lock/provisional telemetry only. These videos have no per-track ALPR ground truth; do not interpret these counts as end-to-end precision or recall.",
            } if telemetry else None),
        }
    finally:
        shutdown = getattr(pipeline, "shutdown", None)
        if callable(shutdown):
            shutdown()
        if capture_history is not None:
            capture_history.close()
            capture_history._jobs.join()
            import shutil

            shutil.rmtree(capture_history.directory, ignore_errors=True)


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("onnxruntime chưa cung cấp CUDAExecutionProvider")
    device = _device_name()
    if "4060" not in device:
        raise RuntimeError(f"Benchmark yêu cầu RTX 4060, thiết bị hiện tại là {device!r}")

    samples_dir = resolve_repo_path(args.samples_dir)
    inventory = _video_inventory(samples_dir)
    selected_names = args.clips or ["demo_crowded.mp4", "demo_day1.mp4", "demo_day3.mp4"]
    inventory_by_name = {item["name"]: item for item in inventory}
    missing = [name for name in selected_names if name not in inventory_by_name]
    if missing:
        raise FileNotFoundError(f"Missing selected sample videos: {missing}")
    clips = [inventory_by_name[name] for name in selected_names]
    weights_dir = resolve_repo_path(args.weights_dir)
    rules_path = resolve_repo_path(args.rules)
    variants = _runtime_variants(weights_dir, rules_path)
    rows = []
    for clip in clips:
        for variant in variants:
            # The four cascade comparisons focus on moderate/crowded scenes. The
            # full-frame pair also covers the 1080p sparse clip/resolution.
            include = (
                variant["mode"] == "traffic" and clip["density_qualitative"] in {"trung bình", "đông đúc"}
            ) or (
                variant["name"] == "YOLO11n+PP-OCRv5" and variant["mode"] == "traffic"
            ) or variant["mode"] == "traffic_fullframe"
            if not include:
                continue
            telemetry = variant["name"] == "YOLO11n+PP-OCRv5" and variant["mode"] == "traffic"
            print(f"Running {variant['name']} | {clip['name']} | CUDA | warmup={args.warmup}, frames={args.frames}", flush=True)
            row = _run_case(variant, clip, weights_dir=weights_dir, warmup=args.warmup,
                            frames=args.frames, telemetry=telemetry)
            rows.append(row)
            print(f"  {row['measured_frames']} measured; {row['fps_pipeline']:.2f} FPS; "
                  f"p50={row['latency_total_ms']['p50']:.2f} ms, p95={row['latency_total_ms']['p95']:.2f} ms", flush=True)

    return {
        "schema_version": 1, "generated_at": utc_now(),
        "benchmark": "VN-EdgeAlpr v5.2 multi-clip operational benchmark",
        "hardware": {"gpu": device, "provider": "CUDAExecutionProvider",
                     "onnxruntime_version": ort.__version__, "cuda_sync": "cudart64_12.cudaDeviceSynchronize"},
        "protocol": {"warmup_frames": args.warmup, "measured_frames_requested": args.frames,
                     "cuda_synchronize_before_and_after_each_frame": True,
                     "window_selection": "center window per clip; warmup first, then up to 150 measured frames",
                     "timing": "synchronous pipeline.process_frame wall latency; CUDA provider validated as first provider for every instantiated model",
                     "density_labels": "qualitative manual labels from representative frames, not ground truth",
                     "telemetry_caveat": "Operational lock/provisional telemetry only. No per-track ALPR ground truth is available; not precision/recall."},
        "selected_clips": clips, "sample_video_inventory": inventory,
        "results": rows,
    }


def _write_csv(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ("configuration", "mode", "clip", "resolution", "density_qualitative", "provider",
               "measured_frames", "fps_pipeline", "latency_mean_ms", "latency_p50_ms", "latency_p95_ms",
               "stage_latency_ms", "operational_telemetry")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in payload["results"]:
            writer.writerow({
                "configuration": row["configuration"], "mode": row["mode"], "clip": row["clip"],
                "resolution": row["resolution"], "density_qualitative": row["density_qualitative"],
                "provider": row["provider"], "measured_frames": row["measured_frames"],
                "fps_pipeline": row["fps_pipeline"],
                "latency_mean_ms": row["latency_total_ms"]["mean"],
                "latency_p50_ms": row["latency_total_ms"]["p50"],
                "latency_p95_ms": row["latency_total_ms"]["p95"],
                "stage_latency_ms": json.dumps(row["stage_latency_ms"], ensure_ascii=False),
                "operational_telemetry": json.dumps(row["operational_telemetry"], ensure_ascii=False),
            })


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, default=Path("samples"))
    parser.add_argument("--clips", nargs="+", help="Selected sample clip basenames; defaults to crowded, day1, day3")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--rules", type=Path, default=Path("configs/plate_rules.yaml"))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--json-out", type=Path, default=Path("report/benchmarks/multiclip_cuda_rtx4060.json"))
    parser.add_argument("--csv-out", type=Path, default=Path("report/tables/multiclip_cuda_rtx4060.csv"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.warmup < 0 or args.frames < 1:
        raise SystemExit("--warmup must be >= 0 and --frames >= 1")
    try:
        payload = benchmark(args)
        json_path = resolve_repo_path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        csv_path = resolve_repo_path(args.csv_out)
        _write_csv(csv_path, payload)
    except Exception as exc:
        print(f"benchmark_multiclip: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {resolve_repo_path(args.json_out)}")
    print(f"Wrote {resolve_repo_path(args.csv_out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
