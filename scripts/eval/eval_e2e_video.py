"""Evaluate final voted ALPR results on videos using the deployed TrafficPipeline."""

from __future__ import annotations

import argparse
from copy import deepcopy
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scripts.eval.common import normalize_plate_key, default_model_weight, resolve_repo_path, utc_now, write_json

MATRIX_CONFIGS = {
    "YOLO11n+PP-OCRv5": Path("configs/config.yaml"),
    "D-FINE-N+PP-OCRv5": Path("configs/experiments/exp_dfine_ppocr.yaml"),
    "YOLO11n+LPRNet": Path("configs/experiments/exp_yolo_lprnet.yaml"),
    "D-FINE-N+LPRNet": Path("configs/experiments/exp_dfine_lprnet.yaml"),
}
MODEL_NAMES = {
    ("yolo", "ppocr"): "YOLO11n+PP-OCRv5",
    ("dfine", "ppocr"): "D-FINE-N+PP-OCRv5",
    ("yolo", "lprnet"): "YOLO11n+LPRNet",
    ("dfine", "lprnet"): "D-FINE-N+LPRNet",
}


def compute_final_plate_metrics(expected: Sequence[dict[str, Any]], predicted: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Match unique final voted plate texts and score plate and vehicle-class metrics."""
    expected_rows = [{**row, "_plate": normalize_plate_key(row.get("plate"))} for row in expected]
    predicted_rows = [{**row, "_plate": normalize_plate_key(row.get("plate"))} for row in predicted]
    used: set[int] = set()
    matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for prediction in predicted_rows:
        target = next((index for index, truth in enumerate(expected_rows)
                       if index not in used and truth["_plate"] == prediction["_plate"] and truth["_plate"]), None)
        if target is not None:
            used.add(target)
            matches.append((expected_rows[target], prediction))
    tp, fp, fn = len(matches), len(predicted_rows) - len(matches), len(expected_rows) - len(matches)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    class_pairs = [(truth.get("vehicle_class"), pred.get("vehicle_class")) for truth, pred in matches
                   if truth.get("vehicle_class") is not None and pred.get("vehicle_class") is not None]
    return {
        "final_voted_plate_precision": precision,
        "final_voted_plate_recall": recall,
        "final_voted_plate_f1": f1,
        "plate_exact_match_rate": tp / len(expected_rows) if expected_rows else 0.0,
        "vehicle_class_accuracy": float(np.mean([actual == guess for actual, guess in class_pairs])) if class_pairs else None,
        "vehicle_class_samples": len(class_pairs),
        "expected_plate_count": len(expected_rows),
        "predicted_locked_plate_count": len(predicted_rows),
        "exact_matches": tp,
        "false_positive_plates": fp,
        "missed_plates": fn,
    }


def _field(item: Any, name: str, default: Any = None) -> Any:
    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)


def _matrix_variants(config_path: Path | None, weights_dir: Path, rules_path: Path) -> list[dict[str, Any]]:
    from edge_alpr.config import load_config
    from edge_alpr.model_paths import apply_dfine_runtime_overrides

    base_config = config_path or Path("configs/config.yaml")
    base = load_config(resolve_repo_path(base_config), resolve_repo_path(rules_path))
    variants = []
    for (m1_arch, m3_arch), name in MODEL_NAMES.items():
        expected_path = resolve_repo_path(MATRIX_CONFIGS[name])
        if expected_path.is_file():
            loaded = load_config(expected_path, resolve_repo_path(rules_path))
            cfg, rules = deepcopy(loaded.inference), deepcopy(loaded.plate_rules)
            source = str(expected_path)
        else:
            cfg, rules = deepcopy(base.inference), deepcopy(base.plate_rules)
            source = "generated from default config (experiment YAML missing)"
        cfg["m1"]["arch"] = m1_arch
        cfg["m3"]["arch"] = m3_arch
        cfg["m1"]["model_path"] = str(default_model_weight(weights_dir, "m1", m1_arch))
        cfg["m3"]["model_path"] = str(default_model_weight(weights_dir, "m3", m3_arch))
        cfg.setdefault("app", {})["mode"] = "traffic"
        if m1_arch == "dfine":
            apply_dfine_runtime_overrides(cfg, score_floor=float(cfg["m1"].get("score_floor", 0.35)))
            source += "; shared D-FINE runtime overrides"
        variants.append({"name": name, "config_source": source, "inference": cfg, "plate_rules": rules})
    return variants


def _single_variant(
    config_path: Path,
    weights_dir: Path,
    rules_path: Path,
    *,
    force_traffic: bool = False,
) -> list[dict[str, Any]]:
    from edge_alpr.config import load_config

    loaded = load_config(resolve_repo_path(config_path), resolve_repo_path(rules_path))
    cfg = deepcopy(loaded.inference)
    cfg.setdefault("app", {}).setdefault("mode", "traffic")
    if force_traffic:
        cfg["app"]["mode"] = "traffic"
    return [{"name": config_path.stem, "config_source": str(config_path),
             "inference": cfg, "plate_rules": deepcopy(loaded.plate_rules)}]


def create_runtime_pipeline(cfg: dict[str, Any], rules: dict[str, Any], weights_dir: Path, provider: str) -> Any:
    """Create the production pipeline with synchronous worker execution for repeatable evaluation."""
    from edge_alpr.pipeline import create_pipeline

    cfg["runtime"]["provider"] = provider
    return create_pipeline(cfg, rules, weights_dir=weights_dir, enable_worker=False)


def iter_video_frames(
    video_path: str | Path,
    *,
    max_frames: int | None = None,
    synthetic_frames: int = 0,
    resolution: tuple[int, int] = (1280, 720),
) -> Iterable[tuple[np.ndarray, float]]:
    """Yield source frames or deterministic synthetic frames for fast smoke tests."""
    if synthetic_frames > 0:
        width, height = resolution
        for index in range(synthetic_frames if max_frames is None else min(synthetic_frames, max_frames)):
            frame = np.full((height, width, 3), 110 + index % 20, dtype=np.uint8)
            yield frame, index / 30.0
        return
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(fps) or fps <= 0.0:
        fps = 30.0
    index = 0
    try:
        while max_frames is None or index < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame, index / fps
            index += 1
    finally:
        capture.release()
    if index == 0:
        raise ValueError(f"Video contains no readable frames: {video_path}")


def _load_video_manifest(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    videos = payload.get("videos") if isinstance(payload, dict) else payload
    if not isinstance(videos, list) or not videos:
        raise ValueError("Ground-truth JSON must be a non-empty list or {videos: [...]} object")
    for index, item in enumerate(videos):
        if not isinstance(item, dict) or "video_path" not in item or not isinstance(item.get("expected_plates", []), list):
            raise ValueError(f"Invalid video ground-truth entry at index {index}")
    return videos


def _evaluate_video(
    video: dict[str, Any], variant: dict[str, Any], *, weights_dir: Path, provider: str,
    max_frames: int | None, synthetic_frames: int, resolution: tuple[int, int],
    pipeline_factory: Any,
) -> dict[str, Any]:
    pipeline = pipeline_factory(variant["inference"], variant["plate_rules"], weights_dir, provider)
    predicted_by_track: dict[int, dict[str, Any]] = {}
    track_ids: set[int] = set()
    frame_latencies: list[float] = []
    stage_samples: dict[str, list[float]] = {}
    frame_count = 0
    wall_elapsed = 0.0
    try:
        process_parameters = inspect.signature(pipeline.process_frame).parameters
        process_supports_sync = "sync" in process_parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in process_parameters.values()
        )
        loop_started = time.perf_counter()
        for frame, timestamp in iter_video_frames(
            video["video_path"], max_frames=max_frames, synthetic_frames=synthetic_frames, resolution=resolution,
        ):
            started = time.perf_counter()
            if process_supports_sync:
                result = pipeline.process_frame(frame, timestamp, sync=True)
            else:
                result = pipeline.process_frame(frame, timestamp)
            frame_latencies.append((time.perf_counter() - started) * 1000.0)
            frame_count += 1
            for track in (_field(result, "tracks", []) or []):
                track_id = int(_field(track, "track_id", -1))
                if track_id >= 0:
                    track_ids.add(track_id)
                    plate = _field(track, "plate_text")
                    locked = bool(_field(track, "is_locked", False))
                    if locked and plate:
                        predicted_by_track[track_id] = {
                            "plate": plate,
                            "vehicle_class": _field(track, "vehicle_class"),
                            "track_id": track_id,
                        }
            timing = _field(result, "timing_ms", {}) or {}
            for stage, value in timing.items():
                if isinstance(value, (int, float)) and np.isfinite(value):
                    stage_samples.setdefault(str(stage), []).append(float(value))
        wall_elapsed = time.perf_counter() - loop_started
    finally:
        shutdown = getattr(pipeline, "shutdown", None)
        if callable(shutdown):
            shutdown()
    expected = video.get("expected_plates", [])
    plate_metrics = compute_final_plate_metrics(expected, list(predicted_by_track.values()))
    expected_count = video.get("expected_count")
    count_error = abs(len(track_ids) - int(expected_count)) if expected_count is not None else None
    return {
        "video_path": str(video["video_path"]),
        "frame_count": frame_count,
        "track_count": len(track_ids),
        "count_abs_error": count_error,
        **plate_metrics,
        "fps": frame_count / (sum(frame_latencies) / 1000.0) if frame_latencies and sum(frame_latencies) > 0 else 0.0,
        "wall_fps": frame_count / wall_elapsed if wall_elapsed > 0.0 else 0.0,
        "frame_latency_ms": _latency_stats(frame_latencies),
        "stage_latency_ms": {stage: _latency_stats(values) for stage, values in stage_samples.items()},
        "wall_elapsed_sec": wall_elapsed,
        "_frame_latency_values_ms": frame_latencies,
        "_stage_latency_values_ms": stage_samples,
    }


def _latency_stats(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
    return {"p50": float(np.percentile(array, 50)), "p95": float(np.percentile(array, 95)), "mean": float(array.mean())}


def run_evaluation(args: argparse.Namespace, *, pipeline_factory: Any | None = None) -> dict[str, Any]:
    if pipeline_factory is None:
        pipeline_factory = create_runtime_pipeline
    gt_path = resolve_repo_path(args.gt_json)
    videos = _load_video_manifest(gt_path)
    for video in videos:
        source = Path(str(video["video_path"])).expanduser()
        if not source.is_absolute():
            manifest_candidate = (gt_path.parent / source).resolve()
            source = manifest_candidate if manifest_candidate.exists() else resolve_repo_path(source)
        video["video_path"] = str(source)
    weights_dir = resolve_repo_path(args.weights_dir)
    rules_path = resolve_repo_path(args.rules)
    variants = (_matrix_variants(args.config, weights_dir, rules_path) if args.matrix
                else _single_variant(args.config, weights_dir, rules_path, force_traffic=True))
    width, height = _parse_resolution(args.resolution)
    results = []
    for variant in variants:
        per_video = [
            _evaluate_video(
                video, variant, weights_dir=weights_dir, provider=args.provider,
                max_frames=args.max_frames, synthetic_frames=args.synthetic_frames,
                resolution=(width, height), pipeline_factory=pipeline_factory,
            )
            for video in videos
        ]
        expected_total = sum(row["expected_plate_count"] for row in per_video)
        prediction_total = sum(row["predicted_locked_plate_count"] for row in per_video)
        tp = sum(row["exact_matches"] for row in per_video)
        precision = tp / prediction_total if prediction_total else 0.0
        recall = tp / expected_total if expected_total else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        frame_values = [sample for row in per_video for sample in row.pop("_frame_latency_values_ms")]
        stage_values: dict[str, list[float]] = {}
        for row in per_video:
            for stage, samples in row.pop("_stage_latency_values_ms").items():
                stage_values.setdefault(stage, []).extend(samples)
        elapsed_total = sum(float(row.pop("wall_elapsed_sec")) for row in per_video)
        frame_total = sum(int(row["frame_count"]) for row in per_video)
        frame_elapsed_ms = sum(frame_values)
        count_errors = [row["count_abs_error"] for row in per_video if row["count_abs_error"] is not None]
        results.append({
            "configuration": variant["name"], "config_source": variant["config_source"],
            "arch": {"m1": variant["inference"]["m1"].get("arch"), "m3": variant["inference"]["m3"].get("arch")},
            "video_count": len(videos), "videos": per_video,
            "final_voted_plate_precision": precision, "final_voted_plate_recall": recall,
            "final_voted_plate_f1": f1,
            "plate_exact_match_rate": tp / expected_total if expected_total else 0.0,
            "vehicle_class_accuracy": _weighted_optional_accuracy(per_video, "vehicle_class_accuracy", "vehicle_class_samples"),
            "track_count": sum(row["track_count"] for row in per_video),
            "count_abs_error": sum(count_errors) if count_errors else None,
            "fps": frame_total / (frame_elapsed_ms / 1000.0) if frame_elapsed_ms > 0.0 else 0.0,
            "wall_fps": frame_total / elapsed_total if elapsed_total > 0.0 else 0.0,
            "frame_latency_ms": _latency_stats(frame_values),
            "stage_latency_ms": {stage: _latency_stats(values) for stage, values in stage_values.items()},
        })
    return {
        "schema_version": 1, "generated_at": utc_now(), "provider": args.provider,
        "ground_truth": str(resolve_repo_path(args.gt_json)), "matrix": bool(args.matrix),
        "results": results,
    }


def _weighted_optional_accuracy(rows: Sequence[dict[str, Any]], metric: str, count_key: str) -> float | None:
    total = sum(int(row.get(count_key, 0)) for row in rows)
    if total == 0:
        return None
    return float(sum(float(row.get(metric) or 0.0) * int(row.get(count_key, 0)) for row in rows) / total)


def _parse_resolution(value: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in value.lower().split("x", 1))
    except (ValueError, TypeError) as exc:
        raise ValueError("--resolution must be WIDTHxHEIGHT") from exc
    if width < 1 or height < 1:
        raise ValueError("--resolution dimensions must be positive")
    return width, height


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--config", type=Path, help="Single traffic inference config")
    target.add_argument("--matrix", action="store_true", help="Run the four M1×M3 experiment combinations")
    parser.add_argument("--gt-json", type=Path, required=True, help="JSON with videos and expected_plates")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--rules", type=Path, default=Path("configs/plate_rules.yaml"))
    parser.add_argument("--provider", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--synthetic-frames", type=int, default=0, help="Use deterministic synthetic frames for stub runs")
    parser.add_argument("--resolution", default="1280x720")
    parser.add_argument("--json-out", type=Path, default=Path("report/pipeline/e2e_video.json"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_frames is not None and args.max_frames < 1:
        raise SystemExit("--max-frames must be >= 1")
    if args.synthetic_frames < 0:
        raise SystemExit("--synthetic-frames must be >= 0")
    try:
        payload = run_evaluation(args)
        write_json(resolve_repo_path(args.json_out), payload)
    except Exception as exc:
        print(f"eval_e2e_video: {exc}", file=sys.stderr)
        return 2
    print(f"Evaluated {len(payload['results'])} configurations on {len(_load_video_manifest(resolve_repo_path(args.gt_json)))} videos; wrote {resolve_repo_path(args.json_out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
