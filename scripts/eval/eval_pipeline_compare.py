"""Compare cascade and tiled ALPR with synchronous, sequential source processing."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time
from time import monotonic
from typing import Any, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from scripts.eval.common import resolve_repo_path, utc_now, write_json
from scripts.eval.eval_e2e_video import iter_video_frames
from scripts.eval.eval_models import IMAGE_SUFFIXES
from edge_alpr.config import load_config
from edge_alpr.pipeline import create_pipeline
from edge_alpr.plate.rules import normalize_plate_text, validate_vn_plate_result
from edge_alpr.types import VEHICLE_CLASSES

MODES = ("traffic", "traffic_fullframe")


def _modes(value: str) -> list[str]:
    modes = [item.strip() for item in value.split(",")]
    if not modes or any(mode not in MODES for mode in modes) or len(set(modes)) != len(modes):
        raise argparse.ArgumentTypeError("--modes must select traffic,traffic_fullframe without duplicates")
    return modes


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", type=_modes, default=list(MODES), help="Comma-separated traffic,traffic_fullframe")
    parser.add_argument("--source", type=Path, required=True, help="Video, image, or image directory")
    parser.add_argument("--manifest", type=Path, help="TSV image_path<TAB>plate1,plate2; paths relative to TSV")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--rules", type=Path, default=Path("configs/plate_rules.yaml"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--provider", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--view-mode", choices=("front", "rear", "both"), help="Camera orientation for motorcycle dispatch")
    parser.add_argument("--m1-model", type=Path)
    parser.add_argument("--m3-model", type=Path)
    parser.add_argument("--max-frames", type=_positive_int)
    parser.add_argument("--scan-interval", type=_positive_int)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--md-out", type=Path)
    return parser


def _read_manifest(path: Path) -> dict[Path, set[str]]:
    records = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 2 or not fields[0].strip():
            raise ValueError(f"Expected image_path<TAB>plate1,plate2 at {path}:{line_no}")
        image = Path(fields[0].strip()).expanduser()
        image = (path.parent / image).resolve()
        if image in records:
            raise ValueError(f"Duplicate manifest image at {path}:{line_no}")
        plates = {normalize_plate_text(text) for text in fields[1].split(",") if text.strip()}
        if "" in plates:
            raise ValueError(f"Empty normalized plate at {path}:{line_no}")
        records[image] = plates  # Empty second column explicitly labels an image with no plates.
    if not records:
        raise ValueError(f"No ground-truth records in {path}")
    return records


def _images(source: Path, limit: int | None) -> list[Path] | None:
    if not source.exists():
        raise FileNotFoundError(f"Source not found: {source}")
    if source.is_dir():
        images = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            raise ValueError(f"No images in {source}")
        return images[:limit]
    return [source] if source.suffix.lower() in IMAGE_SUFFIXES else None


def _frames(source: Path, images: list[Path] | None, limit: int | None):
    if images is None:
        for frame, timestamp in iter_video_frames(source, max_frames=limit):
            yield str(source), frame, timestamp
    else:
        for path in images:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Could not decode image {path}")
            yield str(path), frame, 0.0


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
    return {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)),
            "mean": float(np.mean(values))}


def _evaluate_mode(
    args: argparse.Namespace, mode: str, cfg: dict[str, Any], rules: dict[str, Any],
    source: Path, images: list[Path] | None, ground_truth: dict[Path, set[str]] | None,
) -> dict[str, Any]:
    config = deepcopy(cfg)
    config["app"]["mode"] = mode
    pipeline = create_pipeline(
        config, deepcopy(rules), weights_dir=resolve_repo_path(args.weights_dir), enable_worker=False,
        m1_model_path=resolve_repo_path(args.m1_model) if args.m1_model else None,
        m3_model_path=resolve_repo_path(args.m3_model) if args.m3_model else None,
    )
    samples: dict[str, list[float]] = {"total": [], "m1": [], "reader": []}
    locks: dict[tuple[str, int], tuple[str, str]] = {}
    predicted: set[tuple[str, str]] = set()
    detected_ids: set[tuple[str, int]] = set()
    valid_reads: set[str] = set()
    providers = {}
    for module, attr in (("m1", "vehicle_detector"), ("m2", "plate_detector"), ("m3", "plate_recognizer")):
        backend = getattr(getattr(pipeline, attr, None), "backend", None)
        if backend is not None:
            providers[module] = backend.providers[0]
    # Count fresh post-NMS detections, including boxes too small for OCR.
    # Cascade works per ROI; full-frame merges overlaps between tiles.
    detector = getattr(pipeline, "plate_detector", None)
    detection_count = calls = 0
    if detector is not None:
        tiled = mode == "traffic_fullframe"
        owner, method = (pipeline, "_detect_plates") if tiled else (detector, "detect_batch")
        detect = getattr(owner, method)
        def count_detections(*values, **kwargs):
            nonlocal detection_count, calls
            found = detect(*values, **kwargs)
            detection_count += len(found) if tiled else sum(map(len, found))
            calls += 1
            return found
        setattr(owner, method, count_detections)
    reads = 0
    frames = _frames(source, images, args.max_frames)
    wall_start = monotonic()
    try:
        for scope, frame, timestamp in frames:
            started = time.perf_counter()
            # Tiled scans already run inline. sync=True would override scan_interval.
            result = (pipeline.process_image(frame) if images is not None
                      else pipeline.process_frame(frame, timestamp, sync=mode == "traffic"))
            samples["total"].append((time.perf_counter() - started) * 1000.0)
            for stage in ("m1", "reader", "tracker"):
                value = result.timing_ms.get(stage)
                if value is not None:
                    value = float(value)
                    if not math.isfinite(value) or value < 0:
                        raise ValueError(f"Invalid {stage} timing from {mode}: {value}")
                    samples.setdefault(stage, []).append(value)
            for track in result.tracks:
                text = normalize_plate_text(track.plate_text or "")
                if getattr(track, "plate_box_xyxy", None) is not None:
                    detected_ids.add((scope, track.track_id))
                if 8 <= len(text) <= 9 and validate_vn_plate_result(text, rules).valid:
                    valid_reads.add(text)
                reads += bool(text)
                if track.is_locked and text:
                    locks.setdefault((scope, track.track_id), (text, track.vehicle_class))
                    predicted.add((scope, text))
            if len(samples["total"]) % 500 == 0:
                print(f"{mode}: {len(samples['total'])} frames, {detection_count} M2 detections", flush=True)
        wall_seconds = monotonic() - wall_start
    finally:
        try:
            frames.close()
        finally:
            pipeline.shutdown()
    count = len(samples["total"])
    if count == 0:
        raise ValueError(f"No frames processed from {source}")
    seconds = sum(samples["total"]) / 1000.0
    by_class = Counter(name for _plate, name in locks.values())
    report = {
        "model_providers": providers, "view_mode": config["camera"]["view_mode"],
        "fps_including_decode": count / wall_seconds, "elapsed_sec": wall_seconds,
        "m2_detection_count": detection_count, "m2_calls_or_scans": calls,
        "tracks_with_plate_box": len(detected_ids), "unique_valid_8_9": sorted(valid_reads),
        "mode": mode, "frames_processed": count, "fps_avg": count / seconds if seconds else 0.0,
        "latency_ms": {stage: _stats(values) for stage, values in samples.items()},
        "locked_track_count": len(locks),
        "unique_locked_plates": sorted({text for _scope, text in predicted}),
        "total_plate_reads": reads,
        "locked_by_vehicle_class": {name: by_class[name] for name in VEHICLE_CLASSES},
    }
    if ground_truth is not None:
        if images is None:
            expected = {(str(source), text) for plates in ground_truth.values() for text in plates}
        else:
            expected = {(str(path), text) for path in images for text in ground_truth[path]}
        matches = len(expected & predicted)
        recall = matches / len(expected) if expected else 0.0
        precision = matches / len(predicted) if predicted else 0.0
        report.update({
            "gt_plate_count": len(expected), "matched_plate_count": matches,
            "e2e_plate_recall": recall, "e2e_plate_precision": precision,
            "e2e_f1": 2 * recall * precision / (recall + precision) if recall + precision else 0.0,
        })
    return report


def _comparison(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_mode = {row["mode"]: row for row in results}
    cascade, tiled = (by_mode[name] for name in MODES)
    left, right = set(cascade["unique_locked_plates"]), set(tiled["unique_locked_plates"])
    cascade_ms = cascade["latency_ms"]["total"]["mean"]
    return {
        "shared_locked_plates": sorted(left & right),
        "only_in_cascade": sorted(left - right),
        "only_in_fullframe": sorted(right - left),
        "speed_ratio_fullframe_vs_cascade": tiled["latency_ms"]["total"]["mean"] / cascade_ms if cascade_ms else None,
    }


def _markdown(payload: dict[str, Any]) -> str:
    rows = payload["results"]
    md = ["# ALPR Cascade vs Full-Frame", "", f"Source: {payload['source']}", "",
          "Sequential synchronous inference; initialization and media decoding excluded from FPS/latency.",
          "Images are independent samples. Video tracks persist across frames.", "",
          "| Mode | Frames | FPS | Total mean ms | Total p50 ms | Total p95 ms | M1 mean ms | Reader mean ms | Tracker mean ms |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        stats = row["latency_ms"]
        values = [row["fps_avg"], stats["total"]["mean"], stats["total"]["p50"], stats["total"]["p95"],
                  stats["m1"]["mean"], stats["reader"]["mean"]]
        tracker = stats.get("tracker", {}).get("mean")
        md.append(f"| {row['mode']} | {row['frames_processed']} | " +
                  " | ".join(f"{v:.3f}" for v in values) + f" | {tracker if tracker is not None else '—'} |")
    md += ["", "| Mode | Locked tracks | Unique plates | Read observations | car | motorcycle | truck | bus |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        values = [row["locked_track_count"], len(row["unique_locked_plates"]), row["total_plate_reads"],
                  *(row["locked_by_vehicle_class"][name] for name in VEHICLE_CLASSES)]
        md.append(f"| {row['mode']} | " + " | ".join(map(str, values)) + " |")
    if "comparison" in payload:
        left, right = ({row["mode"]: row for row in rows}[name] for name in MODES)
        deltas = [right["locked_by_vehicle_class"][name] - left["locked_by_vehicle_class"][name]
                  for name in VEHICLE_CLASSES]
        md.append("| Full-frame − cascade | " +
                  " | ".join(map(str, [right["locked_track_count"] - left["locked_track_count"],
                                       len(right["unique_locked_plates"]) - len(left["unique_locked_plates"]),
                                       right["total_plate_reads"] - left["total_plate_reads"], *deltas])) + " |")
        for key in ("shared_locked_plates", "only_in_fullframe", "only_in_cascade"):
            md += ["", f"## {key}", "", ", ".join(payload["comparison"][key]) or "—"]
        md += ["", f"Full-frame / cascade mean latency ratio: {payload['comparison']['speed_ratio_fullframe_vs_cascade']}"]
    if payload["manifest"]:
        md += ["", "| Mode | GT | Matched | Recall | Precision | F1 |", "|---|---:|---:|---:|---:|---:|"]
        for row in rows:
            md.append(f"| {row['mode']} | {row['gt_plate_count']} | {row['matched_plate_count']} | " +
                      " | ".join(f"{row[key]:.4f}" for key in ("e2e_plate_recall", "e2e_plate_precision", "e2e_f1")) + " |")
    md += ["", "Read observations count nonempty per-frame track text, including cached/repeated text.",
           "GT matching uses exact normalized locked text per image, or unique text over the video clip.",
           "For video, the manifest must describe only the evaluated clip (including any --max-frames limit)."]
    return "\n".join(md) + "\n"


def run_comparison(args: argparse.Namespace) -> dict[str, Any]:
    source = resolve_repo_path(args.source)
    images = _images(source, args.max_frames)
    manifest = resolve_repo_path(args.manifest) if args.manifest else None
    ground_truth = _read_manifest(manifest) if manifest else None
    if ground_truth is not None and images is not None:
        missing = [str(path) for path in images if path not in ground_truth]
        if missing:
            raise ValueError(f"Missing ground-truth manifest rows for: {', '.join(missing)}")
    overrides: dict[str, Any] = {"runtime": {"provider": args.provider}}
    if args.view_mode:
        overrides["camera"] = {"view_mode": args.view_mode}
    if args.scan_interval:
        overrides["fullframe"] = {"scan_interval": args.scan_interval}
    for key in ("m1", "m3"):
        if getattr(args, f"{key}_model"):
            overrides[key] = {"arch": "auto"}  # Let the override's sidecar select its architecture.
    loaded = load_config(resolve_repo_path(args.config), resolve_repo_path(args.rules), cli_overrides=overrides)
    results = [_evaluate_mode(args, mode, loaded.inference, loaded.plate_rules, source, images, ground_truth)
               for mode in args.modes]
    if len({row["frames_processed"] for row in results}) != 1:
        raise ValueError("Source frame count changed between modes")
    payload = {
        "schema_version": 1, "generated_at": utc_now(), "source": str(source),
        "manifest": str(manifest) if manifest else None, "provider": args.provider,
        "scan_interval": loaded.inference["fullframe"]["scan_interval"],
        "measurement": {
            "execution": "synchronous", "total_latency": "process_frame/process_image wall time",
            "fps": "frames / sum of processing wall time; excludes initialization and decoding",
            "total_plate_reads": "nonempty per-frame track text observations; includes cached text",
            "ground_truth_scope": "per image" if images is not None else "unique plates in evaluated video clip",
        },
        "results": results,
    }
    if len(results) == 2:
        payload["comparison"] = _comparison(results)
    if args.json_out:
        write_json(resolve_repo_path(args.json_out), payload)
    if args.md_out:
        path = resolve_repo_path(args.md_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_markdown(payload), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.json_out is None:
        args.json_out = Path("report/pipeline") / f"{args.source.stem}_comparison.json"
    try:
        payload = run_comparison(args)
    except Exception as exc:
        print(f"eval_pipeline_compare: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
