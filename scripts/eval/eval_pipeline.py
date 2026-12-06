"""End-to-end traffic/security metrics for media sources or CLI-exported JSONL."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval.common import ensure_report_dirs, resolve_repo_path, utc_now, write_json


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Đánh giá pipeline end-to-end traffic/security.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="Video, ảnh hoặc thư mục ảnh")
    mode.add_argument("--jsonl", type=Path, help="Frame JSONL từ edge-alpr --json-out")
    parser.add_argument("--mode", choices=("traffic", "security"))
    parser.add_argument("--view-mode", choices=("front", "rear"), default="front")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--rules", type=Path, default=Path("configs/plate_rules.yaml"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--provider", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--gt-plates", type=Path)
    parser.add_argument("--check-privacy", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    return parser


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"JSONL row must be an object at {path}:{line_no}")
            records.append(item)
    if not records:
        raise ValueError(f"No frame records in {path}")
    return records


def _numeric_stats(values: Iterable[Any]) -> dict[str, float | None]:
    array = np.asarray([float(value) for value in values if value is not None and np.isfinite(float(value))], dtype=np.float64)
    if not array.size:
        return {"mean_ms": None, "p50_ms": None, "p95_ms": None, "p99_ms": None}
    return {"mean_ms": float(array.mean()), "p50_ms": float(np.percentile(array, 50)),
            "p95_ms": float(np.percentile(array, 95)), "p99_ms": float(np.percentile(array, 99))}


def _normalize_plate(value: Any) -> str:
    return "".join(char for char in str(value or "").upper().replace("Đ", "D") if char.isalnum())


def _read_gt_plates(path: Path | None) -> tuple[dict[int, str], list[str]]:
    if path is None:
        return {}, []
    mapping: dict[int, str] = {}
    ordered: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError("--gt-plates CSV needs a header containing track_id and/or plate_gt")
        names = {str(name).strip().lower(): name for name in reader.fieldnames}
        gt_key = names.get("plate_gt") or names.get("gt") or names.get("plate")
        track_key = names.get("track_id")
        if gt_key is None:
            raise ValueError("--gt-plates CSV needs a plate_gt (or gt/plate) column")
        for row in reader:
            plate = _normalize_plate(row.get(gt_key))
            if not plate:
                continue
            ordered.append(plate)
            if track_key and row.get(track_key, "").strip():
                mapping[int(row[track_key])] = plate
    return mapping, ordered


def analyze_records(
    records: list[dict[str, Any]], mode: str | None = None,
    gt_by_track: dict[int, str] | None = None,
    gt_ordered: list[str] | None = None,
    privacy_samples: list[dict[str, float]] | None = None,
    raw_observations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate a list of v5 FrameResult dictionaries into report metrics."""
    if not records:
        raise ValueError("records must contain at least one frame")
    selected_mode = mode or str(records[0].get("mode", "traffic"))
    if selected_mode not in {"traffic", "security"}:
        raise ValueError(f"Unsupported pipeline mode: {selected_mode}")
    fps_values = [float(item.get("fps", 0.0) or 0.0) for item in records if float(item.get("fps", 0.0) or 0.0) > 0.0]
    timestamps = [float(item.get("timestamp_sec", idx / 30.0)) for idx, item in enumerate(records)]
    derived_fps = [1.0 / (right - left) for left, right in zip(timestamps, timestamps[1:]) if right > left]
    fps_values = fps_values or derived_fps
    fps = {"mean": float(np.mean(fps_values)) if fps_values else 0.0,
           "p5": float(np.percentile(fps_values, 5)) if fps_values else 0.0,
           "p95": float(np.percentile(fps_values, 95)) if fps_values else 0.0}

    latency_keys = ("m1", "tracker", "reader", "total") if selected_mode == "traffic" else ("m4", "total")
    latency = {key: _numeric_stats(row.get("timing_ms", {}).get(key) for row in records) for key in latency_keys}
    metrics: dict[str, Any] = {"mode": selected_mode, "frame_count": len(records), "fps": fps,
                               "latency_ms": latency, "privacy": {}}
    if selected_mode == "traffic":
        seen: dict[int, dict[str, Any]] = {}
        first_frame: dict[int, int] = {}
        lock_frame: dict[int, int] = {}
        frame_raw: dict[int, list[str]] = defaultdict(list)
        frame_locked: dict[int, str] = {}
        expected_ids: set[int] = set()
        for frame_no, record in enumerate(records):
            frame_idx = int(record.get("frame_idx", frame_no))
            for track in record.get("tracks", []) or []:
                tid = int(track.get("track_id", -1))
                if tid < 0:
                    continue
                if tid not in first_frame:
                    first_frame[tid] = frame_idx
                if bool(track.get("plate_expected", True)):
                    expected_ids.add(tid)
                seen[tid] = track
                raw = _normalize_plate(track.get("raw_text"))
                if raw:
                    frame_raw[tid].append(raw)
                if bool(track.get("is_locked")):
                    lock_frame.setdefault(tid, frame_idx)
                    locked = _normalize_plate(track.get("plate_text") or track.get("plate_display"))
                    if locked:
                        frame_locked[tid] = locked
        lockable = expected_ids
        locked_ids = set(lock_frame) & lockable
        t_lock = [max(0, lock_frame[tid] - first_frame[tid]) for tid in locked_ids]
        classes = Counter(str(track.get("vehicle_class", "unknown")) for track in seen.values())
        metrics.update({
            "unique_vehicle_tracks": len(seen),
            "vehicle_class_distribution": dict(classes),
            "locked_track_count": len(locked_ids),
            "plate_expected_track_count": len(lockable),
            "locked_track_ratio": len(locked_ids) / len(lockable) if lockable else 0.0,
            "time_to_lock_frames": {"mean": float(np.mean(t_lock)) if t_lock else None,
                                     "median": float(np.median(t_lock)) if t_lock else None,
                                     "sample_count": len(t_lock)},
        })
        gt_by_track = gt_by_track or {}
        gt_ordered = gt_ordered or []
        if gt_ordered and not gt_by_track:
            ids = sorted(expected_ids)
            gt_by_track = {tid: gt_ordered[idx] for idx, tid in enumerate(ids[:len(gt_ordered)])}
        if gt_by_track:
            locked_ok = raw_ok = locked_count = raw_frame_count = 0
            for tid, truth in gt_by_track.items():
                truth = _normalize_plate(truth)
                if tid in frame_locked:
                    locked_count += 1
                    locked_ok += int(frame_locked[tid] == truth)
                raw_candidates = frame_raw.get(tid, [])
                if raw_candidates:
                    raw_frame_count += len(raw_candidates)
                    raw_ok += sum(candidate == truth for candidate in raw_candidates)
            for item in raw_observations or []:
                tid = int(item.get("track_id", -1))
                truth = gt_by_track.get(tid)
                prediction = _normalize_plate(item.get("raw_text") or item.get("clean"))
                if truth and prediction:
                    raw_frame_count += 1
                    raw_ok += int(prediction == _normalize_plate(truth))
            metrics["plate_ground_truth"] = {
                "matched_tracks": len(gt_by_track),
                "voting_locked_accuracy": locked_ok / locked_count if locked_count else None,
                "voting_locked_count": locked_count,
                "raw_frame_accuracy": raw_ok / raw_frame_count if raw_frame_count else None,
                "raw_frame_count": raw_frame_count,
                "raw_frame_accuracy_note": None if raw_frame_count else "Raw OCR text is not present in FrameResult JSONL; provide raw_text fields to compute this comparison.",
            }
    else:
        face_ids: set[int] = set()
        box_count = estimated_count = 0
        for record in records:
            for face in record.get("security_faces", []) or []:
                face_id = int(face.get("face_id", -1))
                if face_id >= 0:
                    face_ids.add(face_id)
                box_count += 1
                estimated_count += int(bool(face.get("is_estimated", False)))
        metrics.update({"unique_face_ids": len(face_ids), "face_box_count": box_count,
                        "estimated_face_box_count": estimated_count,
                        "estimated_face_ratio": estimated_count / box_count if box_count else 0.0})

    if privacy_samples:
        before = [item["before"] for item in privacy_samples if item.get("before", 0.0) > 0.0]
        after = [item["after"] for item in privacy_samples if "after" in item]
        pairs = [item for item in privacy_samples if item.get("before", 0.0) > 0.0]
        reductions = [max(0.0, (item["before"] - item["after"]) / item["before"] * 100.0) for item in pairs]
        metrics["privacy"] = {
            "region_count": len(pairs), "mean_laplacian_before": float(np.mean(before)) if before else None,
            "mean_laplacian_after": float(np.mean(after)) if after else None,
            "mean_laplacian_reduction_percent": float(np.mean(reductions)) if reductions else None,
        }
    else:
        metrics["privacy"] = {"region_count": 0, "mean_laplacian_reduction_percent": None,
                               "note": "Privacy image regions require --source frames; JSONL contains boxes but not pixels."}
    return metrics


def _variance_in_box(image: np.ndarray, box: Any, pad_ratio: float = 0.0) -> float | None:
    values = np.asarray(box, dtype=np.float64)
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        return None
    h, w = image.shape[:2]
    bw, bh = max(0.0, values[2] - values[0]), max(0.0, values[3] - values[1])
    x1 = max(0, min(w, int(np.floor(values[0] - bw * pad_ratio))))
    y1 = max(0, min(h, int(np.floor(values[1] - bh * pad_ratio))))
    x2 = max(0, min(w, int(np.ceil(values[2] + bw * pad_ratio))))
    y2 = max(0, min(h, int(np.ceil(values[3] + bh * pad_ratio))))
    if x2 <= x1 or y2 <= y1:
        return None
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _privacy_samples(frame: np.ndarray, rendered: np.ndarray, record: Any, mode: str, cfg: dict[str, Any]) -> list[dict[str, float]]:
    samples = []
    if mode == "traffic":
        items = ((track.plate_box_xyxy, 0.0) for track in record.tracks if track.plate_box_xyxy is not None)
    else:
        pad = float(cfg.get("m4", {}).get("blur_pad_ratio", 0.15))
        items = ((face.face_box_xyxy, pad) for face in record.security_faces)
    for box, padding in items:
        before = _variance_in_box(frame, box, padding)
        after = _variance_in_box(rendered, box, padding)
        if before is not None and after is not None:
            samples.append({"before": before, "after": after})
    return samples


def _iterate_source(source: Path, max_frames: int | None):
    if source.is_dir():
        image_paths = sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        for idx, path in enumerate(image_paths[:max_frames] if max_frames is not None else image_paths):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is not None:
                yield image, idx / 30.0
        return
    if source.suffix.lower() in IMAGE_SUFFIXES:
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode image {source}")
        yield image, 0.0
        return
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Could not open video source {source}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = fps if fps > 0.0 and np.isfinite(fps) else 30.0
    index = 0
    try:
        while max_frames is None or index < max_frames:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            pos_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            timestamp = pos_ms / 1000.0 if pos_ms > 0.0 else index / fps
            yield frame, timestamp
            index += 1
    finally:
        capture.release()


def evaluate_source(args: argparse.Namespace, gt_by_track: dict[int, str], gt_ordered: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from edge_alpr.config import load_config
    from edge_alpr.pipeline import SecurityFacePipeline, TrafficPipeline
    from edge_alpr.visualize import draw_frame_annotations

    loaded = load_config(resolve_repo_path(args.config), resolve_repo_path(args.rules))
    cfg = deepcopy(loaded.inference)
    cfg.setdefault("app", {})["mode"] = args.mode or cfg.get("app", {}).get("mode", "traffic")
    cfg.setdefault("camera", {})["view_mode"] = args.view_mode
    cfg.setdefault("runtime", {})["provider"] = args.provider
    if args.check_privacy:
        cfg.setdefault("privacy", {})["blur_faces" if cfg["app"]["mode"] == "security" else "blur_plates"] = True
    if cfg["app"]["mode"] == "security":
        pipeline: Any = SecurityFacePipeline(cfg, loaded.plate_rules, weights_dir=resolve_repo_path(args.weights_dir))
    else:
        pipeline = TrafficPipeline(cfg, loaded.plate_rules, weights_dir=resolve_repo_path(args.weights_dir), enable_worker=True)
    records: list[dict[str, Any]] = []
    privacy: list[dict[str, float]] = []
    raw_observations: list[dict[str, Any]] = []
    if cfg["app"]["mode"] == "traffic":
        original_apply = pipeline._apply_read_results

        def capture_raw(results: Any, active_ids: set[int], frame_is_mono: bool = False) -> None:
            for item in results:
                plate = getattr(item, "plate", None)
                if plate is not None:
                    value = getattr(plate, "raw_text", None) or getattr(plate, "clean", None)
                    if value:
                        raw_observations.append({"track_id": int(item.track_id), "raw_text": str(value)})
            original_apply(results, active_ids, frame_is_mono=frame_is_mono)

        pipeline._apply_read_results = capture_raw
    source = resolve_repo_path(args.source)
    single_image = source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES
    last_frame: np.ndarray | None = None
    last_timestamp = 0.0
    try:
        for frame_idx, (frame, timestamp) in enumerate(_iterate_source(source, args.max_frames)):
            last_frame, last_timestamp = frame, timestamp
            result = pipeline.process_image(frame) if single_image else pipeline.process_frame(frame, timestamp)
            records.append(result.to_dict())
            if args.check_privacy:
                rendered = draw_frame_annotations(frame, result, cfg)
                privacy.extend(_privacy_samples(frame, rendered, result, result.mode, cfg))
        if cfg["app"]["mode"] == "traffic":
            pipeline.worker.shutdown()
            pipeline._apply_read_results(pipeline.worker.pop_results(), set(pipeline.tracker.tracks))
            if records and last_frame is not None and not single_image:
                final_tracks = pipeline._make_tracks(
                    list(pipeline.tracker.tracks.values()), last_frame.shape[:2], last_timestamp
                )
                records[-1]["tracks"] = [item.to_dict() for item in final_tracks]
    finally:
        pipeline.shutdown()
    if not records:
        raise ValueError(f"No frames could be read from {source}")
    return analyze_records(records, args.mode or records[0].get("mode"), gt_by_track, gt_ordered,
                           privacy, raw_observations), records


def run(args: argparse.Namespace) -> dict[str, Any]:
    directories = ensure_report_dirs(args.out_dir)
    gt_path = resolve_repo_path(args.gt_plates) if args.gt_plates else None
    gt_by_track, gt_ordered = _read_gt_plates(gt_path)
    if args.jsonl:
        source_jsonl = resolve_repo_path(args.jsonl)
        records = _read_jsonl(source_jsonl)
        mode = args.mode or str(records[0].get("mode", "traffic"))
        metrics = analyze_records(records, mode, gt_by_track, gt_ordered)
        input_source = str(source_jsonl)
    else:
        if args.max_frames is not None and args.max_frames < 1:
            raise ValueError("--max-frames must be positive")
        metrics, records = evaluate_source(args, gt_by_track, gt_ordered)
        input_source = str(resolve_repo_path(args.source))
    payload = {"generated_at": utc_now(), "source": input_source, **metrics}
    mode = str(payload["mode"])
    write_json(directories["metrics"] / f"eval_pipeline_{mode}.json", payload)
    table_path = directories["tables"] / f"eval_pipeline_{mode}.csv"
    flat_rows = []
    for section, values in (("fps", payload.get("fps", {})), ("privacy", payload.get("privacy", {}))):
        flat_rows.extend({"section": section, "metric": key, "value": value} for key, value in values.items())
    for stage, values in payload.get("latency_ms", {}).items():
        flat_rows.extend({"section": "latency_ms", "metric": f"{stage}.{key}", "value": value}
                         for key, value in values.items())
    with table_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("section", "metric", "value"))
        writer.writeheader()
        writer.writerows(flat_rows)
    md_lines = [f"# {mode.title()} pipeline evaluation", "", f"Frames: {payload['frame_count']}", "",
                "| Section | Metric | Value |", "|---|---|---:|"]
    md_lines.extend(f"| {row['section']} | {row['metric']} | {row['value']} |" for row in flat_rows)
    (directories["tables"] / f"eval_pipeline_{mode}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run(args)
    except Exception as exc:
        print(f"eval_pipeline: {exc}", file=sys.stderr)
        return 2
    print(f"mode={result['mode']} frames={result['frame_count']} mean_fps={result['fps']['mean']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
