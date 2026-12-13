"""Evaluate the deployed VN-EdgeAlpr ONNX runtime models on labeled datasets."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from scripts.eval.common import default_model_weight, resolve_repo_path, utc_now, write_json
from scripts.eval.metrics import (
    character_confusions,
    detection_metrics,
    levenshtein_distance as _levenshtein_distance,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def compute_detection_metrics(
    ground_truth: Sequence[dict[str, Any]],
    predictions: Sequence[dict[str, Any]],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Pure detection metric adapter: AP50, AP50:95, aggregate P/R/F1 and per-class AP."""
    return detection_metrics(ground_truth, predictions, class_names)


def levenshtein_distance(left: str, right: str) -> int:
    """Return the character edit distance without loading any model or file."""
    return _levenshtein_distance(str(left), str(right))


def compute_ocr_metrics(
    ground_truth: Sequence[str],
    predictions: Sequence[str],
    layouts: Sequence[str] | None = None,
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact match, aggregate CER, VN rule validity and edit confusions."""
    from edge_alpr.plate.rules import normalize_plate_text, validate_vn_plate

    if len(ground_truth) != len(predictions):
        raise ValueError("ground_truth and predictions must have equal lengths")
    if layouts is None:
        layouts = ["plate_1line"] * len(ground_truth)
    if len(layouts) != len(ground_truth):
        raise ValueError("layouts must have the same length as ground_truth")
    if any(layout not in {"plate_1line", "plate_2line"} for layout in layouts):
        raise ValueError("layouts must be plate_1line or plate_2line")

    truth = [normalize_plate_text(item) for item in ground_truth]
    guessed = [normalize_plate_text(item) for item in predictions]
    raw_rules = {**(rules or {}), "ocr_confusion_correction": {"enabled": False}}
    raw = _ocr_summary(truth, guessed, layouts, raw_rules)
    confusions: Counter[tuple[str, str]] = Counter()
    for actual, pred in zip(truth, guessed):
        confusions.update(character_confusions(actual, pred))
    raw["character_confusions"] = [
        {"ground_truth": left, "prediction": right, "count": count}
        for (left, right), count in confusions.most_common(15)
    ]

    post_rules = dict(rules or {})
    post_rules["ocr_confusion_correction"] = {
        "enabled": True, **post_rules.get("ocr_confusion_correction", {}),
    }
    # Request structured validation even for legacy JSON rules.
    post_rules.setdefault("foreign_series", post_rules.get("unsupported_series", ["NG", "NN", "CV", "QT"]))
    corrected = []
    for pred in guessed:
        validation = validate_vn_plate(pred, post_rules)
        corrected.append(validation.clean if validation.valid else pred)
    post = _ocr_summary(truth, corrected, layouts, raw_rules)
    post.update({
        "corrected_count": sum(before != after for before, after in zip(guessed, corrected)),
        "improved_count": sum(before != actual and after == actual
                              for actual, before, after in zip(truth, guessed, corrected)),
        "regressed_count": sum(before == actual and after != actual
                               for actual, before, after in zip(truth, guessed, corrected)),
        "delta_exact_match": post["exact_match_accuracy"] - raw["exact_match_accuracy"],
    })
    raw["post_correction"] = post
    return raw


def _ocr_summary(
    truth: Sequence[str], guessed: Sequence[str], layouts: Sequence[str], rules: dict[str, Any],
) -> dict[str, Any]:
    """Use identical aggregate and layout denominators before and after correction."""
    from edge_alpr.plate.rules import validate_vn_plate

    exact = [actual == pred for actual, pred in zip(truth, guessed)]
    distances = [levenshtein_distance(actual, pred) for actual, pred in zip(truth, guessed)]
    valid = []
    for pred in guessed:
        result = validate_vn_plate(pred, rules)
        valid.append(bool(getattr(result, "valid", result is None)))

    def summary(indices: Sequence[int]) -> dict[str, Any]:
        char_count = sum(len(truth[i]) for i in indices)
        return {
            "sample_count": len(indices),
            "exact_match_accuracy": float(np.mean([exact[i] for i in indices])) if indices else 0.0,
            "cer": sum(distances[i] for i in indices) / char_count if char_count else 0.0,
            "regex_valid_rate": float(np.mean([valid[i] for i in indices])) if indices else 0.0,
        }

    metrics = summary(list(range(len(truth))))
    metrics["layout_metrics"] = {
        layout: summary([i for i, value in enumerate(layouts) if value == layout])
        for layout in ("plate_1line", "plate_2line")
    }
    return metrics


def _percentiles(samples_ms: Sequence[float]) -> dict[str, float]:
    values = np.asarray(samples_ms, dtype=np.float64)
    if not values.size:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
    return {
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "mean": float(values.mean()),
    }


def _model_path(explicit: Path | None, configured: Any, default: Path) -> Path:
    chosen = explicit or (Path(str(configured)).expanduser() if configured else default)
    return chosen.resolve() if chosen.is_absolute() else resolve_repo_path(chosen)


def _resolve_split(data_yaml: Path, split: str) -> list[tuple[Path, Path]]:
    document = yaml.safe_load(data_yaml.read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict):
        raise ValueError(f"YOLO data file must contain a mapping: {data_yaml}")
    root_value = Path(str(document.get("path", data_yaml.parent))).expanduser()
    root = root_value.resolve() if root_value.is_absolute() else (data_yaml.parent / root_value).resolve()
    split_value = document.get(split, Path("images") / split)
    sources = split_value if isinstance(split_value, list) else [split_value]
    records: list[tuple[Path, Path]] = []
    for source_value in sources:
        source = Path(str(source_value)).expanduser()
        source = source.resolve() if source.is_absolute() else (root / source).resolve()
        if source.is_file() and source.suffix.lower() == ".txt":
            image_paths = []
            for line in source.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                image_path = Path(line.strip()).expanduser()
                if not image_path.is_absolute():
                    image_path = (source.parent / image_path).resolve()
                    if not image_path.is_file():
                        image_path = (root / line.strip()).resolve()
                image_paths.append(image_path)
        elif source.is_dir():
            image_paths = sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        else:
            raise FileNotFoundError(f"Missing {split} image directory/list: {source}")
        for image_path in image_paths:
            parts = list(image_path.resolve().parts)
            image_index = next((i for i in range(len(parts) - 1, -1, -1) if parts[i].lower() == "images"), None)
            if image_index is None:
                raise ValueError(f"Cannot derive YOLO labels path from image: {image_path}")
            parts[image_index] = "labels"
            label_path = Path(*parts).with_suffix(".txt")
            records.append((image_path.resolve(), label_path))
    if not records:
        raise ValueError(f"No images found in split {split!r} from {data_yaml}")
    return records


def _read_yolo_truth(path: Path, image_hw: tuple[int, int]) -> dict[str, Any]:
    height, width = image_hw
    boxes: list[list[float]] = []
    classes: list[int] = []
    if not path.is_file():
        return {"boxes": boxes, "classes": classes}
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Invalid YOLO label at {path}:{line_no}; expected 5 columns")
        class_value, cx, cy, box_w, box_h = (float(value) for value in fields)
        if not np.isfinite([class_value, cx, cy, box_w, box_h]).all() or not class_value.is_integer():
            raise ValueError(f"Non-finite or non-integer YOLO label at {path}:{line_no}")
        classes.append(int(class_value))
        boxes.append([
            (cx - box_w / 2.0) * width, (cy - box_h / 2.0) * height,
            (cx + box_w / 2.0) * width, (cy + box_h / 2.0) * height,
        ])
    return {"boxes": boxes, "classes": classes}


def _recall_at_iou(ground_truth: Sequence[dict[str, Any]], predictions: Sequence[dict[str, Any]], threshold: float) -> float:
    from scripts.eval.metrics import box_iou

    total_gt = matched_gt = 0
    for truth, pred in zip(ground_truth, predictions):
        gt_boxes = np.asarray(truth["boxes"], dtype=np.float64).reshape(-1, 4)
        gt_classes = np.asarray(truth["classes"], dtype=np.int64)
        pred_boxes = np.asarray(pred["boxes"], dtype=np.float64).reshape(-1, 4)
        pred_classes = np.asarray(pred["classes"], dtype=np.int64)
        pred_scores = np.asarray(pred.get("scores", []), dtype=np.float64).reshape(-1)
        if pred_scores.size == 0:
            pred_scores = np.ones(len(pred_boxes), dtype=np.float64)
        if len(pred_boxes) != len(pred_classes) or len(pred_boxes) != len(pred_scores):
            raise ValueError("prediction boxes, classes and scores lengths must match")
        used: set[int] = set()
        total_gt += len(gt_boxes)
        for prediction_index in np.argsort(-pred_scores, kind="stable"):
            box = pred_boxes[prediction_index]
            class_id = pred_classes[prediction_index]
            best = max((idx for idx in range(len(gt_boxes)) if idx not in used and gt_classes[idx] == class_id),
                       key=lambda idx: box_iou(box, gt_boxes[idx]), default=None)
            if best is not None and box_iou(box, gt_boxes[best]) >= threshold:
                used.add(best)
                matched_gt += 1
    return matched_gt / total_gt if total_gt else 0.0


def _class_names(task: str) -> list[str]:
    from edge_alpr.types import PLATE_LAYOUTS, VEHICLE_CLASSES

    return {"m1": list(VEHICLE_CLASSES), "m2": list(PLATE_LAYOUTS)}[task]


def _yolo_ap_detections(detector: Any, image: np.ndarray, classes: int, conf: float) -> list[Any]:
    """Keep the PR tail before deployment-specific geometry, merging and top-k."""
    from edge_alpr.detect.yolo_utils import decode_yolo_batch, prepare_yolo_batch

    batch, params = prepare_yolo_batch([image], detector.input_hw)
    return decode_yolo_batch(
        detector.backend.run(batch), classes, [image.shape[:2]], params,
        conf, 0.70, 300, class_aware_nms=True,
    )[0]


def _evaluate_detection(args: argparse.Namespace, cfg: dict[str, Any], weights: Path) -> dict[str, Any]:
    from edge_alpr.detect.plate import PlateDetector
    from edge_alpr.detect.vehicle import VehicleDetector

    task = args.task
    names = _class_names(task)
    records = _resolve_split(args.data, args.split)
    conf = 0.001 if args.conf is None else args.conf
    if task == "m1":
        arch = args.arch or str(cfg["m1"].get("arch", "auto"))
        cfg["m1"]["arch"] = arch
        configured_path = None if args.arch is not None else cfg["m1"].get("model_path")
        default_path = default_model_weight(weights, "m1", arch)
        model_path = _model_path(args.weights, configured_path, default_path)
        cfg["m1"]["score_floor"] = conf
        detector: Any = VehicleDetector(cfg, model_path=model_path)
    elif task == "m2":
        model_path = _model_path(args.weights, cfg["m2"].get("model_path"), weights / "plate_yolo11n.onnx")
        cfg["m2"]["score_thresh"] = conf
        detector = PlateDetector(cfg, model_path=model_path)

    meta = getattr(detector.backend, "meta", None)
    detector_arch = getattr(meta, "arch", None) or getattr(detector, "arch", "yolo")
    # Explicit operating points above the AP floor still use the deployment decoder.
    coco = args.profile == "coco" or (
        args.profile is None and conf <= 0.001 and detector_arch == "yolo"
    )
    if coco and detector_arch != "yolo":
        raise ValueError("The COCO postprocessing profile is for YOLO only")
    options = cfg[task]
    truth_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    try:
        for image_path, label_path in records:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode image {image_path}")
            truth = _read_yolo_truth(label_path, image.shape[:2])
            if any(class_id < 0 or class_id >= len(names) for class_id in truth["classes"]):
                raise ValueError(f"YOLO class outside {task} contract: {label_path}")
            started = time.perf_counter()
            if coco:
                detections = _yolo_ap_detections(detector, image, len(names), conf)
            else:
                detections = detector.detect(image) if task == "m1" else detector.detect_batch([image])[0]
            boxes = [row.box_xyxy for row in detections]
            classes = [row.cls_id for row in detections]
            scores = [row.score for row in detections]
            latencies.append((time.perf_counter() - started) * 1000.0)
            truth_rows.append(truth)
            prediction_rows.append({"boxes": boxes, "classes": classes, "scores": scores})
    finally:
        close = getattr(getattr(detector, "backend", None), "close", None)
        if callable(close):
            close()

    metrics = compute_detection_metrics(truth_rows, prediction_rows, names)
    metrics.update({
        "task": task, "arch": detector_arch,
        "data_yaml": str(args.data), "score_threshold": conf,
        "input_hw": getattr(detector, "input_hw", None),
        "profile": "coco" if coco else "runtime",
        "nms_iou": (0.70 if coco else options["nms_iou"]) if detector_arch == "yolo" else None,
        "max_det": 300 if coco else options["max_det" if task == "m1" else "top_k"],
        "class_aware_nms": (coco or task == "m1") if detector_arch == "yolo" else None,
        "geometry_filter": task == "m1" and not coco,
        "prediction_count": sum(len(row["boxes"]) for row in prediction_rows),
        "split": args.split, "sample_count": len(records), "latency_ms": _percentiles(latencies),
        "weights": str(model_path), "weights_mb": model_path.stat().st_size / (1024 * 1024),
    })
    return metrics


def _read_ocr_manifest(manifest: Path, images_dir: Path | None) -> list[tuple[Path, str, str | None]]:
    rows = []
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) not in (2, 3, 4):
            raise ValueError(f"Expected image_path<TAB>label[<TAB>layout[<TAB>video_id]] at {manifest}:{line_no}")
        image_path = Path(fields[0].strip()).expanduser()
        if not image_path.is_absolute():
            relative = image_path
            image_path = ((images_dir or manifest.parent) / relative).resolve()
            # The supplied M3 lists use repository-relative paths. Explicit
            # --images-dir and paths next to the manifest take precedence.
            if images_dir is None and not image_path.is_file():
                image_path = (ROOT / relative).resolve()
        layout = fields[2].strip() if len(fields) >= 3 else None
        if len(fields) == 4:
            if not fields[3].strip():
                raise ValueError(f"Empty video_id at {manifest}:{line_no}")
        if layout is not None and layout not in {"plate_1line", "plate_2line"}:
            raise ValueError(f"Invalid plate layout at {manifest}:{line_no}: {layout}")
        rows.append((image_path, fields[1].strip(), layout))
    if not rows:
        raise ValueError(f"No OCR records in {manifest}")
    return rows


def _ocr_layout(label: str | None, hw: tuple[int, int], fallback: str) -> str:
    if label is not None:
        return label
    return "plate_2line" if fallback == "aspect" and hw[1] / hw[0] < 2.2 else "plate_1line"


def _evaluate_ocr(args: argparse.Namespace, cfg: dict[str, Any], rules: dict[str, Any], weights: Path) -> dict[str, Any]:
    from edge_alpr.plate.ocr import PlateRecognizer

    arch = args.arch or str(cfg["m3"].get("arch", "auto"))
    cfg["m3"]["arch"] = arch
    configured_path = None if args.arch is not None else cfg["m3"].get("model_path")
    default_path = default_model_weight(weights, "m3", arch)
    model_path = _model_path(args.weights, configured_path, default_path)
    records = _read_ocr_manifest(args.manifest, args.images_dir)
    recognizer = PlateRecognizer(cfg, model_path=model_path)
    predicted: list[str] = []
    layouts: list[str] = []
    latencies: list[float] = []
    try:
        for image_path, _label, layout in records:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode OCR image {image_path}")
            layout = _ocr_layout(layout, image.shape[:2], args.layout_fallback)
            layouts.append(layout)
            started = time.perf_counter()
            result = recognizer.recognize_batch([(image, layout)])[0]
            latencies.append((time.perf_counter() - started) * 1000.0)
            predicted.append(str(result.clean_text or ""))
    finally:
        close = getattr(getattr(recognizer, "backend", None), "close", None)
        if callable(close):
            close()
    labels = [row[1] for row in records]
    metrics = compute_ocr_metrics(labels, predicted, layouts, rules)
    metrics.update({
        "task": "m3", "arch": recognizer.arch, "weights": str(model_path),
        "manifest": str(args.manifest),
        "layout_fallback": args.layout_fallback,
        "layout_labels": sum(row[2] is not None for row in records),
        "aspect_threshold": 2.2 if args.layout_fallback == "aspect" else None,
        "weights_mb": model_path.stat().st_size / (1024 * 1024),
        "latency_ms": _percentiles(latencies),
    })
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("m1", "m2", "m3"))
    parser.add_argument("--arch", choices=("yolo", "dfine", "ppocr", "lprnet"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--data", type=Path, help="YOLO data.yaml for M1/M2")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--manifest", type=Path, help="M3 TSV: image, label[, layout[, video_id]]")
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--rules", type=Path, default=Path("configs/plate_rules.yaml"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--provider", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--conf", type=float, help="Detection score floor (default 0.001)")
    parser.add_argument("--profile", choices=("coco", "runtime"),
                        help="YOLO default: coco at conf <= 0.001, runtime above that floor")
    parser.add_argument("--layout-fallback", choices=("single", "aspect"), default="aspect",
                        help="For missing M3 layout only: infer w/h < 2.2 or assume one line")
    parser.add_argument("--json-out", type=Path)
    return parser


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    from edge_alpr.config import load_config

    if args.conf is not None and not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf must be in [0, 1]")
    if args.task == "m1" and args.arch not in {None, "yolo", "dfine"}:
        raise ValueError("M1 --arch must be yolo or dfine")
    if args.task == "m3" and args.arch not in {None, "ppocr", "lprnet"}:
        raise ValueError("M3 --arch must be ppocr or lprnet")
    if args.task not in {"m1", "m3"} and args.arch is not None:
        raise ValueError("--arch applies only to M1 and M3")
    if args.task in {"m1", "m2"} and args.data is None:
        raise ValueError("--data is required for M1/M2")
    if args.task == "m3" and args.manifest is None:
        raise ValueError("--manifest is required for M3")
    loaded = load_config(resolve_repo_path(args.config), resolve_repo_path(args.rules))
    cfg = loaded.inference
    cfg["runtime"]["provider"] = args.provider
    weights = resolve_repo_path(args.weights_dir)
    if args.weights is not None:
        args.weights = resolve_repo_path(args.weights)
    if args.images_dir is not None:
        args.images_dir = resolve_repo_path(args.images_dir)
    if args.data is not None:
        args.data = resolve_repo_path(args.data)
    if args.manifest is not None:
        args.manifest = resolve_repo_path(args.manifest)
    if args.task in {"m1", "m2"}:
        result = _evaluate_detection(args, cfg, weights)
    elif args.task == "m3":
        result = _evaluate_ocr(args, cfg, loaded.plate_rules, weights)
    else:
        raise ValueError(f"Unsupported task: {args.task}")
    result["onnx_sha256"] = hashlib.sha256(Path(result["weights"]).read_bytes()).hexdigest()
    payload = {
        "schema_version": 1, "generated_at": utc_now(), "task": args.task,
        "arch": result.get("arch"), "provider": args.provider, "metrics": result,
    }
    if args.json_out:
        write_json(resolve_repo_path(args.json_out), payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.json_out is None:
        parts = (args.task, args.arch, args.split)
        args.json_out = Path("report/metrics") / ("_".join(part for part in parts if part) + ".json")
    try:
        payload = evaluate(args)
    except Exception as exc:
        print(f"eval_models: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
