"""Evaluate deployed M1-M4 ONNX wrappers on YOLO or OCR manifest data."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval.common import ROOT, ensure_report_dirs, resolve_repo_path, utc_now, write_json
from scripts.eval.metrics import (
    character_confusions,
    character_error_rate,
    detection_metrics,
    levenshtein_distance,
)

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Đánh giá M1–M4 bằng wrapper ONNX runtime v5.1.")
    parser.add_argument("--task", choices=("m1", "m2", "m3", "m4", "all"), default="all")
    parser.add_argument("--data", type=Path, required=True, help="YOLO root, OCR TSV/TXT hoặc thư mục chứa m1..m4")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--rules", type=Path, default=Path("configs/plate_rules.yaml"))
    parser.add_argument("--provider", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument("--save-errors", type=int, default=20, help="Số lỗi FP/FN tối đa lưu cho mỗi phía/lớp")
    return parser


def _task_data(root: Path, task: str) -> Path:
    if root.is_file() or (root / "images").is_dir():
        return root
    aliases = {"m1": ("m1", "vehicle", "vehicles"), "m2": ("m2", "plate", "plates"),
               "m3": ("m3", "ocr"), "m4": ("m4", "face", "faces")}
    for name in aliases[task]:
        candidate = root / name
        if candidate.exists():
            return candidate
    return root


def _resolve_yolo_split(data: Path) -> tuple[Path, Path, str]:
    root = data.resolve()
    if root.name.lower() in {"val", "test"} and root.parent.name.lower() == "images":
        image_dir = root
        split = root.name.lower()
        labels_dir = root.parent.parent / "labels" / split
    else:
        split = next((name for name in ("test", "val") if (root / "images" / name).is_dir()), "")
        if not split:
            raise FileNotFoundError(f"Expected images/test or images/val under {root}")
        image_dir = root / "images" / split
        labels_dir = root / "labels" / split
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"YOLO labels directory not found: {labels_dir}")
    images = sorted(path for path in image_dir.rglob("*") if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
    if not images:
        raise ValueError(f"No images found under {image_dir}")
    return image_dir, labels_dir, split


def _read_yolo_labels(label_path: Path, image_hw: tuple[int, int]) -> dict[str, Any]:
    boxes: list[list[float]] = []
    classes: list[int] = []
    if label_path.is_file():
        height, width = image_hw
        for line_no, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
            values = line.strip().split()
            if not values:
                continue
            if len(values) < 5:
                raise ValueError(f"Malformed YOLO row {label_path}:{line_no}")
            class_id = int(values[0])
            cx, cy, box_w, box_h = (float(value) for value in values[1:5])
            if not np.all(np.isfinite((cx, cy, box_w, box_h))) or box_w <= 0.0 or box_h <= 0.0:
                raise ValueError(f"Invalid YOLO box at {label_path}:{line_no}")
            boxes.append([(cx - box_w / 2) * width, (cy - box_h / 2) * height,
                          (cx + box_w / 2) * width, (cy + box_h / 2) * height])
            classes.append(class_id)
    return {"boxes": boxes, "classes": classes, "scores": [1.0] * len(boxes)}


def _save_detection_errors(
    images: list[np.ndarray], image_paths: list[Path], errors: list[dict[str, Any]],
    class_names: list[str], out_dir: Path, limit: int,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[dict[str, Any]] = []
    per_kind: Counter[str] = Counter()
    for error in errors:
        kind = str(error["kind"])
        if per_kind[kind] >= limit:
            continue
        image_idx = int(error["image_index"])
        image = images[image_idx]
        x1, y1, x2, y2 = [int(round(value)) for value in error["box"]]
        height, width = image.shape[:2]
        x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
        y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = image[y1:y2, x1:x2].copy()
        color = (0, 0, 255) if kind == "FP" else (0, 165, 255)
        cv2.rectangle(crop, (0, 0), (max(0, crop.shape[1] - 1), max(0, crop.shape[0] - 1)), color, 2)
        name = class_names[int(error["class_id"])]
        cv2.putText(crop, f"{kind} {name}", (4, min(20, max(12, crop.shape[0] - 2))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        filename = f"{kind.lower()}_{image_idx:05d}_{per_kind[kind]:03d}.jpg"
        target = out_dir / filename
        if cv2.imwrite(str(target), crop):
            saved.append({"kind": kind, "image": str(image_paths[image_idx]), "artifact": str(target)})
            per_kind[kind] += 1
    return saved


def evaluate_detection(
    task: str, data: Path, cfg: dict[str, Any], weights_dir: Path,
    provider: str, errors_dir: Path, save_errors: int,
) -> dict[str, Any]:
    from edge_alpr.detect.face import FaceDetector
    from edge_alpr.detect.plate import PlateDetector
    from edge_alpr.detect.vehicle import VehicleDetector
    from edge_alpr.types import PLATE_LAYOUTS, VEHICLE_CLASSES

    image_dir, labels_dir, split = _resolve_yolo_split(data)
    if task == "m1":
        names = list(cfg["m1"].get("classes", VEHICLE_CLASSES))
        model_path = weights_dir / "vehicle_yolo11n.onnx"
        cfg["runtime"]["provider"] = provider
        detector: Any = VehicleDetector(cfg, model_path=model_path)
    elif task == "m2":
        names = list(cfg["m2"].get("classes", PLATE_LAYOUTS))
        model_path = weights_dir / "plate_yolo11n.onnx"
        cfg["runtime"]["provider"] = provider
        detector = PlateDetector(cfg, model_path=model_path)
    else:
        names = ["face"]
        model_path = weights_dir / "face_yolo11n.onnx"
        cfg["runtime"]["provider"] = provider
        detector = FaceDetector(cfg, model_path=model_path)

    gt_records: list[dict[str, Any]] = []
    pred_records: list[dict[str, Any]] = []
    images: list[np.ndarray] = []
    image_paths: list[Path] = []
    try:
        for image_path in sorted(path for path in image_dir.rglob("*") if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode image {image_path}")
            relative = image_path.relative_to(image_dir)
            label_path = (labels_dir / relative).with_suffix(".txt")
            gt = _read_yolo_labels(label_path, image.shape[:2])
            if any(class_id < 0 or class_id >= len(names) for class_id in gt["classes"]):
                raise ValueError(f"YOLO class id is outside the {task.upper()} class contract: {label_path}")
            detections: list[Any]
            if task == "m1":
                detections = detector.detect(image)
                boxes = [item.box_xyxy for item in detections]
                class_ids = [item.cls_id for item in detections]
                scores = [item.score for item in detections]
            elif task == "m2":
                detections = detector.detect_batch([image])[0]
                boxes = [item.box_xyxy for item in detections]
                class_ids = [item.cls_id for item in detections]
                scores = [item.score for item in detections]
            else:
                detections = detector.detect_frame(image, monitor_polygon=None)
                boxes = [item[0] for item in detections]
                class_ids = [0] * len(detections)
                scores = [item[1] for item in detections]
            gt_records.append(gt)
            pred_records.append({"boxes": boxes, "classes": class_ids, "scores": scores})
            images.append(image)
            image_paths.append(image_path)
    finally:
        backend = getattr(detector, "backend", None)
        close = getattr(backend, "close", None)
        if callable(close):
            close()
    metrics = detection_metrics(gt_records, pred_records, names)
    errors = _save_detection_errors(images, image_paths, metrics.pop("errors"), names,
                                   errors_dir / task, save_errors)
    metrics.update({"task": task, "split": split, "image_count": len(image_paths),
                    "ground_truth_count": int(sum(len(row["classes"]) for row in gt_records)),
                    "weights": str(model_path), "saved_errors": errors})
    return metrics


def _read_ocr_rows(path: Path) -> list[tuple[Path, str, str]]:
    rows: list[tuple[Path, str, str]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) not in (2, 3):
            raise ValueError(f"Expected image<TAB>label[<TAB>layout] at {path}:{line_no}")
        image_path = Path(fields[0]).expanduser()
        if not image_path.is_absolute():
            image_path = path.parent / image_path
        label = "".join(ch for ch in fields[1].upper().replace("Đ", "D") if ch.isalnum())
        layout = fields[2].strip() if len(fields) == 3 else "plate_1line"
        if layout not in {"plate_1line", "plate_2line"}:
            raise ValueError(f"Invalid OCR layout at {path}:{line_no}: {layout}")
        if not label:
            raise ValueError(f"Empty OCR label at {path}:{line_no}")
        rows.append((image_path.resolve(), label, layout))
    if not rows:
        raise ValueError(f"No OCR samples in {path}")
    return rows


def evaluate_ocr(
    data: Path, cfg: dict[str, Any], rules: dict[str, Any], weights_dir: Path,
    provider: str, errors_dir: Path, save_errors: int = 20,
) -> dict[str, Any]:
    from edge_alpr.plate.ocr import PlateRecognizer
    from edge_alpr.plate.rules import validate_vn_plate

    if data.is_dir():
        candidates = [data / name for name in ("test.tsv", "test.txt", "labels.tsv", "labels.txt", "m3.tsv", "m3.txt")]
        data = next((candidate for candidate in candidates if candidate.is_file()), data)
    if not data.is_file():
        raise FileNotFoundError(f"M3 label TSV/TXT not found: {data}")
    cfg["runtime"]["provider"] = provider
    model_path = weights_dir / "plate_rec_ppocrv5.onnx"
    recognizer = PlateRecognizer(cfg, model_path=model_path)
    rows = _read_ocr_rows(data)
    labels: list[str] = []
    predictions: list[str] = []
    layouts: list[str] = []
    images: list[np.ndarray | None] = []
    results: list[Any] = []
    try:
        batch_size = max(1, int(cfg.get("m3", {}).get("eval_batch_size", 8)))
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start:start + batch_size]
            inputs: list[tuple[np.ndarray, str]] = []
            for image_path, _label, layout in batch_rows:
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Could not decode OCR image {image_path}")
                images.append(image)
                inputs.append((image, layout))
            results.extend(recognizer.recognize_batch(inputs))
    finally:
        backend = getattr(recognizer, "backend", None)
        close = getattr(backend, "close", None)
        if callable(close):
            close()
    labels = [row[1] for row in rows]
    layouts = [row[2] for row in rows]
    predictions = [str(result.clean_text) for result in results]
    exact = [truth == pred for truth, pred in zip(labels, predictions)]
    total_chars = sum(len(label) for label in labels)
    total_edits = sum(levenshtein_distance(a, b) for a, b in zip(labels, predictions))
    rule_counts: Counter[str] = Counter()
    valid_count = 0
    confusions: Counter[tuple[str, str]] = Counter()
    for truth, pred in zip(labels, predictions):
        validation = validate_vn_plate(pred, rules)
        if hasattr(validation, "valid"):
            valid_count += int(validation.valid)
            reason = validation.rejected_reason
        else:
            valid_count += int(validation is None)
            reason = validation
        if reason in {"no_template", "unsupported_format", "province_unknown"}:
            rule_counts[str(reason)] += 1
        confusions.update(character_confusions(truth, pred))
    by_layout: dict[str, Any] = {}
    for layout in ("plate_1line", "plate_2line"):
        indices = [idx for idx, item in enumerate(layouts) if item == layout]
        by_layout[layout] = {
            "sample_count": len(indices),
            "exact_match_accuracy": float(np.mean([exact[idx] for idx in indices])) if indices else 0.0,
            "cer": float(sum(character_error_rate(labels[idx], predictions[idx]) * len(labels[idx]) for idx in indices)
                          / max(1, sum(len(labels[idx]) for idx in indices))),
        }
    saved_errors: list[dict[str, Any]] = []
    target_dir = errors_dir / "m3"
    target_dir.mkdir(parents=True, exist_ok=True)
    mismatch_count = 0
    for idx, (truth, pred, image) in enumerate(zip(labels, predictions, images)):
        if truth == pred:
            continue
        mismatch_count += 1
        if len(saved_errors) >= save_errors:
            continue
        target = target_dir / f"mismatch_{idx:05d}.jpg"
        if image is not None:
            banner_h = 52
            canvas = np.full((image.shape[0] + banner_h, image.shape[1], 3), 245, dtype=np.uint8)
            canvas[banner_h:] = image
            cv2.putText(canvas, f"GT: {truth}   Pred: {pred}", (6, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 0, 180), 2, cv2.LINE_AA)
            if cv2.imwrite(str(target), canvas):
                saved_errors.append({"index": idx, "gt": truth, "pred": pred, "artifact": str(target)})
    confusion_rows = [
        {"gt_char": gt, "pred_char": pred, "count": count, "pair": f"{gt}↔{pred}"}
        for (gt, pred), count in confusions.most_common(30)
    ]
    return {
        "task": "m3", "sample_count": len(rows), "exact_match_accuracy": float(np.mean(exact)),
        "cer": total_edits / max(1, total_chars), "valid_output_ratio": valid_count / len(rows),
        "rule_rejections": {key: int(rule_counts.get(key, 0)) for key in ("no_template", "unsupported_format", "province_unknown")},
        "rule_rejection_ratios": {key: rule_counts.get(key, 0) / len(rows) for key in ("no_template", "unsupported_format", "province_unknown")},
        "layout_metrics": by_layout, "character_confusions": confusion_rows,
        "mismatch_count": mismatch_count,
        "weights": str(model_path), "saved_errors": saved_errors,
    }


def _write_tables(results: dict[str, dict[str, Any]], tables_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    for task, result in results.items():
        if result.get("per_class"):
            for name, values in result["per_class"].items():
                rows.append({"task": task, "class": name, **values})
        elif task == "m3":
            for layout, values in result.get("layout_metrics", {}).items():
                rows.append({"task": task, "class": layout, **values})
        else:
            for name, values in result.get("precision_recall_by_class", {}).items():
                rows.append({"task": task, "class": name, **values})
    if rows:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        with (tables_dir / "eval_models.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        markdown = ["| Task | Class/layout | Metrics |", "|---|---|---|"]
        for row in rows:
            values = {key: value for key, value in row.items() if key not in {"task", "class"}}
            markdown.append(f"| {row['task']} | {row['class']} | `{json.dumps(values, ensure_ascii=False)}` |")
        (tables_dir / "eval_models.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    for task, result in results.items():
        if task == "m3" and result.get("character_confusions"):
            with (tables_dir / "m3_character_confusions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("gt_char", "pred_char", "pair", "count"))
                writer.writeheader()
                writer.writerows(result["character_confusions"])


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    from edge_alpr.config import load_config

    data = Path(args.data).expanduser().resolve()
    if not data.exists():
        raise FileNotFoundError(data)
    weights_dir = resolve_repo_path(args.weights_dir)
    loaded = load_config(resolve_repo_path(args.config), resolve_repo_path(args.rules))
    base_cfg = deepcopy(loaded.inference)
    base_cfg.setdefault("runtime", {})["provider"] = args.provider
    directories = ensure_report_dirs(args.out_dir)
    selected = ["m1", "m2", "m3", "m4"] if args.task == "all" else [args.task]
    results: dict[str, Any] = {}
    for task in selected:
        task_data = _task_data(data, task)
        cfg = deepcopy(base_cfg)
        if task in {"m1", "m2", "m4"}:
            result = evaluate_detection(task, task_data, cfg, weights_dir, args.provider, directories["errors"], args.save_errors)
        else:
            result = evaluate_ocr(task_data, cfg, loaded.plate_rules, weights_dir, args.provider,
                                  directories["errors"], args.save_errors)
        results[task] = result
        write_json(directories["metrics"] / f"eval_{task}.json", result)
    payload = {"generated_at": utc_now(), "provider": args.provider, "data": str(data),
               "weights_dir": str(weights_dir), "models": results}
    write_json(directories["metrics"] / "eval_models.json", payload)
    _write_tables(results, directories["tables"])
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.save_errors < 0:
        raise SystemExit("--save-errors must be >= 0")
    try:
        result = evaluate(args)
    except Exception as exc:
        print(f"eval_models: {exc}", file=sys.stderr)
        return 2
    for task, metrics in result["models"].items():
        score = metrics.get("map50", metrics.get("exact_match_accuracy", metrics.get("top1_accuracy", 0.0)))
        print(f"{task}: primary_accuracy={score:.4f}")
    print(f"Wrote metrics under {resolve_repo_path(args.out_dir) / 'metrics'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
