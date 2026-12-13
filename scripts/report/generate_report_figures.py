"""Generate measured training/model/pipeline figures and qualitative report assets."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

FIGURES = ROOT / "report" / "figures"
QUALITATIVE = ROOT / "tmp" / "bao-cao-unused" / "qualitative_samples"
WRONG = ROOT / "report" / "error_analysis" / "wrong_images"
METRICS = ROOT / "report" / "metrics"
BENCHMARKS = ROOT / "report" / "benchmarks"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    return value if isinstance(value, dict) else None


def _save_figure(plt: Any, fig: Any, name: str) -> None:
    fig.savefig(FIGURES / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices(plt: Any) -> list[str]:
    """Plot confusion matrices stored by the ONNX Runtime evaluators."""
    made: list[str] = []

    def matrix_data(path: Path) -> tuple[list[str], np.ndarray, np.ndarray] | None:
        doc = _load_json(path)
        raw = doc.get("metrics", {}).get("confusion_matrix") if doc else None
        if not isinstance(raw, dict) or not raw.get("labels") or not raw.get("counts"):
            return None
        counts = np.asarray(raw["counts"], dtype=np.float64)
        if counts.ndim != 2 or counts.shape[0] != counts.shape[1] or counts.shape[0] != len(raw["labels"]):
            return None
        normalized = raw.get("normalized_percent")
        if normalized is None:
            row_totals = counts.sum(axis=1, keepdims=True)
            normalized_array = np.divide(counts * 100.0, row_totals, out=np.zeros_like(counts), where=row_totals > 0)
        else:
            normalized_array = np.asarray(normalized, dtype=np.float64)
            if normalized_array.shape != counts.shape:
                return None
        return [str(label) for label in raw["labels"]], counts, normalized_array

    def draw(ax: Any, labels: list[str], counts: np.ndarray, normalized: np.ndarray, title: str) -> Any:
        image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=100.0)
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground truth")
        ticks = np.arange(len(labels))
        ax.set_xticks(ticks, labels, rotation=35, ha="right")
        ax.set_yticks(ticks, labels)
        for row in range(len(labels)):
            for column in range(len(labels)):
                value = normalized[row, column]
                ax.text(column, row, f"{value:.1f}%\n{int(counts[row, column])}",
                        ha="center", va="center", fontsize=7,
                        color="white" if value >= 50.0 else "#202020")
        return image


    m2_data = matrix_data(METRICS / "m2_yolo_val.json")
    if m2_data is not None:
        labels, counts, normalized = m2_data
        fig, ax = plt.subplots(figsize=(6.8, 5.6), constrained_layout=True)
        m2 = _load_json(METRICS / "m2_yolo_val.json")["metrics"]
        image = draw(ax, labels, counts, normalized, f"M2 · validation · conf={m2.get('score_threshold', '—')} · NMS={m2.get('nms_iou', '—')}")
        fig.colorbar(image, ax=ax, label="Tỷ lệ theo hàng (%)", shrink=0.82)
        fig.suptitle("Ma trận nhầm lẫn M2 YOLO11n trên ONNX Runtime")
        _save_figure(plt, fig, "cm_m2_plate.png")
        made.append("cm_m2_plate.png")
    return made


def _plot_training(plt: Any) -> list[str]:
    """Draw each run's own loss and validation history with independent loss scales."""
    made = []
    for task, specs in (
        ("m1", [("YOLO11n", "m1_vehicle_yolo11n_day_night_v2", "metrics/mAP50(B)"),
                ("D-FINE-N", "m1_vehicle_dfine_n", "map50")]),
        ("m2", [("YOLO11n", "m2_plate_yolo11n", "metrics/mAP50(B)")]),
        ("m3", [("PP-OCRv5", "m3_plate_ppocrv5_bgr", "accuracy"),
                ("LPRNet", "m3_plate_lprnet", "exact_match")]),
    ):
        fig, axes = plt.subplots(len(specs), 2, figsize=(9, 2.7 * len(specs)), squeeze=False,
                                 constrained_layout=True)
        for (left, right), (model, run, key) in zip(axes, specs):
            with (ROOT / "runs/train" / run / "results.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            epochs = [int(r["epoch"]) for r in rows]
            losses = [float(r["train_loss"]) if r.get("train_loss") else
                      sum(float(r[k]) for k in ("train/box_loss", "train/cls_loss", "train/dfl_loss"))
                      for r in rows]
            left.plot(epochs, losses, color="#245a87")
            left.set_title(model + " · Hàm mất mát huấn luyện")
            pts = [(e, float(r[key]) * 100) for e, r in zip(epochs, rows) if r.get(key)]
            right.plot(*zip(*pts), color="#087866", marker=".", markersize=3)
            score = "Độ chính xác" if task == "m3" else "mAP50"
            right.set_title(f"{model} · {score} trên val (%)")
            for ax in (left, right):
                ax.set_xlabel("Epoch")
                ax.grid(alpha=0.2)
        name = f"train_{task}_convergence.png"
        _save_figure(plt, fig, name)
        made.append(name)
    return made


def _plot_model_comparisons(plt: Any) -> list[str]:
    made = []

    def bars(ax, labels, series, unit):
        x = np.arange(len(labels))
        for i, (model, vals) in enumerate(series):
            rects = ax.bar(x + (i - .5) * .36, vals, .36, color=("#245a87", "#c15d24")[i],
                           label=model)
            ax.bar_label(rects, fmt="%.1f", fontsize=9, padding=2)
        ax.set_xticks(x, labels)
        ax.set_ylabel(unit)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.margins(y=.27)
        ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=9)

    m1 = [(name, _load_json(METRICS / "final" / path)["metrics"]) for name, path in (
        ("YOLO11n", "m1_yolo_v2_balanced_test_conf001.json"),
        ("D-FINE-N", "m1_dfine_balanced_test_conf001.json"))]
    if len({m["sample_count"] for _, m in m1}) != 1 or any(m["split"] != "test" for _, m in m1):
        raise ValueError("Both M1 models require the same balanced test split")
    for name, labels, values in (
        ("m1_model_comparison.png", ["mAP50", "mAP50:95", "Precision", "Recall"],
         [(label, [100 * m[k] for k in ("map50", "map50_95", "precision", "recall")]) for label, m in m1]),
        ("m1_per_class_ap.png", ["Ô tô", "Xe máy", "Xe tải", "Xe buýt"],
         [(label, [100 * m["per_class"][k]["ap50"] for k in ("car", "motorcycle", "truck", "bus")])
          for label, m in m1]),
    ):
        fig, ax = plt.subplots(figsize=(8.5, 3.3), constrained_layout=True)
        bars(ax, labels, values, "AP50 (%)" if "class" in name else "Tỷ lệ (%)")
        _save_figure(plt, fig, name)
        made.append(name)

    m3 = [(label, [_load_json(METRICS / f"m3_{arch}_{split}.json")["metrics"]
                   for split in ("val", "test")]) for label, arch in (("PP-OCRv5", "ppocr"), ("LPRNet", "lprnet"))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), constrained_layout=True)
    for ax, key, title in zip(axes, ("exact_match_accuracy", "cer"), ("Khớp toàn biển", "Lỗi ký tự")):
        bars(ax, ["Val\nthô", "Val\nsau luật", "Test\nthô", "Test\nsau luật"],
             [(label, [100 * r[key] for m in rows for r in (m, m["post_correction"])])
              for label, rows in m3], title + " (%)")
    _save_figure(plt, fig, "m3_model_comparison.png")
    return made + ["m3_model_comparison.png"]


def _plot_qualitative_grid(plt: Any) -> list[str]:
    files = [QUALITATIVE / f"{split}_{index:02d}.jpg" for split in ("day", "night") for index in (1, 2)]
    if not all(path.is_file() for path in files):
        return []
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), constrained_layout=True)
    for index, (ax, path) in enumerate(zip(axes.flat, files)):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            ax.axis("off")
            continue
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title("Ban ngày" if path.stem.startswith("day") else "Ban đêm", fontsize=11)
        ax.axis("off")
    _save_figure(plt, fig, "qualitative_grid.png")
    return ["qualitative_grid.png"]


def _stage_mean(stages: dict[str, Any], name: str) -> float | None:
    entry = stages.get(name)
    if entry is None and name == "track":
        entry = stages.get("tracker")
    return entry.get("mean") if isinstance(entry, dict) else None


def _plot_pipeline(plt: Any) -> list[str]:
    doc = _load_json(BENCHMARKS / "e2e_matrix_crowded.json")
    if not doc or not doc.get("results"):
        return []
    results = doc["results"]
    names = [row["configuration"].replace("+", "\n+") for row in results]
    stages = ["m1", "track", "m2", "m3"]
    colors = {"m1": "#3274a1", "track": "#c0c0c0", "m2": "#e1812c", "m3": "#55a868"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    x = np.arange(len(results))
    p50 = np.array([float(row.get("latency_ms", {}).get("p50", 0.0)) for row in results])
    p95 = np.array([float(row.get("latency_ms", {}).get("p95", 0.0)) for row in results])
    axes[0].bar(x - 0.18, p50, width=0.36, label="Tổng p50", color="#3274a1")
    axes[0].bar(x + 0.18, p95, width=0.36, label="Tổng p95", color="#e1812c")
    # Vietnamese accents add 6 px to titles and 2 px to axis labels at 300 dpi.
    # Compensate in points to keep both plotting areas at their original size.
    title_pad = plt.rcParams["axes.titlepad"] - 6 * 72 / 300
    label_pad = plt.rcParams["axes.labelpad"] - 2 * 72 / 300
    axes[0].set_title("Độ trễ đầu cuối (cảnh đông xe)", pad=title_pad)
    axes[0].set_ylabel("Thời gian xử lý (ms / khung)", labelpad=label_pad)
    axes[0].set_xticks(x, names, rotation=12)
    axes[0].legend(ncol=2)
    axes[1].bar(x, [float(row.get("fps", 0.0)) for row in results], color=["#3274a1", "#e1812c", "#55a868", "#c44e52"])
    axes[1].set_title("Thông lượng pipeline", pad=title_pad)
    axes[1].set_ylabel("Khung hình / giây (FPS)", labelpad=label_pad)
    axes[1].set_xticks(x, names, rotation=12)
    for ax in axes:
        ax.grid(axis="y", alpha=0.22)
    _save_figure(plt, fig, "pipeline_latency_matrix.png")

    stage_fig, stage_ax = plt.subplots(figsize=(10.5, 4.5), constrained_layout=True)
    if isinstance(stage_ax, (list, tuple, np.ndarray)):
        stage_ax = np.asarray(stage_ax, dtype=object).reshape(-1)[0]
    width = 0.19
    for index, stage in enumerate(stages):
        values = np.asarray([
            _stage_mean(row.get("stage_latency_ms", {}), stage)
            for row in results
        ], dtype=float)
        stage_ax.bar(x + (index - (len(stages) - 1) / 2) * width, values, width=width,
                     label=stage.upper() if stage != "track" else "Tracker", color=colors[stage])
    stage_ax.set(title="Thời gian trung bình mỗi lần gọi", ylabel="ms / lần gọi")
    stage_ax.set_xticks(x, names, rotation=12)
    stage_ax.margins(y=.22)
    stage_ax.legend(ncol=4, loc="upper center", frameon=False)
    stage_ax.grid(axis="y", alpha=0.22)
    _save_figure(plt, stage_fig, "e2e_stage_latency.png")
    return ["pipeline_latency_matrix.png", "e2e_stage_latency.png"]


def _write_tables() -> list[str]:
    table_dir = ROOT / "report" / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    made: list[str] = []

    def write(name: str, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
        path = table_dir / name
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        made.append(name)

    m1_rows: list[dict[str, Any]] = []
    for split, model, filename in (
        ("val", "YOLO11n", "m1_yolo_v2_balanced_val_conf001.json"),
        ("test", "YOLO11n", "m1_yolo_v2_balanced_test_conf001.json"),
        ("test", "D-FINE-N", "m1_dfine_balanced_test_conf001.json"),
        ("val", "D-FINE-N", "m1_dfine_balanced_val_conf001.json"),
    ):
        doc = _load_json(METRICS / "final" / filename)
        if not doc:
            continue
        metrics = doc["metrics"]
        row: dict[str, Any] = {"split": split, "model": model, "images": metrics.get("sample_count"),
                               "map50": metrics.get("map50"), "map50_95": metrics.get("map50_95"),
                               "precision": metrics.get("precision"), "recall": metrics.get("recall"),
                               "latency_p50_ms": metrics.get("latency_ms", {}).get("p50")}
        for class_name in ("car", "motorcycle", "truck", "bus"):
            row[f"ap50_{class_name}"] = metrics.get("per_class", {}).get(class_name, {}).get("ap50")
        m1_rows.append(row)
    m1_fields = ("split", "model", "images", "map50", "map50_95", "precision", "recall",
                 "ap50_car", "ap50_motorcycle", "ap50_truck", "ap50_bus", "latency_p50_ms")
    if m1_rows:
        write("m1_balanced.csv", m1_rows, m1_fields)
        markdown = ["# M1 · Day/night balanced (conf=0.001)", "", "| " + " | ".join(m1_fields) + " |",
                    "|" + "|".join("---" for _ in m1_fields) + "|"]
        for row in m1_rows:
            markdown.append("| " + " | ".join("—" if row.get(key) is None else (f"{row[key]:.4f}" if isinstance(row[key], float) else str(row[key])) for key in m1_fields) + " |")
        (table_dir / "m1_balanced.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
        made.append("m1_balanced.md")

    m2 = _load_json(METRICS / "m2_yolo_val.json")
    if m2:
        metrics = m2["metrics"]
        rows = []
        for class_name, values in metrics.get("per_class", {}).items():
            rows.append({"class": class_name, "precision": values.get("precision"), "recall": values.get("recall"),
                         "ap50": values.get("ap50"), "ap50_95": values.get("ap50_95")})
        write("m2_validation.csv", rows, ("class", "precision", "recall", "ap50", "ap50_95"))
        (table_dir / "m2_validation.md").write_text(
            f"# M2 validation\n\nImages: {metrics.get('sample_count')}  \n"
            f"Profile: {metrics.get('profile')} · conf={metrics.get('score_threshold')} · NMS={metrics.get('nms_iou')} · max_det={metrics.get('max_det')}  \n"
            f"mAP50: {metrics.get('map50', 0):.4f}  \n"
            f"Precision / recall / F1: {metrics.get('precision', 0):.4f} / {metrics.get('recall', 0):.4f} / {metrics.get('f1', 0):.4f}\n",
            encoding="utf-8",
        )
        made.append("m2_validation.md")

    m3_rows: list[dict[str, Any]] = []
    for split, suffix in (("val", "val"), ("test", "test")):
        for model, arch in (("PP-OCRv5", "ppocr"), ("LPRNet", "lprnet")):
            doc = _load_json(METRICS / f"m3_{arch}_{suffix}.json")
            if not doc:
                continue
            metrics = doc["metrics"]
            m3_rows.append({"split": split, "model": model, "samples": metrics.get("sample_count"),
                            "exact_match": metrics.get("exact_match_accuracy"), "cer": metrics.get("cer"),
                            "regex_valid_rate": metrics.get("regex_valid_rate"),
                            "latency_p50_ms": metrics.get("latency_ms", {}).get("p50"),
                            "latency_p95_ms": metrics.get("latency_ms", {}).get("p95"),
                            "post_exact_match": metrics["post_correction"]["exact_match_accuracy"],
                            "post_cer": metrics["post_correction"]["cer"]})
    m3_fields = ("split", "model", "samples", "exact_match", "cer", "post_exact_match", "post_cer",
                 "regex_valid_rate", "latency_p50_ms", "latency_p95_ms")
    if m3_rows:
        write("m3_val_test_comparison.csv", m3_rows, m3_fields)
        markdown = ["# M3 validation/test comparison", "", "| " + " | ".join(m3_fields) + " |",
                    "|" + "|".join("---" for _ in m3_fields) + "|"]
        for row in m3_rows:
            markdown.append("| " + " | ".join("—" if row.get(key) is None else (f"{row[key]:.4f}" if isinstance(row[key], float) else str(row[key])) for key in m3_fields) + " |")
        (table_dir / "m3_val_test_comparison.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
        made.append("m3_val_test_comparison.md")

    pipeline = _load_json(BENCHMARKS / "e2e_matrix_crowded.json")
    if pipeline:
        rows = []
        for result in pipeline.get("results", []):
            stages = result.get("stage_latency_ms", {})
            rows.append({"configuration": result.get("configuration"), "provider": result.get("selected_provider"),
                         "frames": result.get("frames"), "fps": result.get("fps"),
                         "latency_p50_ms": result.get("latency_ms", {}).get("p50"),
                         "latency_p95_ms": result.get("latency_ms", {}).get("p95"),
                         "m1_mean_ms": stages.get("m1", {}).get("mean"),
                         "tracker_mean_ms": _stage_mean(stages, "track"),
                         "m2_mean_ms": stages.get("m2", {}).get("mean"),
                         "m3_mean_ms": stages.get("m3", {}).get("mean")})
        write("pipeline_latency_matrix.csv", rows,
              ("configuration", "provider", "frames", "fps", "latency_p50_ms", "latency_p95_ms",
               "m1_mean_ms", "tracker_mean_ms", "m2_mean_ms", "m3_mean_ms"))
    return made


def _sample_indices(paths: list[Path], count: int) -> list[Path]:
    if not paths:
        return []
    size = min(count, len(paths))
    indices = ((np.arange(size) + 0.5) * len(paths) / size).astype(int)
    return [paths[int(index)] for index in indices]


def _draw_qualitative(engine: Any, path: Path, split: str, index: int) -> bool:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        return False
    output = engine.process_image(frame, render_annotated=True)
    image = output.annotated_bgr.copy()
    height, width = image.shape[:2]
    for record in output.vehicles:
        if record.vehicle_box_xyxy:
            x1, y1, x2, y2 = (int(round(value)) for value in record.vehicle_box_xyxy)
            cv2.putText(image, f"M1 {record.vehicle_class} {record.class_conf:.2f}",
                        (max(2, x1), max(16, y1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(image, f"M1 {record.vehicle_class} {record.class_conf:.2f}",
                        (max(2, x1), max(16, y1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (25, 25, 25), 1, cv2.LINE_AA)
        if record.plate_box_xyxy:
            x1, y1, x2, y2 = (int(round(value)) for value in record.plate_box_xyxy)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 165, 255), 2, cv2.LINE_AA)
            text = record.raw_text or record.plate_text or ""
            confidence = record.snapshot_score if record.snapshot_score is not None else record.vote_score
            if text:
                label = f"M3 {text} {confidence:.2f}"
                cv2.putText(image, label, (max(2, x1), max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (15, 15, 15), 3, cv2.LINE_AA)
                cv2.putText(image, label, (max(2, x1), max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (80, 255, 80), 1, cv2.LINE_AA)
    title = f"{split.upper()} | {len(output.vehicles)} tracks"
    cv2.rectangle(image, (0, 0), (width, min(36, height)), (18, 28, 43), cv2.FILLED)
    cv2.putText(image, title[:120], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA)
    out = QUALITATIVE / f"{split}_{index:02d}.jpg"
    return bool(cv2.imwrite(str(out), image, [cv2.IMWRITE_JPEG_QUALITY, 92]))


def _generate_qualitative(provider: str) -> dict[str, Any]:
    from demo.engine import DemoEngine
    from demo.registry import selection_from_preset

    test_dir = ROOT / "data/m1_day_night_balanced/images/test"
    day = [p for p in sorted(test_dir.glob("day_*"))
           if (preview := cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_8)) is not None
           and preview.mean() >= 65]
    night = [p for p in sorted(test_dir.glob("night_*"))
             if (preview := cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_8)) is not None
             and preview.mean() >= 24]
    if len(day) < 2 or len(night) < 2:
        raise ValueError(f"Missing day/night examples in {test_dir}")
    selection = selection_from_preset(
        "yolo_ppocr", weights_dir=ROOT / "weights", provider=provider,
        m1_model_path=ROOT / "weights/vehicle_yolo11n.onnx",
        m2_model_path=ROOT / "weights/plate_yolo11n.onnx",
        m3_model_path=ROOT / "weights/plate_rec_ppocrv5.onnx",
        m1_conf=0.35, m2_conf=0.40, single_image_mode=True,
    )
    engine = DemoEngine()
    providers = engine.load(selection)
    made: list[str] = []
    try:
        for split, paths in (("day", _sample_indices(day, 2)), ("night", _sample_indices(night, 2))):
            for index, path in enumerate(paths, start=1):
                if _draw_qualitative(engine, path, split, index):
                    made.append(f"{split}_{index:02d}.jpg")
    finally:
        engine.close()
    return {"files": made, "count": len(made), "models": providers["models"], "providers": providers.get("model_providers", {})}


def _predict_ocr(weights: Path, arch: str, records: list[tuple[Path, str, str | None]], provider: str) -> list[str]:
    from copy import deepcopy
    from edge_alpr.config import load_config
    from edge_alpr.plate.ocr import PlateRecognizer
    from scripts.eval.eval_models import _ocr_layout

    loaded = load_config(ROOT / "configs/config.yaml", ROOT / "configs/plate_rules.yaml")
    cfg = deepcopy(loaded.inference)
    cfg["runtime"]["provider"] = provider
    cfg["m3"]["arch"] = arch
    cfg["m3"]["model_path"] = str(weights)
    recognizer = PlateRecognizer(cfg, model_path=weights)
    predictions: list[str] = []
    try:
        for start in range(0, len(records), 32):
            chunk = records[start:start + 32]
            images = []
            for path, _truth, layout in chunk:
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Could not decode OCR test crop: {path}")
                images.append((image, _ocr_layout(layout, image.shape[:2], "aspect")))
            predictions.extend(str(result.clean_text or result.raw_text or "") for result in recognizer.recognize_batch(images))
    finally:
        close = getattr(getattr(recognizer, "backend", None), "close", None)
        if callable(close):
            close()
    return predictions


def _write_wrong_crop(image: np.ndarray, lines_top: list[str], bottom: str, target: Path) -> None:
    scale = 0.56
    thickness = 1
    texts = [*lines_top, bottom]
    width = max(image.shape[1], max(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] for text in texts) + 20)
    crop = image
    if crop.shape[1] > width:
        crop = cv2.resize(crop, (width, max(1, round(crop.shape[0] * width / crop.shape[1]))), interpolation=cv2.INTER_AREA)
    crop_x = np.full((crop.shape[0], width, 3), 20, dtype=np.uint8)
    crop_x[:, :crop.shape[1]] = crop
    band_h = 30
    header = np.full((band_h * len(lines_top), width, 3), (34, 42, 58), dtype=np.uint8)
    footer = np.full((band_h, width, 3), (34, 42, 58), dtype=np.uint8)
    for index, text in enumerate(lines_top):
        cv2.putText(header, text, (8, 21 + index * band_h), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    cv2.putText(footer, bottom, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, scale, (125, 255, 165), thickness, cv2.LINE_AA)
    output = np.concatenate((header, crop_x, footer), axis=0)
    cv2.imwrite(str(target), output, [cv2.IMWRITE_JPEG_QUALITY, 94])


def _generate_wrong_crops(provider: str, maximum: int) -> dict[str, Any]:
    from scripts.eval.eval_models import _read_ocr_manifest

    list_path = ROOT / "data/m3_dataset_vlm/test_m2_list.txt"
    if not list_path.is_file():
        return {"count": 0, "reason": f"missing {list_path}"}
    records = _read_ocr_manifest(list_path, ROOT)
    pp_path = ROOT / "weights/plate_rec_ppocrv5.onnx"
    lpr_path = ROOT / "weights/plate_rec_lprnet.onnx"
    pp_predictions = _predict_ocr(pp_path, "ppocr", records, provider)
    lpr_predictions = _predict_ocr(lpr_path, "lprnet", records, provider)
    examples = ROOT / "tmp" / "bao-cao-unused" / "wrong_images"
    examples.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for index, ((image_path, truth, _layout), pp_text, lpr_text) in enumerate(zip(records, pp_predictions, lpr_predictions), start=1):
        if pp_text == truth and lpr_text == truth:
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        target = examples / f"wrong_{len(rows) + 1:03d}_{image_path.stem}.jpg"
        _write_wrong_crop(image, [f"GT: {truth}", f"PP-OCRv5: {pp_text or '<empty>'}"], f"LPRNet: {lpr_text or '<empty>'}", target)
        rows.append({"source": str(image_path), "gt": truth, "ppocr": pp_text, "lprnet": lpr_text,
                     "artifact": target.relative_to(ROOT).as_posix()})
        if len(rows) >= maximum:
            break
    index_path = WRONG / "index.csv"
    with index_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=("source", "gt", "ppocr", "lprnet", "artifact"))
        writer.writeheader()
        writer.writerows(rows)
    return {"count": len(rows), "limit": maximum, "samples": len(records), "index": str(index_path.relative_to(ROOT))}


def generate(provider: str, maximum_wrong: int, skip_runtime_samples: bool) -> dict[str, Any]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    QUALITATIVE.mkdir(parents=True, exist_ok=True)
    WRONG.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install report extras with: pip install -e '.[report]'") from exc
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 11, "axes.labelsize": 9})
    # Figure 1 is maintained in report/project/pics/pipeline.drawio and exported by Draw.io.
    figures = _plot_training(plt) + _plot_model_comparisons(plt)
    figures += _plot_confusion_matrices(plt)
    # Match the original standalone pipeline figures without changing other plots.
    with plt.rc_context({"axes.titlesize": "large", "axes.labelsize": "medium"}):
        figures += _plot_pipeline(plt)
    runtime = {"qualitative": None, "wrong_ocr_crops": None}
    if not skip_runtime_samples:
        runtime["qualitative"] = _generate_qualitative(provider)
        runtime["wrong_ocr_crops"] = _generate_wrong_crops(provider, maximum_wrong)
    figures.extend(_plot_qualitative_grid(plt))
    tables = _write_tables()
    return {"provider": provider, "figure_dpi": 300, "figures": figures, "tables": tables, **runtime}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("cuda", "cpu", "auto"), default="cuda")
    parser.add_argument("--max-wrong", type=int, default=30)
    parser.add_argument("--skip-runtime-samples", action="store_true", help="Only regenerate plots from collected metrics")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_wrong < 0:
        raise SystemExit("--max-wrong must be non-negative")
    result = generate(args.provider, args.max_wrong, args.skip_runtime_samples)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
