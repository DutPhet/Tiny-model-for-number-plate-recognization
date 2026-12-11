"""Generate measured training/model/pipeline figures and qualitative report assets."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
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
QUALITATIVE = FIGURES / "qualitative_samples"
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

    m1_specs = (
        ("YOLO11n · day", "m1_yolo_day.json"),
        ("D-FINE-N · day", "m1_dfine_day.json"),
        ("YOLO11n · day/night", "m1_yolo_mixed.json"),
        ("D-FINE-N · day/night", "m1_dfine_mixed.json"),
    )
    m1_docs = [(title, matrix_data(METRICS / filename)) for title, filename in m1_specs]
    m1_docs = [(title, item) for title, item in m1_docs if item is not None]
    if m1_docs:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
        image = None
        for ax, (title, item) in zip(axes.flat, m1_docs):
            assert item is not None
            labels, counts, normalized = item
            image = draw(ax, labels, counts, normalized, title)
        if image is not None:
            fig.colorbar(image, ax=list(axes.flat), label="Row-normalized (%)", shrink=0.78)
        fig.suptitle("M1 ONNX Runtime confusion matrices")
        _save_figure(plt, fig, "cm_m1_vehicle.png")
        made.append("cm_m1_vehicle.png")

    m2_data = matrix_data(METRICS / "m2_yolo_val.json")
    if m2_data is not None:
        labels, counts, normalized = m2_data
        fig, ax = plt.subplots(figsize=(6.8, 5.6), constrained_layout=True)
        image = draw(ax, labels, counts, normalized, "M2 YOLO11n · validation")
        fig.colorbar(image, ax=ax, label="Row-normalized (%)", shrink=0.82)
        fig.suptitle("M2 ONNX Runtime confusion matrix")
        _save_figure(plt, fig, "cm_m2_plate.png")
        made.append("cm_m2_plate.png")
    return made


def _plot_training(plt: Any) -> list[str]:
    made: list[str] = []
    yolo_path = ROOT / "runs/train/m1_vehicle_yolo11n/results.csv"
    m2_path = ROOT / "runs/train/m2_plate_yolo11n/results.csv"
    dfine_doc = _load_json(ROOT / "runs/train/m1_vehicle_dfine_n/train_metrics.json") or {}
    lpr_doc = _load_json(ROOT / "runs/train/m3_plate_lprnet/train_metrics.json") or {}
    pp_log = ROOT / "runs/train/m3_plate_ppocrv5/train.log"

    def read_csv(path: Path) -> list[dict[str, str]]:
        if not path.is_file():
            return []
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    yolo = read_csv(yolo_path)
    dfine = dfine_doc.get("history", [])
    if yolo or dfine:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        if yolo:
            epochs = [int(float(row["epoch"])) for row in yolo]
            loss = [sum(float(row.get(key, 0) or 0) for key in ("train/box_loss", "train/cls_loss", "train/dfl_loss")) for row in yolo]
            axes[0].plot(epochs, loss, label="YOLO11n train loss", color="#3274a1")
            axes[1].plot(epochs, [100 * float(row["metrics/mAP50(B)"]) for row in yolo], label="YOLO11n val mAP50", color="#3274a1")
        if dfine:
            epochs = [int(row.get("epoch", index + 1)) for index, row in enumerate(dfine)]
            axes[0].plot(epochs, [float(row.get("train_loss", np.nan)) for row in dfine], label="D-FINE train loss", color="#e1812c")
            axes[1].plot(epochs, [100 * float(row.get("validation", {}).get("map50", np.nan)) for row in dfine], label="D-FINE val mAP50", color="#e1812c")
        axes[0].set(title="M1 training loss", xlabel="Epoch", ylabel="Loss (YOLO loss components summed)")
        axes[1].set(title="M1 validation mAP50", xlabel="Epoch", ylabel="mAP50 (%)")
        for ax in axes:
            ax.grid(alpha=0.25)
            ax.legend()
        _save_figure(plt, fig, "train_m1_convergence.png")
        made.append("train_m1_convergence.png")

    m2 = read_csv(m2_path)
    if m2:
        epochs = [int(float(row["epoch"])) for row in m2]
        loss = [sum(float(row.get(key, 0) or 0) for key in ("train/box_loss", "train/cls_loss", "train/dfl_loss")) for row in m2]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        axes[0].plot(epochs, loss, color="#3274a1")
        axes[0].set(title="M2 training loss", xlabel="Epoch", ylabel="Loss (YOLO components summed)")
        axes[1].plot(epochs, [100 * float(row["metrics/mAP50(B)"]) for row in m2], color="#55a868")
        axes[1].set(title="M2 validation mAP50", xlabel="Epoch", ylabel="mAP50 (%)")
        for ax in axes:
            ax.grid(alpha=0.25)
        _save_figure(plt, fig, "train_m2_convergence.png")
        made.append("train_m2_convergence.png")

    lpr_history = lpr_doc.get("history", [])
    pp_rows: dict[int, list[tuple[int, float, float, float, float]]] = {}
    if pp_log.is_file():
        pattern = re.compile(
            r"epoch:\s*\[(\d+)/(\d+)\].*?global_step:\s*(\d+).*?"
            r"acc:\s*([0-9.]+),\s*norm_edit_dis:\s*([0-9.]+),\s*"
            r"CTCLoss:\s*([0-9.]+).*?\bloss:\s*([0-9.]+)"
        )
        for line in pp_log.read_text(encoding="utf-8", errors="replace").splitlines():
            match = pattern.search(line)
            if match:
                epoch, _total, step = int(match[1]), int(match[2]), int(match[3])
                pp_rows.setdefault(epoch, []).append((step, float(match[7]), float(match[4]), float(match[5]), float(match[6])))
    pp = [max(rows, key=lambda row: row[0]) for _epoch, rows in sorted(pp_rows.items())]
    if lpr_history or pp:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        if lpr_history:
            lpr_epochs = [int(row.get("epoch", i + 1)) for i, row in enumerate(lpr_history)]
            axes[0].plot(lpr_epochs, [float(row.get("train_loss", np.nan)) for row in lpr_history], label="LPRNet train loss", color="#3274a1")
            axes[1].plot(lpr_epochs, [100 * float(row.get("validation", {}).get("overall", {}).get("exact_match", 0)) for row in lpr_history], label="LPRNet val exact match", color="#3274a1")
            axes[1].plot(lpr_epochs, [100 * float(row.get("validation", {}).get("overall", {}).get("cer", 0)) for row in lpr_history], label="LPRNet val CER", color="#c44e52", linestyle="--")
        if pp:
            pp_epochs = sorted(pp_rows)
            axes[0].plot(pp_epochs, [row[1] for row in pp], label="PP-OCRv5 last logged loss", color="#e1812c")
            axes[1].plot(pp_epochs, [100 * row[2] for row in pp], label="PP-OCRv5 last logged batch acc", color="#55a868")
            axes[1].plot(pp_epochs, [100 * (1.0 - row[3]) for row in pp], label="PP-OCRv5 1 - norm edit distance", color="#8172b2", linestyle=":")
        axes[0].set(title="M3 training loss", xlabel="Epoch", ylabel="Loss")
        axes[1].set(title="M3 recognition progress", xlabel="Epoch", ylabel="Percent (%)")
        for ax in axes:
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        _save_figure(plt, fig, "train_m3_convergence.png")
        made.append("train_m3_convergence.png")
    return made


def _plot_model_comparisons(plt: Any) -> list[str]:
    made: list[str] = []
    yolo = _load_json(METRICS / "m1_yolo_day.json")
    dfine = _load_json(METRICS / "m1_dfine_day.json")
    if yolo and dfine:
        rows = [yolo["metrics"], dfine["metrics"]]
        names = ["YOLO11n Gemini day/night", "D-FINE-N"]
        colors = ["#3274a1", "#e1812c"]
        fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
        x = np.arange(2)
        axes[0, 0].bar(x - 0.18, [100 * row["map50"] for row in rows], 0.36, label="mAP50", color=colors)
        axes[0, 0].bar(x + 0.18, [100 * row["map50_95"] for row in rows], 0.36, label="mAP50:95", color=["#86b7d6", "#f2b47f"])
        axes[0, 0].set(title="Aggregate detection AP", ylabel="AP (%)")
        axes[0, 0].set_xticks(x, ["YOLO11n", "D-FINE-N"])
        axes[0, 0].legend()
        class_names = list(rows[0].get("per_class", {}))
        width = 0.36
        for i, row in enumerate(rows):
            values = [100 * float(row.get("per_class", {}).get(name, {}).get("ap50", 0)) for name in class_names]
            axes[0, 1].bar(np.arange(len(class_names)) + (i - 0.5) * width, values, width, label=names[i], color=colors[i])
        axes[0, 1].set(title="AP50 by vehicle class", ylabel="AP50 (%)")
        axes[0, 1].set_xticks(np.arange(len(class_names)), class_names, rotation=15)
        axes[0, 1].legend(fontsize=8)
        axes[1, 0].bar(x - 0.18, [100 * row["precision"] for row in rows], 0.36, label="Precision")
        axes[1, 0].bar(x + 0.18, [100 * row["recall"] for row in rows], 0.36, label="Recall")
        axes[1, 0].set(title="Precision and recall at conf=0.35", ylabel="Percent (%)")
        axes[1, 0].set_xticks(x, ["YOLO11n", "D-FINE-N"])
        axes[1, 0].legend()
        axes[1, 1].bar(x - 0.18, [row["weights_mb"] for row in rows], 0.36, label="Model size (MiB)")
        axes[1, 1].set(title="Model size and val median latency", ylabel="MiB")
        for index, row in enumerate(rows):
            axes[1, 1].text(index - 0.18, row["weights_mb"], f"{row['latency_ms']['p50']:.1f} ms", ha="center", va="bottom", fontsize=8)
        axes[1, 1].set_xticks(x, ["YOLO11n", "D-FINE-N"])
        for ax in axes.flat:
            ax.grid(axis="y", alpha=0.22)
        _save_figure(plt, fig, "m1_model_comparison.png")
        made.append("m1_model_comparison.png")

    pp = _load_json(METRICS / "m3_ppocr_val.json")
    lpr = _load_json(METRICS / "m3_lprnet_val.json")
    pp_test = _load_json(METRICS / "m3_ppocr_test.json")
    lpr_test = _load_json(METRICS / "m3_lprnet_test.json")
    docs = [("PP val", pp), ("LPR val", lpr)]
    docs.extend((label, doc) for label, doc in (("PP test", pp_test), ("LPR test", lpr_test)) if doc)
    if len(docs) >= 2:
        rows = [doc["metrics"] for _label, doc in docs]
        labels = [f"{label}\n(n={row['sample_count']})" for (label, _doc), row in zip(docs, rows)]
        x = np.arange(len(rows))
        fig, axes = plt.subplots(1, 4, figsize=(max(9.5, 3.2 * len(rows)), 3.8), constrained_layout=True)
        columns = [
            ("Exact match", [100 * row["exact_match_accuracy"] for row in rows], "%"),
            ("Character error rate", [100 * row["cer"] for row in rows], "%"),
            ("VN rule valid", [100 * row["regex_valid_rate"] for row in rows], "%"),
            ("Median inference latency", [row["latency_ms"]["p50"] for row in rows], "ms"),
        ]
        for ax, (title, values, unit) in zip(axes, columns):
            palette = ["#86b7d6", "#f2b47f", "#3274a1", "#e1812c"]
            ax.bar(x, values, color=palette[:len(rows)])
            ax.set(title=title, ylabel=unit)
            ax.set_xticks(x, labels, rotation=18)
            ax.grid(axis="y", alpha=0.22)
        _save_figure(plt, fig, "m3_model_comparison.png")
        made.append("m3_model_comparison.png")
    return made


def _plot_qualitative_grid(plt: Any) -> list[str]:
    files = [QUALITATIVE / f"{split}_{index:02d}.jpg" for split in ("day", "night") for index in range(1, 7)]
    if not all(path.is_file() for path in files):
        return []
    fig, axes = plt.subplots(3, 4, figsize=(12, 8), constrained_layout=True)
    for index, (ax, path) in enumerate(zip(axes.flat, files)):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            ax.axis("off")
            continue
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(path.stem.replace("_", " "), fontsize=8)
        ax.axis("off")
    fig.suptitle("Traffic inference samples — 6 day / 6 night", fontsize=12)
    _save_figure(plt, fig, "qualitative_grid.png")
    return ["qualitative_grid.png"]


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
    bottom = np.zeros(len(results), dtype=np.float64)
    for stage in stages:
        values = np.array([
            float(row.get("stage_latency_ms", {}).get(stage,
                  row.get("stage_latency_ms", {}).get("tracker", {})).get("mean", 0.0))
            for row in results
        ])
        axes[0].bar(x, values, bottom=bottom, label=stage, color=colors[stage])
        bottom += values
    total = np.array([float(row.get("latency_ms", {}).get("mean", 0.0)) for row in results])
    other = np.maximum(total - bottom, 0.0)
    if np.any(other > 0):
        axes[0].bar(x, other, bottom=bottom, label="other", color="#8172b2")
    axes[0].set(title="Mean stage latency (crowded clip)", ylabel="Milliseconds / frame")
    axes[0].set_xticks(x, names, rotation=12)
    axes[0].legend(ncol=2)
    axes[1].bar(x, [float(row.get("fps", 0.0)) for row in results], color=["#3274a1", "#e1812c", "#55a868", "#c44e52"])
    axes[1].set(title="Pipeline throughput", ylabel="FPS")
    axes[1].set_xticks(x, names, rotation=12)
    for ax in axes:
        ax.grid(axis="y", alpha=0.22)
    _save_figure(plt, fig, "pipeline_latency_matrix.png")
    return ["pipeline_latency_matrix.png"]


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
    for split, suffix in (("day_val", "day"), ("day_night_val", "mixed")):
        for model, stem in (("YOLO11n Gemini day/night", "m1_yolo"), ("D-FINE-N", "m1_dfine")):
            doc = _load_json(METRICS / f"{stem}_{suffix}.json")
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
        write("m1_day_mixed_validation.csv", m1_rows, m1_fields)
        markdown = ["# M1 validation: day and day/night", "", "| " + " | ".join(m1_fields) + " |",
                    "|" + "|".join("---" for _ in m1_fields) + "|"]
        for row in m1_rows:
            markdown.append("| " + " | ".join("—" if row.get(key) is None else (f"{row[key]:.4f}" if isinstance(row[key], float) else str(row[key])) for key in m1_fields) + " |")
        (table_dir / "m1_day_mixed_validation.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
        made.append("m1_day_mixed_validation.md")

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
                            "latency_p95_ms": metrics.get("latency_ms", {}).get("p95")})
    m3_fields = ("split", "model", "samples", "exact_match", "cer", "regex_valid_rate", "latency_p50_ms", "latency_p95_ms")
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
                         "tracker_mean_ms": stages.get("track", {}).get("mean"),
                         "m2_mean_ms": stages.get("m2", {}).get("mean"),
                         "m3_mean_ms": stages.get("m3", {}).get("mean")})
        write("pipeline_latency_matrix.csv", rows,
              ("configuration", "provider", "frames", "fps", "latency_p50_ms", "latency_p95_ms",
               "m1_mean_ms", "tracker_mean_ms", "m2_mean_ms", "m3_mean_ms"))
    return made


def _sample_indices(paths: list[Path], count: int) -> list[Path]:
    if not paths:
        return []
    indices = np.linspace(0, len(paths) - 1, min(count, len(paths))).round().astype(int)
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
    title = f"{split.upper()} | {path.name} | {len(output.vehicles)} tracks"
    cv2.rectangle(image, (0, 0), (width, min(36, height)), (18, 28, 43), cv2.FILLED)
    cv2.putText(image, title[:120], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA)
    out = QUALITATIVE / f"{split}_{index:02d}.jpg"
    return bool(cv2.imwrite(str(out), image, [cv2.IMWRITE_JPEG_QUALITY, 92]))


def _generate_qualitative(provider: str) -> dict[str, Any]:
    from demo.engine import DemoEngine
    from demo.registry import selection_from_preset

    day_dir = ROOT / "data/m1_dataset_gemini/images/test"
    night_dir = ROOT / "data/m1_night_gemini/images/test"
    day = sorted(path for path in day_dir.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"}) if day_dir.is_dir() else []
    night = sorted(path for path in night_dir.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"}) if night_dir.is_dir() else []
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
        for split, paths in (("day", _sample_indices(day, 6)), ("night", _sample_indices(night, 6))):
            for index, path in enumerate(paths, start=1):
                if _draw_qualitative(engine, path, split, index):
                    made.append(f"{split}_{index:02d}.jpg")
    finally:
        engine.close()
    return {"files": made, "count": len(made), "models": providers["models"], "providers": providers.get("model_providers", {})}


def _predict_ocr(weights: Path, arch: str, records: list[tuple[Path, str, str]], provider: str) -> list[str]:
    from copy import deepcopy
    from edge_alpr.config import load_config
    from edge_alpr.plate.ocr import PlateRecognizer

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
                images.append((image, layout))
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
    for path in WRONG.glob("wrong_*.jpg"):
        path.unlink()
    rows: list[dict[str, str]] = []
    for index, ((image_path, truth, _layout), pp_text, lpr_text) in enumerate(zip(records, pp_predictions, lpr_predictions), start=1):
        if pp_text == truth and lpr_text == truth:
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        target = WRONG / f"wrong_{len(rows) + 1:03d}_{image_path.stem}.jpg"
        _write_wrong_crop(image, [f"GT: {truth}", f"PP-OCRv5: {pp_text or '<empty>'}"], f"LPRNet: {lpr_text or '<empty>'}", target)
        rows.append({"source": str(image_path), "gt": truth, "ppocr": pp_text, "lprnet": lpr_text, "artifact": target.name})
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
    figures = _plot_training(plt) + _plot_model_comparisons(plt) + _plot_confusion_matrices(plt) + _plot_pipeline(plt)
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
