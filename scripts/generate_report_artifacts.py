"""Build comparison tables and optional publication-ready figures from metric JSON."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

INPUTS = (
    "m1_yolo", "m1_dfine", "m3_ppocr", "m3_lprnet", "m2", "m4", "e2e_matrix", "benchmark",
)


def _read_optional(path: Path | None, label: str, warnings: list[str]) -> dict[str, Any] | None:
    if path is None:
        return None
    if not path.is_file():
        warnings.append(f"{label}: file not found: {path}")
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        warnings.append(f"{label}: could not read JSON: {exc}")
        return None
    if not isinstance(value, dict):
        warnings.append(f"{label}: JSON root is not an object")
        return None
    return value


def _metrics(document: dict[str, Any] | None) -> dict[str, Any] | None:
    if document is None:
        return None
    nested = document.get("metrics")
    return nested if isinstance(nested, dict) else document


def _write_comparison(
    rows: list[dict[str, Any]], *, title: str, out_dir: Path, stem: str, columns: Sequence[str],
) -> list[Path]:
    if not rows:
        return []
    csv_path = out_dir / f"{stem}.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    md_path = out_dir / f"{stem}.md"
    md = [f"# {title}", "", "| " + " | ".join(columns) + " |",
          "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        md.append("| " + " | ".join(_display(row.get(key)) for key in columns) + " |")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return [md_path, csv_path]


def _display(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _m1_row(name: str, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": name,
        "mAP@0.5": result.get("map50"),
        "mAP@0.5:0.95": result.get("map50_95"),
        "precision": result.get("precision"),
        "recall": result.get("recall"),
        "F1": result.get("f1"),
        "weights_mb": result.get("weights_mb"),
        "latency_mean_ms": result.get("latency_ms", {}).get("mean"),
    }


def _m3_row(name: str, result: dict[str, Any]) -> dict[str, Any]:
    layouts = result.get("layout_metrics", {})
    return {
        "model": name,
        "exact_match_accuracy": result.get("exact_match_accuracy"),
        "CER": result.get("cer"),
        "regex_valid_rate": result.get("regex_valid_rate"),
        "1line_exact_match": layouts.get("plate_1line", {}).get("exact_match_accuracy"),
        "1line_CER": layouts.get("plate_1line", {}).get("cer"),
        "2line_exact_match": layouts.get("plate_2line", {}).get("exact_match_accuracy"),
        "2line_CER": layouts.get("plate_2line", {}).get("cer"),
        "weights_mb": result.get("weights_mb"),
        "latency_mean_ms": result.get("latency_ms", {}).get("mean"),
    }


def _e2e_rows(document: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not document:
        return []
    results = document.get("results", [])
    if not isinstance(results, list):
        return []
    return [{
        "configuration": row.get("configuration", row.get("name", "unknown")),
        "plate_precision": row.get("final_voted_plate_precision"),
        "plate_recall": row.get("final_voted_plate_recall"),
        "plate_F1": row.get("final_voted_plate_f1"),
        "plate_exact_match_rate": row.get("plate_exact_match_rate"),
        "vehicle_class_accuracy": row.get("vehicle_class_accuracy"),
        "fps": row.get("fps"),
        "latency_p95_ms": row.get("frame_latency_ms", {}).get("p95"),
        "count_abs_error": row.get("count_abs_error"),
    } for row in results if isinstance(row, dict)]


def _stage_rows(
    e2e: dict[str, Any] | None, benchmark: dict[str, Any] | None,
) -> list[tuple[str, dict[str, Any]]]:
    """Collect only named runtime stages, excluding aggregate totals and other metrics."""
    stage_names = {"m1", "track", "tracker", "m2", "m3", "m4", "reader", "unwrap"}
    rows: list[tuple[str, dict[str, Any]]] = []
    for source_name, document in (("E2E", e2e), ("Benchmark", benchmark)):
        for row in (document or {}).get("results", []):
            raw_stages = row.get("stage_latency_ms", {})
            if not isinstance(raw_stages, dict):
                continue
            stages = {
                str(stage): value for stage, value in raw_stages.items()
                if str(stage).lower() in stage_names and str(stage).lower() != "total"
                and isinstance(value, dict)
            }
            if stages:
                rows.append((
                    f"{source_name}: {row.get('configuration', row.get('model', 'pipeline'))}",
                    stages,
                ))
    return rows


def _plots(
    figures_dir: Path,
    model_results: dict[str, dict[str, Any] | None],
    e2e: dict[str, Any] | None,
    benchmark: dict[str, Any] | None,
    warnings: list[str],
) -> list[str]:
    if not any(model_results.values()) and not e2e and not benchmark:
        return []
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.append("matplotlib is unavailable; skipped figures")
        return []
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 12, "axes.labelsize": 10})
    made: list[str] = []

    m1_models = (
        ("m1_yolo", "YOLO11n", "#3274a1"),
        ("m1_dfine", "D-FINE-N", "#e1812c"),
    )
    m1_results = [(key, label, color, model_results.get(key))
                  for key, label, color in m1_models if model_results.get(key)]
    class_names: list[str] = []
    for _key, _label, _color, result in m1_results:
        for class_name in result.get("per_class", {}):
            if class_name not in class_names:
                class_names.append(class_name)
    if class_names and m1_results:
        fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
        x = np.arange(len(class_names))
        width = 0.8 / len(m1_results)
        for index, (_key, label, color, result) in enumerate(m1_results):
            values = [
                100.0 * float(result.get("per_class", {}).get(class_name, {}).get("ap50", 0.0))
                for class_name in class_names
            ]
            offset = (index - (len(m1_results) - 1) / 2) * width
            ax.bar(x + offset, values, width, label=label, color=color)
        ax.set_xticks(x, class_names)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Vehicle class")
        ax.set_ylabel("AP@0.5 (%)")
        ax.set_title("M1 per-class AP comparison")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(figures_dir / "m1_per_class_ap.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        made.append("m1_per_class_ap.png")

    m3_rows = [(name, result.get("layout_metrics", {})) for name in ("m3_ppocr", "m3_lprnet")
               if (result := model_results.get(name)) and result.get("layout_metrics")]
    if m3_rows:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
        layouts = ("plate_1line", "plate_2line")
        x = np.arange(len(layouts))
        for index, (name, values) in enumerate(m3_rows):
            offset = (index - (len(m3_rows) - 1) / 2) * 0.34
            axes[0].bar(x + offset, [100 * float(values.get(layout, {}).get("exact_match_accuracy", 0.0)) for layout in layouts],
                        0.32, label=name)
            axes[1].bar(x + offset, [100 * float(values.get(layout, {}).get("cer", 0.0)) for layout in layouts],
                        0.32, label=name)
        axes[0].set_title("Exact match by plate layout")
        axes[0].set_ylabel("Accuracy (%)")
        axes[1].set_title("Character error rate by layout")
        axes[1].set_ylabel("CER (%)")
        for ax in axes:
            ax.set_xticks(x, layouts)
            ax.legend()
            ax.grid(axis="y", alpha=0.2)
        fig.savefig(figures_dir / "m3_layout_comparison.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        made.append("m3_layout_comparison.png")

    e2e_rows = _e2e_rows(e2e)
    valid_e2e_points = []
    for row in e2e_rows:
        try:
            accuracy = float(row.get("plate_exact_match_rate"))
            fps = float(row.get("fps"))
        except (TypeError, ValueError):
            continue
        if np.isfinite(accuracy) and np.isfinite(fps) and 0.0 <= accuracy <= 1.0 and fps > 0.0:
            valid_e2e_points.append((row, fps, accuracy))
    if valid_e2e_points:
        fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
        for row, fps, accuracy in valid_e2e_points:
            ax.scatter(fps, accuracy * 100.0, s=70)
            ax.annotate(str(row["configuration"]), (fps, accuracy * 100.0), xytext=(5, 5), textcoords="offset points")
        ax.set_xlabel("FPS")
        ax.set_ylabel("Plate exact match rate (%)")
        ax.set_title("E2E throughput and plate accuracy")
        ax.grid(alpha=0.25)
        fig.savefig(figures_dir / "e2e_pareto_fps_accuracy.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        made.append("e2e_pareto_fps_accuracy.png")

    stage_rows = _stage_rows(e2e, benchmark)
    if stage_rows:
        stages = sorted({stage for _name, values in stage_rows for stage in values})
        fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(stage_rows)), 5), constrained_layout=True)
        x = np.arange(len(stage_rows))
        bottom = np.zeros(len(stage_rows), dtype=np.float64)
        for stage in stages:
            values = np.asarray([float(row.get(stage, {}).get("mean", 0.0) or 0.0) for _name, row in stage_rows])
            ax.bar(x, values, bottom=bottom, label=stage)
            bottom += values
        ax.set_xticks(x, [name for name, _values in stage_rows], rotation=25, ha="right")
        ax.set_ylabel("Mean stage latency (ms)")
        ax.set_title("E2E stage latency")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(figures_dir / "e2e_stage_latency.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        made.append("e2e_stage_latency.png")
    return made


def generate(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir).expanduser().resolve()
    tables_dir, figures_dir = out_dir / "tables", out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    documents = {key: _read_optional(getattr(args, key), key, warnings) for key in INPUTS}
    model_results = {key: _metrics(documents[key]) for key in INPUTS[:6]}
    table_files: list[str] = []

    m1_rows = [_m1_row(label, model_results[key]) for key, label in (("m1_yolo", "YOLO11n"), ("m1_dfine", "D-FINE-N")) if model_results[key]]
    table_files.extend(path.name for path in _write_comparison(
        m1_rows, title="M1 detector comparison", out_dir=tables_dir, stem="m1_comparison",
        columns=("model", "mAP@0.5", "mAP@0.5:0.95", "precision", "recall", "F1", "weights_mb", "latency_mean_ms"),
    ))
    m3_rows = [_m3_row(label, model_results[key]) for key, label in (("m3_ppocr", "PP-OCRv5"), ("m3_lprnet", "LPRNet")) if model_results[key]]
    table_files.extend(path.name for path in _write_comparison(
        m3_rows, title="M3 OCR comparison", out_dir=tables_dir, stem="m3_comparison",
        columns=("model", "exact_match_accuracy", "CER", "regex_valid_rate", "1line_exact_match", "1line_CER",
                 "2line_exact_match", "2line_CER", "weights_mb", "latency_mean_ms"),
    ))
    e2e_rows = _e2e_rows(documents["e2e_matrix"])
    table_files.extend(path.name for path in _write_comparison(
        e2e_rows, title="End-to-end 2×2 experiment matrix", out_dir=tables_dir, stem="e2e_2x2_matrix",
        columns=("configuration", "plate_precision", "plate_recall", "plate_F1", "plate_exact_match_rate",
                 "vehicle_class_accuracy", "fps", "latency_p95_ms", "count_abs_error"),
    ))

    if not args.no_plots:
        figures = _plots(figures_dir, model_results, documents["e2e_matrix"], documents["benchmark"], warnings)
    else:
        figures = []
        warnings.append("plots disabled by --no-plots")
    summary = ["# Edge ALPR v5.1 — Evaluation Summary", "", f"Generated: {__import__('datetime').datetime.now().astimezone().isoformat()}", ""]
    summary.append("## Available evaluation results")
    for key in INPUTS:
        document = documents[key]
        if document is None:
            continue
        summary.append(f"- **{key}**: `{getattr(args, key)}`")
    if not any(documents.values()):
        summary.append("No input metrics were supplied; tables and figures were skipped.")
    available_metrics = {key: _metrics(documents[key]) for key in INPUTS[:6] if documents[key] is not None}
    if available_metrics:
        summary.extend(["", "## Per-model metrics"])
        metric_keys = (
            "map50", "map50_95", "precision", "recall", "f1", "recall_iou30", "recall_iou50", "fnr_iou50",
            "exact_match_accuracy", "cer", "regex_valid_rate", "top1_accuracy", "macro_f1", "weighted_f1",
            "weights_mb", "latency_ms",
        )
        for key, result in available_metrics.items():
            values = {name: result[name] for name in metric_keys if name in result}
            if values:
                summary.extend([f"### {key}", "", "```json", json.dumps(values, ensure_ascii=False, indent=2), "```", ""])
    if documents["benchmark"] is not None:
        benchmark = documents["benchmark"]
        summary.extend(["", "## Benchmark environment", "", "```json",
                        json.dumps({"environment": benchmark.get("environment"),
                                    "selected_provider": benchmark.get("selected_provider"),
                                    "weights_total_mb": benchmark.get("weights_total_mb"),
                                    "warmup": benchmark.get("warmup"),
                                    "frames": benchmark.get("frames", benchmark.get("frames_per_case"))},
                                   ensure_ascii=False, indent=2), "```", ""])
    summary.extend(["", "## Tables"])
    summary.extend(f"- [`{name}`]({name})" for name in table_files if name.endswith(".md"))
    summary.extend(["", "## Figures"])
    summary.extend(f"- ![{name}](../figures/{name})" for name in figures)
    if not figures:
        summary.append("No figures were generated.")
    if warnings:
        summary.extend(["", "## Warnings", *[f"- {item}" for item in warnings]])
    summary_path = out_dir / "tables" / "summary_report.md"
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    return {"out_dir": str(out_dir), "tables": table_files, "figures": figures,
            "summary_report": str(summary_path), "warnings": warnings}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in INPUTS:
        option = "--" + name.replace("_", "-")
        parser.add_argument(option, dest=name, type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = generate(args)
    except Exception as exc:
        print(f"generate_report_artifacts: {exc}", file=sys.stderr)
        return 2
    for warning in result["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    print(f"Wrote {len(result['tables'])} table files and {len(result['figures'])} figures under {result['out_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
