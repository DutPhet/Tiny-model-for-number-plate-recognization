"""Generate 300-DPI figures, report tables, and a Markdown technical summary."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval.common import ensure_report_dirs, resolve_repo_path, utc_now


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Vẽ biểu đồ và tổng hợp reports/REPORT_SUMMARY.md từ metrics JSON.")
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    return parser


def _load_metrics(metrics_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    documents: list[dict[str, Any]] = []
    skipped: list[str] = []
    for path in sorted(metrics_dir.rglob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                value["_source_file"] = str(path.relative_to(metrics_dir))
                documents.append(value)
            else:
                skipped.append(f"{path.relative_to(metrics_dir)}: JSON root is not an object")
        except (OSError, json.JSONDecodeError) as exc:
            skipped.append(f"{path.relative_to(metrics_dir)}: {exc}")
    return documents, skipped


def _find_doc(documents: list[dict[str, Any]], *needles: str) -> dict[str, Any] | None:
    for document in documents:
        source = str(document.get("_source_file", "")).lower()
        if all(needle.lower() in source for needle in needles):
            return document
    return None


def _model_result(documents: list[dict[str, Any]], task: str) -> dict[str, Any] | None:
    combined = _find_doc(documents, "eval_models")
    if combined:
        models = combined.get("models", {})
        if isinstance(models, dict) and isinstance(models.get(task), dict):
            return models[task]
    direct = _find_doc(documents, f"eval_{task}")
    if direct:
        if isinstance(direct.get("models"), dict):
            return direct["models"].get(task)
        return direct
    for document in documents:
        models = document.get("models")
        if isinstance(models, dict) and isinstance(models.get(task), dict):
            return models[task]
    return None


def _benchmark_doc(documents: list[dict[str, Any]]) -> dict[str, Any] | None:
    return _find_doc(documents, "benchmark_runtime")


def _pipeline_docs(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for doc in documents:
        filename = str(doc.get("_source_file", "")).lower()
        if "pipeline" in filename or (doc.get("mode") in {"traffic", "security"} and "latency_ms" in doc):
            if doc.get("mode") in {"traffic", "security"}:
                out.append(doc)
    return out


def _pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Generating report figures requires matplotlib; install edge-alpr[report].") from exc
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 12, "axes.labelsize": 10,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


def _save_confusion(plt: Any, payload: dict[str, Any], path: Path, title: str) -> None:
    cm = payload.get("confusion_matrix", {})
    counts = cm.get("counts")
    labels = cm.get("labels", [])
    if not counts or not labels:
        return
    import numpy as np
    matrix = np.asarray(counts, dtype=np.int64)
    normalized = np.asarray(cm.get("normalized_percent", []), dtype=np.float64)
    if normalized.shape != matrix.shape:
        totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix * 100.0, totals, out=np.zeros_like(matrix, dtype=np.float64), where=totals > 0)
    width = max(7.0, 0.58 * len(labels))
    height = max(5.0, 0.48 * len(labels))
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=max(100.0, float(normalized.max(initial=0))))
    ax.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Ground-truth class")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Row-normalized (%)")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, f"{matrix[row, col]}\n{normalized[row, col]:.0f}%",
                    ha="center", va="center", fontsize=7,
                    color="white" if normalized[row, col] >= 55 else "black")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_ap(plt: Any, models: dict[str, dict[str, Any]], path: Path) -> None:
    rows = [(task.upper(), name, float(values.get("ap50", 0.0)))
            for task in ("m1", "m2", "m4")
            for name, values in models.get(task, {}).get("per_class", {}).items()]
    if not rows:
        return
    rows.sort(key=lambda item: (item[0], item[2], item[1]))
    labels = [f"{task} · {name}" for task, name, _score in rows]
    scores = [score * 100.0 for _task, _name, score in rows]
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.32 * len(rows))), constrained_layout=True)
    ax.barh(labels, scores, color="#3274a1")
    ax.set_xlim(0, 100)
    ax.set_xlabel("AP@0.5 (%)")
    ax.set_title("Detection AP@0.5 per class")
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_m3(plt: Any, result: dict[str, Any], path: Path) -> None:
    layouts = result.get("layout_metrics", {})
    labels = ["plate_1line", "plate_2line"]
    if not layouts:
        return
    acc = [100 * float(layouts.get(key, {}).get("exact_match_accuracy", 0.0)) for key in labels]
    cer = [100 * float(layouts.get(key, {}).get("cer", 0.0)) for key in labels]
    rejection = result.get("rule_rejections", {})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    x = np.arange(len(labels))
    axes[0].bar(x - 0.18, acc, 0.36, label="Exact match (%)", color="#4c956c")
    axes[0].bar(x + 0.18, cer, 0.36, label="CER (%)", color="#d8903d")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(bottom=0)
    axes[0].legend()
    axes[0].set_title("OCR accuracy by layout")
    axes[1].bar(list(rejection) or ["none"], list(rejection.values()) or [0], color="#9b5de5")
    axes[1].set_title("Validation rejection reasons")
    axes[1].set_ylabel("Samples")
    axes[1].tick_params(axis="x", rotation=25)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_benchmark(plt: Any, doc: dict[str, Any], figures_dir: Path) -> list[str]:
    rows = [row for row in doc.get("results", []) if not row.get("error") and row.get("batch")]
    made: list[str] = []
    if not rows:
        return made
    batch_one = [row for row in rows if int(row.get("batch", 0)) == 1]
    models = sorted({str(row.get("model")) for row in batch_one})
    providers = [provider for provider in ("cpu", "cuda") if any(row.get("provider") == provider for row in batch_one)]
    if models and providers:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        x = np.arange(len(models))
        width = 0.8 / len(providers)
        for index, provider in enumerate(providers):
            by_model = {row["model"]: row for row in batch_one if row.get("provider") == provider}
            values_ms = [float(by_model.get(model, {}).get("mean_ms", 0.0) or 0.0) for model in models]
            values_fps = [float(by_model.get(model, {}).get("samples_per_sec", 0.0) or 0.0) for model in models]
            axes[0].bar(x - 0.4 + width / 2 + index * width, values_ms, width, label=provider.upper())
            axes[1].bar(x - 0.4 + width / 2 + index * width, values_fps, width, label=provider.upper())
        axes[0].set_title("Latency (batch=1)")
        axes[0].set_ylabel("Mean ms")
        axes[1].set_title("Throughput (batch=1)")
        axes[1].set_ylabel("Samples/sec")
        for ax in axes:
            ax.set_xticks(x, models)
            ax.legend()
            ax.grid(axis="y", alpha=0.2)
        name = "benchmark_cpu_vs_gpu.png"
        fig.savefig(figures_dir / name, dpi=300, bbox_inches="tight")
        plt.close(fig)
        made.append(name)

    batch_rows = [row for row in rows if str(row.get("model")) in {"m2", "m3"}]
    if len({int(row["batch"]) for row in batch_rows}) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        for model in ("m2", "m3"):
            model_rows = sorted((row for row in batch_rows if row.get("model") == model), key=lambda row: int(row["batch"]))
            if not model_rows:
                continue
            # Draw each provider as a separate line so CPU and GPU trends remain visible.
            for provider in sorted({str(row.get("provider")) for row in model_rows}):
                provider_rows = [row for row in model_rows if row.get("provider") == provider]
                x_values = [int(row["batch"]) for row in provider_rows]
                axes[0].plot(x_values, [float(row.get("mean_ms", 0.0)) / max(1, int(row["batch"])) for row in provider_rows], marker="o", label=f"{model.upper()} {provider}")
                axes[1].plot(x_values, [float(row.get("samples_per_sec", 0.0)) for row in provider_rows], marker="o", label=f"{model.upper()} {provider}")
        axes[0].set_title("Latency per sample")
        axes[0].set_ylabel("ms/sample")
        axes[1].set_title("Batch throughput")
        axes[1].set_ylabel("Samples/sec")
        for ax in axes:
            ax.set_xlabel("Batch size")
            ax.set_xticks((1, 2, 4, 8))
            ax.legend(fontsize=7)
            ax.grid(alpha=0.2)
        name = "benchmark_batch_scaling.png"
        fig.savefig(figures_dir / name, dpi=300, bbox_inches="tight")
        plt.close(fig)
        made.append(name)
    return made


def _save_pipeline(plt: Any, docs: list[dict[str, Any]], path: Path) -> bool:
    traffic = next((doc for doc in docs if doc.get("mode") == "traffic"), None)
    if not traffic:
        return False
    latencies = traffic.get("latency_ms", {})
    components = ("m1", "tracker", "reader")
    values = [float(latencies.get(key, {}).get("mean_ms") or 0.0) for key in components]
    if not any(values):
        return False
    fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    bottom = 0.0
    colors = ("#3274a1", "#e1812c", "#3a923a")
    for name, value, color in zip(components, values, colors):
        ax.bar(["Mean frame time"], [value], bottom=[bottom], label=f"{name}: {value:.2f} ms", color=color)
        bottom += value
    total = float(latencies.get("total", {}).get("mean_ms") or bottom)
    ax.set_title(f"Traffic pipeline latency (reported total {total:.2f} ms)")
    ax.set_ylabel("Mean ms / frame")
    ax.legend()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def _write_tables(models: dict[str, dict[str, Any]], tables_dir: Path) -> list[str]:
    rows = []
    for task, metrics in models.items():
        rows.append({"task": task, "samples": metrics.get("sample_count", metrics.get("image_count")),
                     "precision": metrics.get("precision"), "recall": metrics.get("recall"),
                     "f1": metrics.get("f1"), "map50": metrics.get("map50"),
                     "map50_95": metrics.get("map50_95"), "accuracy": metrics.get("exact_match_accuracy", metrics.get("top1_accuracy")),
                     "cer": metrics.get("cer"), "macro_f1": metrics.get("macro_f1")})
    if not rows:
        return []
    path = tables_dir / "model_metrics.csv"
    fields = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    md = ["| Task | Samples | Precision | Recall | F1 | mAP@.5 | mAP@.5:.95 | Accuracy | CER | Macro-F1 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        fmt = lambda value: "—" if value is None else (f"{value:.4f}" if isinstance(value, (int, float)) else str(value))
        md.append("| " + " | ".join(fmt(row[key]) for key in ("task", "samples", "precision", "recall", "f1", "map50", "map50_95", "accuracy", "cer", "macro_f1")) + " |")
    md_path = tables_dir / "model_metrics.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return [path.name, md_path.name]


def generate(out_dir: str | Path = "reports") -> dict[str, Any]:
    directories = ensure_report_dirs(out_dir)
    docs, skipped = _load_metrics(directories["metrics"])
    models = {task: result for task in ("m1", "m2", "m3", "m4")
              if (result := _model_result(docs, task)) is not None}
    benchmark = _benchmark_doc(docs)
    pipeline_docs = _pipeline_docs(docs)
    plt = _pyplot()
    figures: list[str] = []
    for task, filename, title in (("m1", "cm_m1_vehicle.png", "M1 vehicle confusion matrix"),):
        result = models.get(task)
        if result and result.get("confusion_matrix", {}).get("counts"):
            _save_confusion(plt, result, directories["figures"] / filename, title)
            figures.append(filename)
    ap_path = directories["figures"] / "m1_m2_m4_map_per_class.png"
    if any(models.get(task, {}).get("per_class") for task in ("m1", "m2", "m4")):
        _save_ap(plt, models, ap_path)
        figures.append(ap_path.name)
    if models.get("m3", {}).get("layout_metrics"):
        name = "m3_ocr_breakdown.png"
        _save_m3(plt, models["m3"], directories["figures"] / name)
        figures.append(name)
    if benchmark:
        figures.extend(_save_benchmark(plt, benchmark, directories["figures"]))
    pipeline_path = directories["figures"] / "pipeline_latency_breakdown.png"
    if _save_pipeline(plt, pipeline_docs, pipeline_path):
        figures.append(pipeline_path.name)
    table_files = _write_tables(models, directories["tables"])

    benchmark_rows = benchmark.get("results", []) if benchmark else []
    hardware = benchmark.get("hardware", {}) if benchmark else {}
    lines = [
        "# Edge ALPR v5.1 — Technical Evaluation Summary", "",
        f"Generated: {utc_now()}", "",
        "## 1. Experimental configuration", "",
        f"- OS: {hardware.get('os', 'Not reported')}",
        f"- CPU: {hardware.get('cpu', 'Not reported')} ({hardware.get('cpu_count', 'n/a')} logical CPUs)",
        f"- RAM: {hardware.get('ram_total_gb', 'Not reported')} GB",
        f"- GPU: {', '.join(hardware.get('gpu', [])) or 'Not reported'}",
        f"- Python: {hardware.get('python', 'Not reported')}; ONNX Runtime: {hardware.get('onnxruntime', 'Not reported')}",
        f"- Execution Providers available: {', '.join(hardware.get('available_execution_providers', [])) or 'Not reported'}",
        "",
        "## 2. Per-model results M1–M4", "",
    ]
    if table_files:
        lines.extend([f"Model summary table: [`{table_files[1]}`](tables/{table_files[1]}).", ""])
    else:
        lines.extend(["Model evaluation metrics have not been generated yet.", ""])
    for task in ("m1", "m2", "m3", "m4"):
        result = models.get(task)
        lines.append(f"### {task.upper()}")
        if not result:
            lines.extend(["No metrics available.", ""])
            continue
        primary = {key: result[key] for key in ("precision", "recall", "f1", "map50", "map50_95",
                   "exact_match_accuracy", "cer", "valid_output_ratio", "top1_accuracy", "top3_accuracy",
                   "macro_f1", "weighted_f1") if key in result}
        lines.extend(["```json", json.dumps(primary, ensure_ascii=False, indent=2), "```", ""])
        if result.get("per_class"):
            lines.append("| Class | Precision | Recall | F1 | AP@0.5 |")
            lines.append("|---|---:|---:|---:|---:|")
            for name, row in result["per_class"].items():
                lines.append(f"| {name} | {row.get('precision', 0):.4f} | {row.get('recall', 0):.4f} | {row.get('f1', 0):.4f} | {row.get('ap50', 0):.4f} |")
            lines.append("")
    lines.extend(["## 3. CPU vs GPU performance and batch scaling", ""])
    if benchmark_rows:
        lines.extend(["| Model | Provider | Batch | Mean ms | p95 ms | Samples/s | File MB |", "|---|---|---:|---:|---:|---:|---:|"])
        for row in benchmark_rows:
            if row.get("error"):
                continue
            lines.append(f"| {row.get('model')} | {row.get('provider')} | {row.get('batch')} | {float(row.get('mean_ms', 0)):.3f} | {float(row.get('p95_ms', 0)):.3f} | {float(row.get('samples_per_sec', 0)):.2f} | {float(row.get('file_mb', 0)):.3f} |")
        lines.append("")
    else:
        lines.extend(["Benchmark has not been run.", ""])
    lines.extend(["## 4. End-to-end pipeline and privacy", ""])
    if pipeline_docs:
        for result in pipeline_docs:
            lines.append(f"### {str(result.get('mode', 'pipeline')).title()}")
            lines.append(f"Frames: {result.get('frame_count', 0)}; FPS mean/p5/p95: "
                         f"{result.get('fps', {}).get('mean', 0):.2f} / {result.get('fps', {}).get('p5', 0):.2f} / {result.get('fps', {}).get('p95', 0):.2f}.")
            lines.append(f"Latency (ms): `{json.dumps(result.get('latency_ms', {}), ensure_ascii=False)}`")
            lines.append(f"Privacy: `{json.dumps(result.get('privacy', {}), ensure_ascii=False)}`")
            lines.append("")
    else:
        lines.extend(["End-to-end pipeline metrics have not been generated yet.", ""])
    if figures:
        lines.extend(["## Figures", ""])
        for name in figures:
            lines.append(f"- ![{name}](figures/{name})")
        lines.append("")
    if skipped:
        lines.extend(["## Skipped metric files", "", *[f"- {item}" for item in skipped], ""])
    summary_path = directories["metrics"].parent / "REPORT_SUMMARY.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return {"models": list(models), "figures": figures, "tables": table_files,
            "summary": str(summary_path), "skipped_files": skipped}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = generate(args.out_dir)
    except Exception as exc:
        print(f"generate_report_assets: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {len(result['figures'])} figures and {result['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
