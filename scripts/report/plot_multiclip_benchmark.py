"""Plot FPS and end-to-end p50/p95 from the CUDA multiclip benchmark JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]


def _scenario_title(clip: dict) -> str:
    name = clip["name"]
    if name.startswith("demo_lowlight"):
        light = "Ban đêm thiếu sáng"
    elif name.startswith("demo_evening"):
        light = "Chiều tối"
    elif name.startswith("demo_day") or name == "demo_crowded.mp4":
        light = "Ban ngày"
    else:
        light = clip.get("lighting", "Điều kiện sáng chưa phân loại")
    density = clip["density_qualitative"]
    if density == "trung bình":
        density = "mật độ trung bình"
    return f"{light}, {density}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=Path("report/benchmarks/multiclip_cuda_rtx4060.json"))
    parser.add_argument("--output", type=Path, default=Path("report/figures/multiclip_cuda_latency.png"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    json_path = args.json if args.json.is_absolute() else ROOT / args.json
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        by_name = {clip["name"]: clip for clip in payload["selected_clips"]}
        # The archive can also include clips with only a subset of configurations.
        clips = [by_name[name] for name in payload.get("report_clips", by_name)]
        shown = {clip["name"] for clip in clips}
        results = [row for row in payload["results"] if row["clip"] in shown]
        fig, axes = plt.subplots(len(clips), 2, figsize=(9, 2.4 * len(clips)), squeeze=False,
                                 sharex="col", constrained_layout=True)
        for i, clip in enumerate(clips):
            left, right = axes[i]
            rows = [row for row in results if row["clip"] == clip["name"]]
            labels = [r["configuration"].replace("traffic_fullframe M2 YOLO11n", "Full-frame")
                      .replace("+", " + ") for r in rows]
            y = list(range(len(rows)))
            left.set_title(_scenario_title(clip), loc="left", fontsize=10)
            bars = left.barh(y, [row["fps_pipeline"] for row in rows], height=.62, color="#245a87")
            left.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
            left.set_yticks(y, labels)
            right.set_yticks(y, [])
            for key, offset, color in (("p50", -.17, "#087866"), ("p95", .17, "#c15d24")):
                right.barh([v+offset for v in y], [row["latency_total_ms"][key] for row in rows],
                           height=.31, color=color, label=key)
            resolution = clip["resolution"].replace("x", " × ")
            fps = f"{clip['fps_original']:.2f}".rstrip("0").rstrip(".").replace(".", ",")
            if round(clip["fps_original"], 2) != clip["fps_original"]:
                fps = "≈" + fps
            right.set_title(f"{resolution} · {fps} FPS gốc", loc="left", fontsize=10)
            right.legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1), frameon=False,
                         borderaxespad=0, handlelength=1.6, columnspacing=1.3)
            for ax in (left, right):
                ax.set_ylim(len(rows) - 0.5, -0.5)
                ax.set_axisbelow(True)
                ax.grid(axis="x", alpha=.22)
                ax.tick_params(labelsize=9)
        axes[-1, 0].set_xlabel("Khung hình / giây")
        axes[-1, 0].set_xlim(0, max(r["fps_pipeline"] for r in results) * 1.2)
        axes[-1, 1].set_xlabel("Thời gian xử lý một khung (ms)")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        print(f"plot_multiclip_benchmark: {exc}", file=sys.stderr)
        return 2
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
