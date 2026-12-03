"""Do hieu nang: tung module (microbenchmark) + toan pipeline tren video that.
  python src/benchmark/edge_profiler.py --source demo_vids/clip.mp4 --frames 200 --warmup 20
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.config import find_weights
from app.pipeline import ALPRPipeline


def sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def stats(xs):
    a = np.asarray(xs, dtype=np.float64)
    return float(np.median(a)), float(np.percentile(a, 95)), float(a.mean())


def timeit(fn, n, warmup, dev):
    for _ in range(warmup):
        fn()
    sync(dev)
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        sync(dev)
        ts.append((time.perf_counter() - t) * 1e3)
    return stats(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="", help="video that (de trong -> frame ngau nhien, chi do tung module)")
    ap.add_argument("--m1", default="")
    ap.add_argument("--m2", default="")
    ap.add_argument("--m3", default="")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "runs" / "benchmark.csv"))
    a = ap.parse_args()

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    w1, w2, w3 = find_weights(1, a.m1), find_weights(2, a.m2), find_weights(3, a.m3)
    pipe = ALPRPipeline(w1, w2, w3, device=dev, half=not a.fp32)
    if dev.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    rows = []
    n_params = sum(p.numel() for p in pipe.m3.parameters())
    print(f"[i] device={dev} half={pipe.half} | LPRNet params={n_params:,}")
    for tag, w in [("M1 weights", w1), ("M2 weights", w2), ("M3 weights", w3)]:
        print(f"    {tag}: {Path(w).name} ({Path(w).stat().st_size / 1e6:.2f} MB)")

    # ---- Microbenchmark tung module tren du lieu gia lap
    rng = np.random.default_rng(0)
    f1 = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    f2 = rng.integers(0, 255, (256, 384, 3), dtype=np.uint8)
    crop = rng.integers(0, 255, (40, 120, 3), dtype=np.uint8)
    for name, fn in [("M1 YOLO xe (1280x720)", lambda: pipe.m1.predict(f1)),
                     ("M2 YOLO bien (ROI 384x256)", lambda: pipe.m2.predict(f2)),
                     ("M3 LPRNet (1 bien)", lambda: pipe._read(crop))]:
        med, p95, mean = timeit(fn, a.frames, a.warmup, dev)
        rows.append([name, f"{med:.2f}", f"{p95:.2f}", f"{mean:.2f}", f"{1000 / med:.1f}"])

    # ---- Toan pipeline tren video that
    if a.source:
        from app.sensor_stream import _resolve_video_source
        src, _ = _resolve_video_source(a.source)
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Khong mo duoc video: {src}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        per = {k: [] for k in ["m1", "track", "m2", "m3", "total"]}
        i = 0
        while i < a.frames + a.warmup:
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok:
                    break
            pipe.process(frame, i / fps)
            if i >= a.warmup:
                for k in per:
                    per[k].append(pipe.timings[k])
            i += 1
        cap.release()
        for k, label in [("m1", "Pipeline: M1"), ("track", "Pipeline: Tracker+CMC"),
                         ("m2", "Pipeline: M2 (tong/frame)"), ("m3", "Pipeline: M3 (tong/frame)"),
                         ("total", "Pipeline: TONG")]:
            if per[k]:
                med, p95, mean = stats(per[k])
                rows.append([label, f"{med:.2f}", f"{p95:.2f}", f"{mean:.2f}", f"{1000 / max(med, 1e-6):.1f}"])
    else:
        print("[i] Khong co --source: bo qua do toan pipeline.")

    header = ["Muc", "median_ms", "p95_ms", "mean_ms", "FPS(median)"]
    print("\n" + " | ".join(f"{h:<28}" if j == 0 else f"{h:>11}" for j, h in enumerate(header)))
    for r in rows:
        print(" | ".join(f"{c:<28}" if j == 0 else f"{c:>11}" for j, c in enumerate(r)))
    if dev.startswith("cuda"):
        print(f"\nVRAM dinh: {torch.cuda.max_memory_allocated() / 1e6:.0f} MB")
    try:
        import psutil
        print(f"RAM tien trinh: {psutil.Process().memory_info().rss / 1e6:.0f} MB")
    except ImportError:
        pass

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"[i] Da luu: {out}")


if __name__ == "__main__":
    main()
