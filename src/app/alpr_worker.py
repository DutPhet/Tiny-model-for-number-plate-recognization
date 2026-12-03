import csv
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class ALPRWorker:
    """Thread suy luan: lay frame moi nhat tu sensor -> pipeline -> luu trang thai dung chung (co khoa)."""

    def __init__(self, sensor, pipeline, out_dir: Path):
        self.sensor = sensor
        self.pipeline = pipeline
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.state_lock = threading.Lock()   # bao ve trang thai hien thi (snapshot)
        self.pipe_lock = threading.Lock()    # bao ve pipeline (de UI khong bi chan khi AI dang chay)
        self.result = {"tracks": [], "plates": {}, "raw": (np.zeros((0, 4)), np.zeros(0), np.zeros(0)), "timings": {}}
        self.trails = defaultdict(lambda: deque(maxlen=18))
        self.track_history = {}
        self.recent_locked = deque(maxlen=6)

        self.fps = 0.0
        self.latency_ms = 0.0
        self.processed = 0
        self.dropped_frames = 0
        self.last_seq = 0
        self.stopped = False
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def toggle_cmc(self) -> bool:
        with self.pipe_lock:
            self.pipeline.set_cmc(not self.pipeline.use_cmc)
            return self.pipeline.use_cmc

    def reset_state(self):
        with self.pipe_lock:
            self.pipeline.reset()
        with self.state_lock:
            self.trails.clear()
            self.track_history.clear()
            self.recent_locked.clear()
            self.result = {**self.result, "tracks": [], "plates": {}}

    def _loop(self):
        while not self.stopped:
            frame, ts, seq = self.sensor.get_latest()
            if frame is None or seq == self.last_seq:
                if self.sensor.eof:
                    break
                time.sleep(0.002)
                continue
            if self.last_seq > 0 and seq > self.last_seq + 1:
                self.dropped_frames += seq - self.last_seq - 1
            self.last_seq = seq

            t0 = time.perf_counter()
            with self.pipe_lock:
                res = self.pipeline.process(frame, ts)
            dt_ms = (time.perf_counter() - t0) * 1e3

            first = self.processed == 0
            self.latency_ms = dt_ms if first else 0.8 * self.latency_ms + 0.2 * dt_ms
            self.fps = 1000.0 / max(dt_ms, 1e-3) if first else 0.8 * self.fps + 0.2 * (1000.0 / max(dt_ms, 1e-3))
            self.processed += 1

            now = datetime.now().strftime("%H:%M:%S")
            with self.state_lock:
                self.result = res
                for tid, box, *_ in res["tracks"]:
                    self.trails[tid].append((int(0.5 * (box[0] + box[2])), int(0.5 * (box[1] + box[3]))))
                    rec = self.track_history.setdefault(tid, {
                        "plate": "", "locked": False, "conf": 0.0, "frames": 0, "first": now, "last": now})
                    rec["frames"] += 1
                    rec["last"] = now
                    info = res["plates"].get(tid)
                    if info:
                        was_locked = rec["locked"]
                        rec.update(plate=info["text"], locked=info["locked"], conf=info["conf"])
                        if info["locked"] and not was_locked:
                            self.recent_locked.appendleft(f"#{tid} {info['text']}")

    def get_snapshot(self) -> dict:
        with self.state_lock:
            res = self.result
            return {
                "tracks": [(t[0], t[1].copy(), t[2].copy(), t[3], t[4]) for t in res["tracks"]],
                "plates": {k: dict(v) for k, v in res["plates"].items()},
                "raw": tuple(a.copy() for a in res["raw"]),
                "timings": dict(res.get("timings", {})),
                "trails": {k: list(v) for k, v in self.trails.items()},
                "unique": len(self.track_history),
                "locked_total": sum(1 for r in self.track_history.values() if r["locked"]),
                "recent_locked": list(self.recent_locked),
                "cmc_on": self.pipeline.use_cmc,
            }

    def export_csv_log(self) -> Path:
        path = self.out_dir / "alpr_tracks.csv"
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Track_ID", "Plate", "Locked", "OCR_Conf", "Tracked_Frames", "First_Seen", "Last_Seen"])
            for tid, r in sorted(self.track_history.items()):
                w.writerow([tid, r["plate"], int(r["locked"]), f"{r['conf']:.4f}", r["frames"], r["first"], r["last"]])
        print(f"[i] Da xuat log tai: {path}")
        return path

    def stop(self):
        self.stopped = True
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
