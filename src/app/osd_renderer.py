import time
from datetime import datetime

import cv2
import numpy as np

from app.config import COLOR_LOCKED, COLOR_PLATE, COLOR_TRACK


def _label(vis, text, x, y_box_top, color, scale=0.55, thick=2):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    y_top = max(0, y_box_top - th - 10)
    cv2.rectangle(vis, (x, y_top), (x + tw + 10, y_top + th + 10), color, -1)
    cv2.putText(vis, text, (x + 5, y_top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (15, 15, 15), thick, cv2.LINE_AA)


def render_osd(frame_bgr, frame_ts, sensor, worker, snap, show_raw_only=False):
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    if show_raw_only:
        boxes, scores, _ = snap["raw"]
        for box, sc in zip(boxes, scores):
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(vis, (x1, y1), (x2, y2), COLOR_TRACK, 2)
            _label(vis, f"vehicle {sc:.2f}", x1, y1, COLOR_TRACK)
    else:
        for tid, box, vel, last_ts, _ in snap["tracks"]:
            info = snap["plates"].get(tid)
            locked = bool(info and info["locked"])
            color = COLOR_LOCKED if locked else COLOR_TRACK

            dt = float(np.clip(frame_ts - last_ts, 0.0, 0.25))
            sb = box + vel * dt
            x1, y1 = max(0, int(sb[0])), max(0, int(sb[1]))
            x2, y2 = min(w, int(sb[2])), min(h, int(sb[3]))

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            tag = f"#{tid}"
            if info:
                tag += f" {info['text']}" + (" [OK]" if locked else f" ({info['conf']:.2f})")
            _label(vis, tag, x1, y1, color)

            if info and info.get("box") is not None and (frame_ts - info.get("box_ts", -9)) < 0.6:
                dx = sb[0] - info["veh_box"][0] if info.get("veh_box") is not None else 0.0
                dy = sb[1] - info["veh_box"][1] if info.get("veh_box") is not None else 0.0
                px1, py1, px2, py2 = info["box"]
                cv2.rectangle(vis, (int(px1 + dx), int(py1 + dy)), (int(px2 + dx), int(py2 + dy)), COLOR_PLATE, 2)

    # Thanh trang thai tren cung
    ov = vis.copy()
    cv2.rectangle(ov, (0, 0), (w, 42), (12, 12, 16), -1)
    cv2.addWeighted(ov, 0.75, vis, 0.25, 0, vis)
    if int(time.perf_counter() * 2) % 2 == 0:
        cv2.circle(vis, (22, 21), 7, (0, 0, 255), -1)
    tm = snap["timings"]
    stage = f"M1 {tm.get('m1', 0):.0f} | TRK {tm.get('track', 0):.0f} | M2 {tm.get('m2', 0):.0f} | M3 {tm.get('m3', 0):.0f} ms"
    mode = "RAW" if show_raw_only else f"TRACK+CMC:{'ON' if snap['cmc_on'] else 'OFF'}"
    status = (f"{datetime.now().strftime('%H:%M:%S')} | CAM {sensor.sensor_fps:.0f}fps | "
              f"AI {worker.fps:.1f}fps ({worker.latency_ms:.0f}ms) | {mode} | {stage}")
    cv2.putText(vis, "ALPR", (36, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, status, (100, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 190), 1, cv2.LINE_AA)

    # Bang thong ke goc duoi trai
    pw, ph = 300, 150
    x0, y0 = 12, h - ph - 12
    if y0 > 50:
        ov = vis.copy()
        cv2.rectangle(ov, (x0, y0), (x0 + pw, y0 + ph), (12, 12, 16), -1)
        cv2.addWeighted(ov, 0.74, vis, 0.26, 0, vis)
        cv2.putText(vis, "PLATES", (x0 + 10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, f"Now: {len(snap['tracks'])}  Unique: {snap['unique']}  Locked: {snap['locked_total']}",
                    (x0 + 10, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1, cv2.LINE_AA)
        for i, txt in enumerate(snap["recent_locked"][:5]):
            cv2.putText(vis, txt, (x0 + 10, y0 + 68 + i * 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                        COLOR_LOCKED, 1, cv2.LINE_AA)
    return vis
