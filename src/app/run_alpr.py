import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import torch

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.alpr_worker import ALPRWorker
from app.config import PROJECT_ROOT, find_weights
from app.osd_renderer import render_osd
from app.pipeline import ALPRPipeline
from app.sensor_stream import DashcamSensorStream


def main():
    ap = argparse.ArgumentParser(description="ALPR realtime: YOLO (xe) + YOLO (bien) + LPRNet (doc bien)")
    ap.add_argument("--source", default="0", help="'0' webcam, URL RTSP hoac duong dan video")
    ap.add_argument("--m1", default="", help="Trong so Module 1 (.pt/.onnx/.engine). De trong de tu tim")
    ap.add_argument("--m2", default="", help="Trong so Module 2 (.pt/.onnx/.engine)")
    ap.add_argument("--m3", default="", help="Checkpoint LPRNet (.pth)")
    ap.add_argument("--m1-conf", type=float, default=0.15, help="Nguong conf detector xe (de thap cho tracker)")
    ap.add_argument("--conf-thresh", type=float, default=0.40, help="Nguong cao cua tracker")
    ap.add_argument("--m2-conf", type=float, default=0.40, help="Nguong conf detector bien so")
    ap.add_argument("--max-k", type=int, default=2, help="So xe gan nhat toi da duoc doc bien moi frame")
    ap.add_argument("--lock-votes", type=int, default=4, help="So phieu toi thieu de khoa bien so")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--raw-only", action="store_true")
    ap.add_argument("--no-cmc", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="Ep FP32 thay vi FP16 tren GPU")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--output-dir", default="")
    ap.add_argument("--no-show", action="store_true", help="Headless")
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "runs" / "alpr_realtime"
    out_dir.mkdir(parents=True, exist_ok=True)

    w1, w2, w3 = find_weights(1, args.m1), find_weights(2, args.m2), find_weights(3, args.m3)
    print(f"[i] M1={w1}\n[i] M2={w2}\n[i] M3={w3}\n[i] device={device} half={not args.fp32}")

    sensor = DashcamSensorStream(args.source.strip(), loop_video=args.loop, speed=args.speed)
    pipeline = ALPRPipeline(
        w1, w2, w3, device=device, half=not args.fp32, m1_conf=args.m1_conf, m2_conf=args.m2_conf,
        high_thresh=args.conf_thresh, use_cmc=not args.no_cmc, max_k=args.max_k, lock_min_votes=args.lock_votes)
    pipeline.warmup((sensor.height, sensor.width, 3))
    worker = ALPRWorker(sensor, pipeline, out_dir)

    writer = None
    if args.record:
        rec = out_dir / f"alpr_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        writer = cv2.VideoWriter(str(rec), cv2.VideoWriter_fourcc(*"mp4v"), sensor.fps, (sensor.width, sensor.height))
        print(f"[i] Dang ghi hinh ra: {rec}")

    print("\nPhim tat: [Q] Thoat | [T] Raw<->Tracker | [C] CMC | [S] Chup anh | [R] Reset | [P] Tam dung\n")
    sensor.start()
    worker.start()

    raw_only, paused, last_vis, last_vis_seq = args.raw_only, False, None, 0
    try:
        while True:
            if not paused:
                frame, frame_ts, seq = sensor.get_latest()
                if frame is None:
                    if sensor.eof:
                        break
                    time.sleep(0.005)
                    continue
                if seq != last_vis_seq:
                    snap = worker.get_snapshot()
                    last_vis = render_osd(frame, frame_ts, sensor, worker, snap, raw_only)
                    last_vis_seq = seq
                    if writer is not None:
                        writer.write(last_vis)
            vis = last_vis

            if not args.no_show and vis is not None:
                cv2.imshow("ALPR [Q:Quit | T:Raw/Track | C:CMC | S:Snap | R:Reset | P:Pause]", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("t"), ord("T")):
                    raw_only = not raw_only
                elif key in (ord("c"), ord("C")):
                    print(f"[i] CMC: {'BAT' if worker.toggle_cmc() else 'TAT'}")
                elif key in (ord("s"), ord("S")):
                    p = out_dir / f"snap_{datetime.now().strftime('%H%M%S_%f')[:10]}.jpg"
                    cv2.imencode(".jpg", vis)[1].tofile(str(p))
                    print(f"[i] Da luu anh: {p}")
                elif key in (ord("r"), ord("R")):
                    worker.reset_state()
                    print("[i] Da reset tracker va bo phieu.")
                elif key in (ord("p"), ord("P")):
                    paused = not paused
            else:
                time.sleep(1.0 / sensor.fps)

            if sensor.eof and not paused:
                deadline = time.perf_counter() + 2.0
                while worker.thread.is_alive() and worker.last_seq < sensor.frame_seq and time.perf_counter() < deadline:
                    time.sleep(0.01)
                break
    finally:
        worker.stop()
        sensor.stop()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    print(f"\n[i] Xong | Chu ky AI: {worker.processed} | Bo qua do tre: {worker.dropped_frames} | "
          f"Tre TB: {worker.latency_ms:.1f} ms ({worker.fps:.1f} FPS)")
    worker.export_csv_log()


if __name__ == "__main__":
    main()
