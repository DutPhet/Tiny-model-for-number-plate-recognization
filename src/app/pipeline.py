"""Pipeline ALPR day du: Module 1 (YOLO xe) -> Tracker -> Module 2 (YOLO bien) -> Module 3 (LPRNet) -> Voter."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.lprnet_ocr import array_to_tensor, ctc_greedy_decode, load_lprnet, plate_to_array
from models.plate_voter import PlateVoteAggregator
from models.tracker import (DashcamHybridTracker, compute_plate_sharpness,
                            extract_plate_search_roi, select_priority_tracks)
from models.yolo_detector import YoloDetector


class ALPRPipeline:
    def __init__(self, m1_weights, m2_weights, m3_weights, device=None, half=True,
                 m1_imgsz=640, m1_conf=0.15, m2_imgsz=384, m2_conf=0.40,
                 high_thresh=0.40, low_thresh=0.15, use_cmc=True, max_k=2,
                 lock_min_votes=4, lock_conf_thresh=0.85, min_sharpness=35.0, plate_pad=(0.05, 0.08)):
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.half = bool(half and str(self.device).startswith("cuda"))
        self.max_k = max_k
        self.plate_pad = plate_pad

        # Module 1: de conf THAP, tracker se tu chia nguong cao/thap (y tuong ByteTrack)
        self.m1 = YoloDetector(m1_weights, imgsz=m1_imgsz, conf=min(m1_conf, low_thresh), iou=0.55,
                               device=self.device, half=self.half, max_det=40)
        self.m2 = YoloDetector(m2_weights, imgsz=m2_imgsz, conf=m2_conf, iou=0.5,
                               device=self.device, half=self.half, max_det=5)
        self.m3, self.idx2char, self.ocr_size = load_lprnet(m3_weights, device=self.device, half=self.half)

        self.tracker = DashcamHybridTracker(high_thresh=high_thresh, low_thresh=low_thresh,
                                            use_cmc=use_cmc, single_class_mode=True)
        self.voter = PlateVoteAggregator(lock_min_votes=lock_min_votes, lock_conf_thresh=lock_conf_thresh,
                                         min_sharpness=min_sharpness)
        self.plate_info = {}   # tid -> {text, locked, conf, box, box_ts}
        self.timings = {"m1": 0.0, "track": 0.0, "m2": 0.0, "m3": 0.0, "total": 0.0}  # ms / frame

    # ---------------------------------------------------------------- tien ich
    @property
    def use_cmc(self):
        return self.tracker.use_cmc

    def set_cmc(self, enabled: bool):
        self.tracker.set_cmc(enabled)

    def reset(self):
        self.tracker.reset()
        self.voter.reset()
        self.plate_info.clear()

    def warmup(self, frame_shape=(720, 1280, 3)):
        dummy = np.zeros(frame_shape, dtype=np.uint8)
        self.m1.warmup(frame_shape)
        self.m2.warmup((256, 384, 3))
        self._read(np.zeros((40, 120, 3), dtype=np.uint8))

    @torch.inference_mode()
    def _read(self, crop_bgr):
        x = array_to_tensor(plate_to_array(crop_bgr, self.ocr_size)).to(self.device)
        if self.half and isinstance(self.m3, torch.nn.Module):
            x = x.half()
        return ctc_greedy_decode(self.m3(x), self.idx2char)[0]

    def _crop_plate(self, roi, box):
        h, w = roi.shape[:2]
        x1, y1, x2, y2 = box
        px, py = (x2 - x1) * self.plate_pad[0], (y2 - y1) * self.plate_pad[1]
        x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
        return roi[y1:y2, x1:x2], (x1, y1, x2, y2)

    # ---------------------------------------------------------------- xu ly 1 frame
    def process(self, frame: np.ndarray, ts: float) -> dict:
        H, W = frame.shape[:2]
        t0 = time.perf_counter()

        boxes, scores, labels = self.m1.predict(frame)                                  # Module 1
        t1 = time.perf_counter()

        tracks = self.tracker.update(boxes, labels, det_scores=scores, now_ts=ts, frame_bgr=frame)
        t2 = time.perf_counter()

        t_m2 = t_m3 = 0.0
        chosen = select_priority_tracks(tracks, W, H, max_k=self.max_k, locked_ids=self.voter.locked_ids)
        for trk in chosen:
            tid, vbox = trk[0], trk[1]
            roi, (rx1, ry1, _, _) = extract_plate_search_roi(frame, vbox)
            if roi.size == 0:
                continue

            ta = time.perf_counter()
            pb, ps, _ = self.m2.predict(roi)                                              # Module 2
            t_m2 += time.perf_counter() - ta
            if len(pb) == 0:
                continue

            crop, (cx1, cy1, cx2, cy2) = self._crop_plate(roi, pb[int(np.argmax(ps))])
            if crop.size == 0:
                continue

            tb = time.perf_counter()
            sharp = compute_plate_sharpness(crop)
            text, conf = self._read(crop)                                                 # Module 3
            t_m3 += time.perf_counter() - tb

            self.voter.update(tid, text, conf, sharp)
            info = self.plate_info.setdefault(tid, {})
            info["box"] = (rx1 + cx1, ry1 + cy1, rx1 + cx2, ry1 + cy2)
            info["veh_box"] = tuple(float(v) for v in vbox[:4])
            info["box_ts"] = ts

        # Cap nhat thong tin hien thi cho moi track
        active = set()
        plates = {}
        for trk in tracks:
            tid = trk[0]
            active.add(tid)
            best = self.voter.get_best(tid)
            if best is None:
                continue
            info = self.plate_info.setdefault(tid, {})
            info.update(text=best, locked=self.voter.is_locked(tid), conf=self.voter.best_conf(tid) or 0.0)
            plates[tid] = dict(info)
        # don dep box cua track da chet (giu lai bien da khoa de log)
        for tid in list(self.plate_info):
            if tid not in active and not self.voter.is_locked(tid):
                self.plate_info.pop(tid, None)
        self.voter.prune(active)

        t3 = time.perf_counter()
        self.timings = {"m1": (t1 - t0) * 1e3, "track": (t2 - t1) * 1e3, "m2": t_m2 * 1e3,
                        "m3": t_m3 * 1e3, "total": (t3 - t0) * 1e3}
        return {"tracks": tracks, "plates": plates, "raw": (boxes, scores, labels), "timings": dict(self.timings)}
