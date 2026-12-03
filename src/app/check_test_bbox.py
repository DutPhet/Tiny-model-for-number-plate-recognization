"""Kiem tra nhan YOLO (ve GT, thong ke loi) va tuy chon doi chieu voi du doan cua YOLO.
  python src/app/check_test_bbox.py --test-dir datasets/processed/module1_vehicle_det/val --show
  python src/app/check_test_bbox.py --test-dir ... --predict --weights runs/yolo/module1_vehicle/weights/best.pt
Cau truc ho tro: <test-dir>/images + labels, <test-dir>/<clip>/(anh+txt), hoac anh+txt chung thu muc.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PALETTE = [(255, 190, 50), (80, 230, 110), (235, 110, 255), (65, 135, 255), (0, 235, 255)]


def imread(p):
    d = np.fromfile(str(p), dtype=np.uint8)
    return None if d.size == 0 else cv2.imdecode(d, cv2.IMREAD_COLOR)


def find_label(img: Path) -> Path:
    same = img.with_suffix(".txt")
    if same.exists():
        return same
    if img.parent.name == "images":
        alt = img.parent.parent / "labels" / f"{img.stem}.txt"
        if alt.exists():
            return alt
    return same


def parse_labels(txt: Path, W, H):
    recs, warns = [], []
    if not txt.exists():
        return recs, warns
    for n, line in enumerate(txt.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        t = line.split()
        if not t:
            continue
        if len(t) < 5:
            warns.append(f"dong {n}: thieu cot: '{line}'")
            continue
        try:
            cid, (xc, yc, w, h) = int(float(t[0])), map(float, t[1:5])
        except ValueError:
            warns.append(f"dong {n}: loi so: '{line}'")
            continue
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
            warns.append(f"dong {n}: toa do ngoai [0,1]: {xc, yc, w, h}")
        x1, y1 = int((xc - w / 2) * W), int((yc - h / 2) * H)
        x2, y2 = int((xc + w / 2) * W), int((yc + h / 2) * H)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)
        if x2 <= x1 or y2 <= y1:
            warns.append(f"dong {n}: box rong sau quy doi")
            continue
        recs.append((cid, (x1, y1, x2, y2)))
    return recs, warns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "check_bbox"))
    ap.add_argument("--names", default="", help="Ten lop cach nhau dau phay (vd 'vehicle')")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--module", type=int, default=0, choices=[0, 1, 2], help="0 = tu doan theo test-dir (1|2)")
    ap.add_argument("--weights", default="")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--show", action="store_true", help="A lui | D/Space tien | Q thoat")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()

    root = Path(a.test_dir)
    imgs = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if a.max_frames > 0:
        imgs = imgs[:a.max_frames]
    if not imgs:
        sys.exit(f"Khong co anh trong {root}")
    names = [n.strip() for n in a.names.split(",") if n.strip()] or ["vehicle"]

    det = None
    if a.predict:
        from app.config import find_weights
        from models.yolo_detector import YoloDetector
        mod = a.module or (2 if any(k in a.test_dir.lower() for k in ("module2", "plate")) else 1)
        det = YoloDetector(str(find_weights(mod, a.weights)), imgsz=a.imgsz, conf=a.conf)

    counter, warns_all, missing, empty, shown = Counter(), [], 0, 0, []
    out = Path(a.out_dir)
    for i, p in enumerate(imgs, 1):
        img = imread(p)
        if img is None:
            warns_all.append(f"{p}: khong doc duoc anh")
            continue
        H, W = img.shape[:2]
        lp = find_label(p)
        missing += not lp.exists()
        recs, warns = parse_labels(lp, W, H)
        empty += lp.exists() and not recs
        warns_all += [f"{p.name}: {w}" for w in warns]

        vis = img.copy()
        for cid, (x1, y1, x2, y2) in recs:
            nm = names[cid] if cid < len(names) else f"cls{cid}"
            counter[nm] += 1
            c = PALETTE[cid % len(PALETTE)]
            cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
            cv2.putText(vis, f"GT:{nm}", (x1 + 2, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
        npred = 0
        if det is not None:
            pb, ps, _ = det.predict(img)
            npred = len(pb)
            for b, s in zip(pb, ps):
                x1, y1, x2, y2 = [int(v) for v in b]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 1)
                cv2.putText(vis, f"PRED {s:.2f}", (x1 + 2, y2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        hdr = f"{p.parent.name}/{p.name} ({W}x{H}) GT:{len(recs)}" + (f" PRED:{npred}" if det else "") + ("" if lp.exists() else " NO LABEL")
        cv2.rectangle(vis, (0, 0), (W, 26), (15, 15, 20), -1)
        cv2.putText(vis, hdr, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 190), 1, cv2.LINE_AA)

        if not a.no_save:
            op = out / f"bbox_{p.parent.name}_{p.name}"
            op.parent.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".jpg", vis)[1].tofile(str(op.with_suffix(".jpg")))
        if a.show:
            shown.append(vis)
        if i % 100 == 0 or i == len(imgs):
            print(f"  Da xu ly {i}/{len(imgs)}", end="\r")

    print(f"\n\nKET QUA: {len(imgs)} frame | thieu .txt: {missing} | .txt rong: {empty} | tong GT box: {sum(counter.values())}")
    for k, v in sorted(counter.items()):
        print(f"   - {k:<14}: {v}")
    print(f"\nCanh bao nhan: {len(warns_all)}" if warns_all else "\nKhong co loi dinh dang nhan.")
    for w in warns_all[:15]:
        print("   *", w)

    if a.show and shown:
        cur = 0
        while 0 <= cur < len(shown):
            cv2.imshow("check bbox [A:Prev D/Space:Next Q:Quit]", shown[cur])
            k = cv2.waitKey(0) & 0xFF
            if k in (ord("q"), ord("Q"), 27):
                break
            cur = max(0, cur - 1) if k in (ord("a"), ord("A")) else cur + 1
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
