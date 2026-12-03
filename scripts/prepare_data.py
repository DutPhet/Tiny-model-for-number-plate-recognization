"""Chuan bi du lieu cho 3 module -> datasets/processed/.

  detect    : khung hinh + nhan YOLO (nhieu lop) -> Module 1 (gop cac lop xe thanh `vehicle`=0)
  plate-roi : khung hinh co nhan xe + bien -> cat ROI than duoi xe (DUNG cach luc inference) -> Module 2
  ocr       : anh crop bien + nhan chuoi -> Module 3 (labels.txt + charset.txt)

QUAN TRONG: chia train/val THEO CLIP (detect, plate-roi) hoac THEO CHUOI BIEN (ocr), khong chia theo frame,
de cac frame gan giong nhau khong lot vao ca train lan val (tranh thoi phong mAP / Plate Acc).

Vi du:
  python scripts/prepare_data.py detect    --src data_source/frames --keep-classes 0,1,2,3
  python scripts/prepare_data.py plate-roi --src data_source/frames --vehicle-ids 0,1,2,3 --plate-id 4 --copies 2
  python scripts/prepare_data.py ocr       --src data_source/plates --labels-file data_source/plates/labels.txt
"""
import argparse
import hashlib
import random
import re
import shutil   
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.lprnet_ocr import DEFAULT_VN_CHARS  # noqa: E402
from models.tracker import extract_plate_search_roi  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
OUT = ROOT / "datasets" / "processed"


# ----------------------------------------------------------------------------- tien ich
def imread(p: Path):
    d = np.fromfile(str(p), dtype=np.uint8)
    return None if d.size == 0 else cv2.imdecode(d, cv2.IMREAD_COLOR)


def imwrite(p: Path, img, quality=95):
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        buf.tofile(str(p))


def parse_yolo(txt: Path):
    rows = []
    if not txt.exists():
        return rows
    for line in txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        t = line.split()
        if len(t) >= 5:
            try:
                rows.append((int(float(t[0])), *map(float, t[1:5])))
            except ValueError:
                continue
    return rows


def group_key(img: Path, src: Path, pattern: str) -> str:
    """Clip = thu muc cha neu anh nam trong thu muc con; neu khong thi bo so thu tu cuoi ten file."""
    if img.parent != src:
        return img.parent.name
    m = re.match(pattern, img.stem)
    return m.group(1) if m and m.group(1) else img.stem


def collect_images(src: Path):
    return sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS)


def split_groups(keys, val_ratio: float, seed: int):
    keys = sorted(set(keys))
    rnd = random.Random(seed)
    rnd.shuffle(keys)
    n_val = max(1, int(round(len(keys) * val_ratio))) if len(keys) > 1 else 0
    val = set(keys[:n_val])
    return {k: ("val" if k in val else "train") for k in keys}


def reset_dir(d: Path):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)


def to_set(s: str):
    return {int(x) for x in s.split(",") if x.strip() != ""}


# ----------------------------------------------------------------------------- detect
def cmd_detect(a):
    src = Path(a.src)
    keep = to_set(a.keep_classes)
    imgs = collect_images(src)
    split = split_groups([group_key(p, src, a.group_regex) for p in imgs], a.val_ratio, a.seed)
    root = OUT / "module1_vehicle_det"
    reset_dir(root)
    cnt = defaultdict(int)
    for p in imgs:
        g = group_key(p, src, a.group_regex)
        rows = [r for r in parse_yolo(p.with_suffix(".txt")) if r[0] in keep]
        if a.skip_empty and not rows:
            continue
        sp, stem = split[g], f"{g}__{p.stem}"
        (root / sp / "images").mkdir(parents=True, exist_ok=True)
        (root / sp / "labels").mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, root / sp / "images" / f"{stem}{p.suffix.lower()}")
        (root / sp / "labels" / f"{stem}.txt").write_text(
            "\n".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for _, x, y, w, h in rows), encoding="utf-8")
        cnt[sp] += 1
        cnt[sp + "_boxes"] += len(rows)
    print(f"[Module 1] {dict(cnt)} -> {root}")


# ----------------------------------------------------------------------------- plate-roi
def jitter_box(box, rnd):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    sw, sh = rnd.uniform(0.9, 1.1), rnd.uniform(0.9, 1.1)
    cx = (x1 + x2) / 2 + rnd.uniform(-0.05, 0.05) * w
    cy = (y1 + y2) / 2 + rnd.uniform(-0.05, 0.05) * h
    return (cx - w * sw / 2, cy - h * sh / 2, cx + w * sw / 2, cy + h * sh / 2)


def cmd_plate_roi(a):
    src = Path(a.src)
    veh_ids, plate_id = to_set(a.vehicle_ids), a.plate_id
    imgs = collect_images(src)
    split = split_groups([group_key(p, src, a.group_regex) for p in imgs], a.val_ratio, a.seed)
    root = OUT / "module2_plate_roi_det"
    reset_dir(root)
    rnd = random.Random(a.seed)
    cnt = defaultdict(int)

    for p in imgs:
        rows = parse_yolo(p.with_suffix(".txt"))
        vehicles = [r for r in rows if r[0] in veh_ids]
        plates = [r for r in rows if r[0] == plate_id]
        if not vehicles:
            continue
        img = imread(p)
        if img is None:
            continue
        H, W = img.shape[:2]
        g = group_key(p, src, a.group_regex)
        sp = split[g]

        pboxes = [((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H) for _, x, y, w, h in plates]
        for vi, (_, x, y, w, h) in enumerate(vehicles):
            vbox = ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)
            if (vbox[2] - vbox[0]) < a.min_vehicle_px:
                continue
            for k in range(a.copies):
                jb = vbox if k == 0 else jitter_box(vbox, rnd)  # mo phong box tracker bi nhieu
                roi, (rx1, ry1, rx2, ry2) = extract_plate_search_roi(img, np.array(jb, dtype=np.float32))
                rh, rw = roi.shape[:2]
                if rw < 48 or rh < 32:
                    continue
                labels = []
                for (px1, py1, px2, py2) in pboxes:
                    cx, cy = (px1 + px2) / 2, (py1 + py2) / 2
                    if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                        continue
                    ax1, ay1 = max(px1, rx1), max(py1, ry1)
                    ax2, ay2 = min(px2, rx2), min(py2, ry2)
                    if (ax2 - ax1) * (ay2 - ay1) < 0.6 * (px2 - px1) * (py2 - py1):
                        continue  # bien bi cat qua nhieu
                    labels.append(f"0 {((ax1 + ax2) / 2 - rx1) / rw:.6f} {((ay1 + ay2) / 2 - ry1) / rh:.6f} "
                                  f"{(ax2 - ax1) / rw:.6f} {(ay2 - ay1) / rh:.6f}")
                if not labels and rnd.random() > a.neg_keep:
                    continue
                stem = f"{g}__{p.stem}_v{vi}_{k}"
                imwrite(root / sp / "images" / f"{stem}.jpg", roi)
                (root / sp / "labels").mkdir(parents=True, exist_ok=True)
                (root / sp / "labels" / f"{stem}.txt").write_text("\n".join(labels), encoding="utf-8")
                cnt[sp] += 1
                cnt[sp + "_plates"] += len(labels)
    print(f"[Module 2] {dict(cnt)} -> {root}")


# ----------------------------------------------------------------------------- ocr
def clean_text(t: str, charset: str) -> str:
    t = re.sub(r"[^A-Z0-9]", "", t.upper())
    return "".join(c for c in t if c in charset)


def cmd_ocr(a):
    src = Path(a.src)
    charset = "".join(dict.fromkeys(Path(a.charset).read_text(encoding="utf-8").strip())) if a.charset else DEFAULT_VN_CHARS
    imgs = {p.name: p for p in collect_images(src)}

    items = []  # (path, text)
    if a.labels_file:
        for line in Path(a.labels_file).read_text(encoding="utf-8").splitlines():
            parts = line.strip().split("\t") if "\t" in line else line.strip().split(maxsplit=1)
            if len(parts) == 2 and Path(parts[0]).name in imgs:
                items.append((imgs[Path(parts[0]).name], clean_text(parts[1], charset)))
    else:  # nhan nam trong ten file: 29A12345_001.jpg
        for p in imgs.values():
            m = re.match(r"^([A-Za-z0-9\-\. ]+?)[_@]", p.stem + "_")
            if m:
                items.append((p, clean_text(m.group(1), charset)))

    items = [(p, t) for p, t in items if len(t) >= a.min_len]
    if not items:
        sys.exit("Khong co mau OCR hop le (kiem tra --labels-file / ten file / charset).")

    split = split_groups([t for _, t in items], a.val_ratio, a.seed)  # chia theo chuoi bien
    root = OUT / "module3_ocr"
    reset_dir(root)
    lines = {"train": [], "val": []}
    for i, (p, t) in enumerate(items):
        sp = split[t]
        name = f"{hashlib.md5(str(p).encode()).hexdigest()[:8]}_{i:06d}{p.suffix.lower()}"
        (root / sp / "images").mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, root / sp / "images" / name)
        lines[sp].append(f"{name}\t{t}")
    for sp, ls in lines.items():
        (root / sp).mkdir(parents=True, exist_ok=True)
        (root / sp / "labels.txt").write_text("\n".join(ls), encoding="utf-8")
    (root / "charset.txt").write_text(charset, encoding="utf-8")
    print(f"[Module 3] train={len(lines['train'])} val={len(lines['val'])} | charset={charset} -> {root}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--src", required=True)
        p.add_argument("--val-ratio", type=float, default=0.2)
        p.add_argument("--seed", type=int, default=42)

    p1 = sub.add_parser("detect"); common(p1)
    p1.add_argument("--keep-classes", default="0,1,2,3", help="id lop xe trong nhan goc, gop thanh vehicle=0")
    p1.add_argument("--group-regex", default=r"^(.*?)[_-]?\d+$", help="bo so frame cuoi ten file de lay ten clip")
    p1.add_argument("--skip-empty", action="store_true")
    p1.set_defaults(fn=cmd_detect)

    p2 = sub.add_parser("plate-roi"); common(p2)
    p2.add_argument("--vehicle-ids", default="0,1,2,3")
    p2.add_argument("--plate-id", type=int, required=True)
    p2.add_argument("--copies", type=int, default=2, help="so ROI/xe (ban >0 co jitter box)")
    p2.add_argument("--min-vehicle-px", type=int, default=80)
    p2.add_argument("--neg-keep", type=float, default=0.3, help="ti le giu ROI khong co bien")
    p2.add_argument("--group-regex", default=r"^(.*?)[_-]?\d+$")
    p2.set_defaults(fn=cmd_plate_roi)

    p3 = sub.add_parser("ocr"); common(p3)
    p3.add_argument("--labels-file", default="", help="TSV: ten_file<TAB>chuoi_bien. Bo trong -> lay tu ten file")
    p3.add_argument("--charset", default="", help="file charset (mac dinh bang ky tu bien VN)")
    p3.add_argument("--min-len", type=int, default=5)
    p3.set_defaults(fn=cmd_ocr)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
