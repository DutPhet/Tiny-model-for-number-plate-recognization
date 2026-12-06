from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random
import shutil
import cv2


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() or (parent / "src").is_dir():
            return parent
    return here.parents[2]


ROOT = _find_project_root()
DEFAULT_M2_DIR = ROOT / "data" / "m2_dataset"
DEFAULT_OUT_DIR = ROOT / "data" / "m2_dataset_filtered_out"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lọc bỏ ảnh crop xe quá nhỏ hoặc quá mờ khỏi data M2 (giữ nguyên split chống leakage)."
    )
    parser.add_argument("--m2-dir", type=Path, default=DEFAULT_M2_DIR)
    parser.add_argument("--trash-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-w", type=int, default=80, help="Chiều rộng tối thiểu của ảnh xe (px)")
    parser.add_argument("--min-h", type=int, default=80, help="Chiều cao tối thiểu của ảnh xe (px)")
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=40.0,
        help="Ngưỡng độ nét Laplacian Var tối thiểu (tăng lên 60-80 nếu muốn lọc gắt hơn)",
    )
    parser.add_argument(
        "--plate-model",
        type=str,
        default="",
        help="(Tùy chọn) Đường dẫn model YOLO phát hiện biển pretrained để lọc bớt xe không có biển, chỉ giữ lại tỷ lệ --neg-ratio làm mẫu âm",
    )
    parser.add_argument("--plate-conf", type=float, default=0.25)
    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=0.12,
        help="Tỷ lệ xe không có biển giữ lại làm mẫu âm so với số xe có biển (mặc định 0.12 = 12%%)",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def move_sample(img_path: Path, lbl_path: Path, trash_root: Path, reason: str, split: str) -> None:
    dst_img_dir = trash_root / reason / "images" / split
    dst_lbl_dir = trash_root / reason / "labels" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    shutil.move(str(img_path), str(dst_img_dir / img_path.name))
    if lbl_path.is_file():
        shutil.move(str(lbl_path), str(dst_lbl_dir / lbl_path.name))


def compute_sharpness(img_bgr) -> float:
    """Đo độ nét vùng 70% phía dưới của xe (nơi biển số thường xuất hiện)."""
    h, w = img_bgr.shape[:2]
    roi = img_bgr[int(h * 0.25) : h, 0:w]
    if roi.size == 0:
        roi = img_bgr
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main() -> None:
    args = parse_args()
    m2_dir = args.m2_dir.resolve()
    trash_dir = args.trash_dir.resolve()

    if not m2_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục M2: {m2_dir}")

    plate_detector = None
    if args.plate_model:
        from ultralytics import YOLO

        plate_detector = YOLO(args.plate_model)

    rng = random.Random(args.seed)
    stats = Counter()

    for split in SPLITS:
        img_dir = m2_dir / "images" / split
        lbl_dir = m2_dir / "labels" / split
        if not img_dir.is_dir():
            continue

        surviving: list[tuple[Path, Path, float]] = []

        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                move_sample(img_path, lbl_path, trash_dir, "corrupt", split)
                stats["corrupt"] += 1
                continue

            h, w = img.shape[:2]
            if w < args.min_w or h < args.min_h:
                move_sample(img_path, lbl_path, trash_dir, "too_small", split)
                stats["too_small"] += 1
                continue

            sharp = compute_sharpness(img)
            if sharp < args.min_sharpness:
                move_sample(img_path, lbl_path, trash_dir, "too_blurry", split)
                stats["too_blurry"] += 1
                continue

            surviving.append((img_path, lbl_path, sharp))

        # Tùy chọn: nếu có model phát hiện biển pretrained, lọc bớt xe không có biển
        if plate_detector is not None and surviving:
            positives: list[tuple[Path, Path, float]] = []
            negatives: list[tuple[Path, Path, float]] = []

            batch_size = 32
            for start in range(0, len(surviving), batch_size):
                chunk = surviving[start : start + batch_size]
                results = plate_detector.predict(
                    source=[str(item[0]) for item in chunk],
                    conf=args.plate_conf,
                    imgsz=384,
                    device=args.device,
                    verbose=False,
                )
                for item, res in zip(chunk, results):
                    has_plate = res.boxes is not None and len(res.boxes) > 0
                    if has_plate:
                        positives.append(item)
                    else:
                        negatives.append(item)

            keep_neg_n = max(1, int(round(len(positives) * args.neg_ratio))) if positives else 0
            rng.shuffle(negatives)
            kept_neg = negatives[:keep_neg_n]
            dropped_neg = negatives[keep_neg_n:]

            for img_p, lbl_p, _ in dropped_neg:
                move_sample(img_p, lbl_p, trash_dir, "excess_no_plate", split)
                stats["excess_no_plate"] += 1

            kept_count = len(positives) + len(kept_neg)
            print(
                f"[{split:5s}] Giữ lại {kept_count:5d} ảnh "
                f"(có biển: {len(positives)}, mẫu âm không biển: {len(kept_neg)}, "
                f"loại bớt không biển: {len(dropped_neg)})"
            )
        else:
            kept_count = len(surviving)
            print(f"[{split:5s}] Giữ lại {kept_count:5d} ảnh đạt ngưỡng kích thước & độ nét.")

        stats[f"kept_{split}"] = kept_count

    for cache_file in (m2_dir / "labels").glob("*.cache"):
        cache_file.unlink()

    print("\n=== TỔNG KẾT LỌC DATA MODULE 2 ===")
    print(f"  - Loại do quá nhỏ (< {args.min_w}x{args.min_h}px) : {stats['too_small']}")
    print(f"  - Loại do quá mờ (sharpness < {args.min_sharpness})  : {stats['too_blurry']}")
    if args.plate_model:
        print(f"  - Loại do dư xe không biển        : {stats['excess_no_plate']}")
    print(f"  - Còn lại trong data/m2_dataset   : train={stats['kept_train']}, val={stats['kept_val']}, test={stats['kept_test']}")
    print(f"  - Ảnh bị lọc được chuyển sang     : {trash_dir}")


if __name__ == "__main__":
    main()