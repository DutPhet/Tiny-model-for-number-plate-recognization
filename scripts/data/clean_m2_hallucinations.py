from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random
import shutil
import cv2
import numpy as np


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() or (parent / "src").is_dir():
            return parent
    return here.parents[2]


ROOT = _find_project_root()
DEFAULT_M2_DIR = ROOT / "data" / "m2_dataset"
DEFAULT_TRASH_DIR = ROOT / "data" / "m2_dataset_filtered_out"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lọc bỏ các nhãn biển số ảo (phủ kín ảnh xe, sai tỉ lệ, quá mờ) khỏi data/m2_dataset."
    )
    parser.add_argument("--m2-dir", type=Path, default=DEFAULT_M2_DIR)
    parser.add_argument("--trash-dir", type=Path, default=DEFAULT_TRASH_DIR)
    parser.add_argument("--max-bw", type=float, default=0.65, help="Chiều rộng biển tối đa so với chiều rộng xe")
    parser.add_argument("--max-bh", type=float, default=0.50, help="Chiều cao biển tối đa so với chiều cao xe")
    parser.add_argument("--max-area", type=float, default=0.22, help="Diện tích biển tối đa so với diện tích xe")
    parser.add_argument("--min-cy", type=float, default=0.30, help="Tâm biển theo chiều dọc phải >= 0.30 (tránh mũ BH/nóc xe)")
    parser.add_argument("--min-plate-w", type=int, default=18, help="Chiều rộng biển tối thiểu (px)")
    parser.add_argument("--min-plate-h", type=int, default=9, help="Chiều cao biển tối thiểu (px)")
    parser.add_argument("--min-sharpness", type=float, default=30.0, help="Độ nét Laplacian tối thiểu bên trong vùng biển")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def plate_sharpness_48(patch_bgr: np.ndarray) -> float:
    """Chuẩn hóa chiều cao 48px và tính phương sai Laplacian theo đúng đặc tả v5.1 §3.3."""
    h, w = patch_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return 0.0
    new_w = max(8, int(round(w * (48.0 / float(h)))))
    resized = cv2.resize(patch_bgr, (new_w, 48), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def move_to_trash(img_path: Path, lbl_path: Path, trash_dir: Path, reason: str, split: str) -> None:
    dst_img_dir = trash_dir / reason / "images" / split
    dst_lbl_dir = trash_dir / reason / "labels" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    shutil.move(str(img_path), str(dst_img_dir / img_path.name))
    if lbl_path.is_file():
        shutil.move(str(lbl_path), str(dst_lbl_dir / lbl_path.name))


def main() -> None:
    args = parse_args()
    m2_dir = args.m2_dir.resolve()
    trash_dir = args.trash_dir.resolve()

    if not m2_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục M2: {m2_dir}")

    stats = Counter()
    cls_counts = Counter()
    kept_samples: list[tuple[str, Path, list[tuple[int, int, int, int, int]]]] = []

    for split in SPLITS:
        img_dir = m2_dir / "images" / split
        lbl_dir = m2_dir / "labels" / split
        if not img_dir.is_dir():
            continue

        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                move_to_trash(img_path, lbl_path, trash_dir, "hallucinated_box", split)
                stats["removed"] += 1
                continue

            raw_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not raw_lines:
                move_to_trash(img_path, lbl_path, trash_dir, "hallucinated_box", split)
                stats["removed"] += 1
                continue

            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                move_to_trash(img_path, lbl_path, trash_dir, "corrupt", split)
                stats["removed"] += 1
                continue

            h_img, w_img = img.shape[:2]
            is_moto = img_path.stem.endswith("_motorcycle")

            valid_lines: list[str] = []
            valid_boxes_px: list[tuple[int, int, int, int, int]] = []

            for line in raw_lines:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:5])

                # 1. Chặn khung ảo phủ kín/quá lớn so với xe
                if bw > args.max_bw or bh > args.max_bh or (bw * bh) > args.max_area:
                    stats["drop_oversized"] += 1
                    continue

                # 2. Chặn vị trí phi lý ở mép trên cùng
                if cy < args.min_cy or cy > 0.96 or cx < 0.05 or cx > 0.95:
                    stats["drop_bad_pos"] += 1
                    continue

                pw = bw * w_img
                ph = bh * h_img
                if pw < args.min_plate_w or ph < args.min_plate_h:
                    stats["drop_too_small"] += 1
                    continue

                aspect = pw / max(ph, 1e-6)
                if aspect < 0.85 or aspect > 6.5:
                    stats["drop_bad_aspect"] += 1
                    continue

                x1 = max(0, int(round((cx - bw / 2.0) * w_img)))
                y1 = max(0, int(round((cy - bh / 2.0) * h_img)))
                x2 = min(w_img, int(round((cx + bw / 2.0) * w_img)))
                y2 = min(h_img, int(round((cy + bh / 2.0) * h_img)))
                patch = img[y1:y2, x1:x2]

                # 3. Kiểm tra độ nét thực tế bên trong vùng biển
                if plate_sharpness_48(patch) < args.min_sharpness:
                    stats["drop_blurry_plate"] += 1
                    continue

                # Xe máy VN luôn là plate_2line (1)
                final_cls = 1 if is_moto else (0 if aspect >= 2.2 else 1)
                valid_lines.append(f"{final_cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                valid_boxes_px.append((final_cls, x1, y1, x2, y2))
                cls_counts[final_cls] += 1

            if valid_lines:
                lbl_path.write_text("\n".join(valid_lines) + "\n", encoding="utf-8")
                stats[f"kept_{split}"] += 1
                kept_samples.append((split, img_path, valid_boxes_px))
            else:
                move_to_trash(img_path, lbl_path, trash_dir, "hallucinated_box", split)
                stats["removed"] += 1

    for cache_file in (m2_dir / "labels").glob("*.cache"):
        cache_file.unlink()

    # Xuất ảnh lưới 32 mẫu giữ lại để kiểm tra trực quan
    rng = random.Random(args.seed)
    preview_items = rng.sample(kept_samples, k=min(32, len(kept_samples)))
    if preview_items:
        tiles = []
        for sp, img_p, boxes in preview_items:
            im = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            if im is None:
                continue
            for cid, x1, y1, x2, y2 in boxes:
                color = (0, 255, 0) if cid == 0 else (255, 160, 0)
                cv2.rectangle(im, (x1, y1), (x2, y2), color, 2)
            tile = cv2.resize(im, (180, 180))
            cv2.putText(tile, f"{sp}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            tiles.append(tile)

        cols = 8
        while len(tiles) % cols != 0:
            tiles.append(np.zeros((180, 180, 3), dtype=np.uint8))
        rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
        cv2.imwrite(str(m2_dir / "m2_label_preview.jpg"), np.vstack(rows))

    print("=== KẾT QUẢ LỌC NHÃN ẢO MODULE 2 ===")
    print(f"  - Khung ảo phủ kín / quá lớn bị xóa : {stats['drop_oversized']}")
    print(f"  - Khung sai vị trí / tỉ lệ bị xóa   : {stats['drop_bad_pos'] + stats['drop_bad_aspect']}")
    print(f"  - Khung biển quá nhỏ / quá mờ bị xóa: {stats['drop_too_small'] + stats['drop_blurry_plate']}")
    print(f"  - Ảnh không còn biển đã loại bỏ     : {stats['removed']} (chuyển sang {trash_dir / 'hallucinated_box'})")
    print(f"  - Ảnh sạch giữ lại trong m2_dataset : train={stats['kept_train']}, val={stats['kept_val']}, test={stats['kept_test']}")
    print(f"  - Phân bố lớp sau lọc               : plate_1line(0)={cls_counts[0]}, plate_2line(1)={cls_counts[1]}")
    print(f"  - Ảnh xem trước 32 mẫu ngẫu nhiên   : {m2_dir / 'm2_label_preview.jpg'}")


if __name__ == "__main__":
    main()