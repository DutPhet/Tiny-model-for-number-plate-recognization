from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shutil
import cv2
import numpy as np
import yaml


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() or (parent / "src").is_dir():
            return parent
    return here.parents[2]


ROOT = _find_project_root()
DEFAULT_SRC_DIR = ROOT / "Vietnamese license plates 1.v1i.yolov11 (1)"
DEFAULT_M2_DIR = ROOT / "data" / "m2_dataset"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_NAMES = ["plate_1line", "plate_2line"]
SPLIT_MAP = {
    "train": "train",
    "valid": "val",
    "val": "val",
    "test": "test",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tách nhãn gốc thành plate_1line (0) / plate_2line (1) và gộp vào data/m2_dataset."
    )
    parser.add_argument("--src-dir", type=Path, default=DEFAULT_SRC_DIR)
    parser.add_argument("--m2-dir", type=Path, default=DEFAULT_M2_DIR)
    parser.add_argument(
        "--aspect-split",
        type=float,
        default=2.2,
        help="Ngưỡng tỉ lệ chiều rộng/chiều cao (px) tách plate_1line (>=2.2) và plate_2line (<2.2)",
    )
    parser.add_argument(
        "--skip-empty",
        action="store_true",
        help="Bỏ qua các ảnh không có nhãn biển số trong bộ nguồn",
    )
    return parser.parse_args()


def read_image_hw(img_path: Path) -> tuple[int, int] | None:
    """Đọc chiều cao, chiều rộng ảnh an toàn với đường dẫn có dấu cách / ký tự Unicode."""
    buf = np.fromfile(str(img_path), dtype=np.uint8)
    if buf.size == 0:
        return None
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return int(img.shape[0]), int(img.shape[1])


def parse_yolo_line_to_xywhn(line: str) -> tuple[float, float, float, float] | None:
    """Hỗ trợ cả YOLO bbox (5 cột) và polygon segmentation Roboflow (>5 cột)."""
    parts = line.strip().split()
    if len(parts) < 5:
        return None

    coords = [float(x) for x in parts[1:]]
    if len(coords) == 4:
        cx, cy, bw, bh = coords
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs = coords[0::2]
        ys = coords[1::2]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        bw = x2 - x1
        bh = y2 - y1
    else:
        return None

    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    bw = min(max(bw, 0.0), 1.0)
    bh = min(max(bh, 0.0), 1.0)
    if bw <= 0.0 or bh <= 0.0:
        return None
    return cx, cy, bw, bh


def main() -> None:
    args = parse_args()
    src_dir = args.src_dir.resolve()
    m2_dir = args.m2_dir.resolve()

    if not src_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn: {src_dir}")

    src_yaml = src_dir / "data.yaml"
    if src_yaml.is_file():
        src_cfg = yaml.safe_load(src_yaml.read_text(encoding="utf-8")) or {}
        print(f"[Info] Nhãn gốc trong {src_yaml.name}: {src_cfg.get('names')}")

    added_imgs: Counter[str] = Counter()
    added_boxes: Counter[int] = Counter()
    skipped_empty = 0
    skipped_corrupt = 0

    for src_split, dst_split in SPLIT_MAP.items():
        src_img_dir = src_dir / src_split / "images"
        src_lbl_dir = src_dir / src_split / "labels"
        if not src_img_dir.is_dir():
            continue

        dst_img_dir = m2_dir / "images" / dst_split
        dst_lbl_dir = m2_dir / "labels" / dst_split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(src_img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue

            src_lbl = src_lbl_dir / f"{img_path.stem}.txt"
            raw_lines = (
                [ln.strip() for ln in src_lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if src_lbl.is_file()
                else []
            )

            if not raw_lines and args.skip_empty:
                skipped_empty += 1
                continue

            hw = read_image_hw(img_path)
            if hw is None:
                skipped_corrupt += 1
                continue
            h_img, w_img = hw

            converted_lines: list[str] = []
            for line in raw_lines:
                parsed = parse_yolo_line_to_xywhn(line)
                if parsed is None:
                    continue
                cx, cy, bw, bh = parsed
                pw = bw * w_img
                ph = bh * h_img
                aspect = pw / max(ph, 1e-6)

                # 0: plate_1line, 1: plate_2line
                cls_id = 0 if aspect >= args.aspect_split else 1
                converted_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                added_boxes[cls_id] += 1

            if not converted_lines and args.skip_empty:
                skipped_empty += 1
                continue

            out_stem = f"vnlp__{img_path.stem}"
            shutil.copy2(img_path, dst_img_dir / f"{out_stem}{img_path.suffix.lower()}")
            (dst_lbl_dir / f"{out_stem}.txt").write_text(
                ("\n".join(converted_lines) + "\n") if converted_lines else "",
                encoding="utf-8",
            )
            added_imgs[dst_split] += 1

    # Cập nhật data.yaml chuẩn 2 lớp cho M2
    data_yaml = {
        "path": str(m2_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(TARGET_NAMES),
        "names": TARGET_NAMES,
    }
    (m2_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # Xóa cache cũ để Ultralytics nhận toàn bộ ảnh mới gộp
    for cache_file in (m2_dir / "labels").glob("*.cache"):
        cache_file.unlink()

    # Thống kê tổng dataset M2 sau khi gộp
    total_imgs: Counter[str] = Counter()
    total_boxes: Counter[int] = Counter()
    for sp in ("train", "val", "test"):
        img_d = m2_dir / "images" / sp
        lbl_d = m2_dir / "labels" / sp
        if img_d.is_dir():
            total_imgs[sp] = sum(1 for p in img_d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if lbl_d.is_dir():
            for txt_p in lbl_d.glob("*.txt"):
                for ln in txt_p.read_text(encoding="utf-8").splitlines():
                    ln = ln.strip()
                    if ln:
                        total_boxes[int(ln.split()[0])] += 1

    print("\n=== HOÀN TẤT TÁCH 1/2 DÒNG & GỘP VÀO M2 DATASET ===")
    print(f"Nguồn đã gộp: {src_dir.name}")
    print(f"  - Đã thêm mới : train={added_imgs['train']}, val={added_imgs['val']}, test={added_imgs['test']}")
    print(f"  - Nhãn mới    : plate_1line(0)={added_boxes[0]}, plate_2line(1)={added_boxes[1]}")
    if skipped_empty or skipped_corrupt:
        print(f"  - Bỏ qua      : rỗng={skipped_empty}, ảnh lỗi={skipped_corrupt}")
    print("\nTổng quy mô data/m2_dataset sau khi gộp:")
    for sp in ("train", "val", "test"):
        print(f"  - {sp:5s}: {total_imgs[sp]:5d} ảnh")
    print(f"  - Tổng boxes  : plate_1line(0)={total_boxes[0]}, plate_2line(1)={total_boxes[1]}")


if __name__ == "__main__":
    main()