from __future__ import annotations

import argparse
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Làm sạch nhãn YOLO: xóa box w<=0 / h<=0 và chuẩn hóa tọa độ.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Thư mục gốc dataset (vd: data/m1_dataset)")
    parser.add_argument("--nc", type=int, default=None, help="Số lớp hợp lệ để kiểm tra class_id (vd: 4 cho M1, 2 cho M2)")
    parser.add_argument("--min-size", type=float, default=1e-5, help="Ngưỡng w, h chuẩn hóa tối thiểu (> 0)")
    return parser.parse_args()


def clean_line(line: str, nc: int | None, min_size: float) -> str | None:
    parts = line.strip().split()
    if len(parts) < 5:
        return None

    try:
        cls_id = int(float(parts[0]))
        coords = [float(x) for x in parts[1:]]
    except ValueError:
        return None

    if nc is not None and not (0 <= cls_id < nc):
        return None
    if not all(math.isfinite(v) for v in coords):
        return None

    if len(coords) == 4:
        cx, cy, bw, bh = coords
        x1, y1 = cx - bw / 2.0, cy - bh / 2.0
        x2, y2 = cx + bw / 2.0, cy + bh / 2.0
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs, ys = coords[0::2], coords[1::2]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
    else:
        return None

    # Kẹp tọa độ an toàn trong [0, 1]
    x1 = min(max(x1, 0.0), 1.0)
    y1 = min(max(y1, 0.0), 1.0)
    x2 = min(max(x2, 0.0), 1.0)
    y2 = min(max(y2, 0.0), 1.0)

    bw = x2 - x1
    bh = y2 - y1
    if bw <= min_size or bh <= min_size:
        return None

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def main() -> None:
    args = parse_args()
    labels_root = args.dataset_dir.resolve() / "labels"
    if not labels_root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục labels tại: {labels_root}")

    files_checked = 0
    files_modified = 0
    lines_removed = 0

    for txt_path in sorted(labels_root.rglob("*.txt")):
        files_checked += 1
        raw_lines = txt_path.read_text(encoding="utf-8").splitlines()
        cleaned: list[str] = []
        removed_here = 0

        for ln in raw_lines:
            if not ln.strip():
                continue
            fixed = clean_line(ln, nc=args.nc, min_size=args.min_size)
            if fixed is None:
                removed_here += 1
            else:
                cleaned.append(fixed)

        if removed_here > 0:
            files_modified += 1
            lines_removed += removed_here
            txt_path.write_text(("\n".join(cleaned) + "\n") if cleaned else "", encoding="utf-8")
            print(f"[Đã sửa] {txt_path.relative_to(labels_root)}: xóa {removed_here} box lỗi")

    for cache_file in labels_root.glob("*.cache"):
        cache_file.unlink()

    print(f"\nHoàn tất: kiểm tra {files_checked} tệp | sửa {files_modified} tệp | loại bỏ {lines_removed} box lỗi.")


if __name__ == "__main__":
    main()