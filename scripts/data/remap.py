from __future__ import annotations

from collections import Counter
from pathlib import Path
import yaml

DATASET_DIR = Path(r"E:\DuAn\Tiny_model_v2\vietnam-vehicle-detection.v1i.yolov11 (1)")

OLD_NAMES = ["bus", "car", "motorcycle", "truck"]
TARGET_NAMES = ["car", "motorcycle", "truck", "bus"]

# Ánh xạ ID cũ -> ID mới theo đặc tả v5.1: 0: car, 1: motorcycle, 2: truck, 3: bus
ID_MAP: dict[int, int] = {
    0: 3,  # bus: 0 -> 3
    1: 0,  # car: 1 -> 0
    2: 1,  # motorcycle: 2 -> 1
    3: 2,  # truck: 3 -> 2
}


def main() -> None:
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {DATASET_DIR}")

    yaml_path = DATASET_DIR / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình: {yaml_path}")

    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    current_names = [str(x).strip() for x in cfg.get("names", [])]

    if current_names == TARGET_NAMES:
        print("Dataset đã ở đúng thứ tự ['car', 'motorcycle', 'truck', 'bus']. Bỏ qua để tránh ánh xạ lặp.")
        return

    if current_names != OLD_NAMES:
        raise ValueError(
            f"Danh sách lớp hiện tại {current_names} không khớp với bộ gốc {OLD_NAMES}. Dừng để đảm bảo an toàn."
        )

    before_counts: Counter[int] = Counter()
    after_counts: Counter[int] = Counter()
    updated_files = 0
    total_boxes = 0

    for split in ("train", "valid", "val", "test"):
        lbl_dir = DATASET_DIR / split / "labels"
        if not lbl_dir.is_dir():
            continue

        for txt_path in sorted(lbl_dir.glob("*.txt")):
            raw_lines = [line.strip() for line in txt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not raw_lines:
                continue

            new_lines: list[str] = []
            for line in raw_lines:
                parts = line.split()
                old_id = int(parts[0])
                if old_id not in ID_MAP:
                    raise ValueError(f"Phát hiện class_id lạ ({old_id}) trong tệp: {txt_path}")

                new_id = ID_MAP[old_id]
                before_counts[old_id] += 1
                after_counts[new_id] += 1
                total_boxes += 1
                new_lines.append(" ".join([str(new_id), *parts[1:]]))

            txt_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            updated_files += 1

    # Xóa file .cache cũ (nếu có) để tránh Ultralytics đọc lại nhãn cũ
    for cache_file in DATASET_DIR.rglob("*.cache"):
        cache_file.unlink()

    # Cập nhật lại data.yaml theo đúng thứ tự mới và chuẩn hóa đường dẫn tương đối
    cfg["nc"] = len(TARGET_NAMES)
    cfg["names"] = TARGET_NAMES
    if (DATASET_DIR / "train" / "images").is_dir():
        cfg["train"] = "train/images"
    if (DATASET_DIR / "valid" / "images").is_dir():
        cfg["val"] = "valid/images"
    elif (DATASET_DIR / "val" / "images").is_dir():
        cfg["val"] = "val/images"
    if (DATASET_DIR / "test" / "images").is_dir():
        cfg["test"] = "test/images"

    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    print(f"Hoàn tất ánh xạ {updated_files} tệp nhãn ({total_boxes} bounding boxes).")
    print("\nThống kê kiểm chứng theo từng lớp:")
    for new_idx, cls_name in enumerate(TARGET_NAMES):
        old_idx = OLD_NAMES.index(cls_name)
        print(
            f"  - {cls_name:10s}: ID {old_idx} ({before_counts[old_idx]:5d} boxes) -> ID {new_idx} ({after_counts[new_idx]:5d} boxes)"
        )


if __name__ == "__main__":
    main()