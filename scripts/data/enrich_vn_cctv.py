from pathlib import Path
import json
import shutil

import cv2
import yaml

SRC_DIR = Path("raw/vietnam-vehicle-detection.v1i.yolov11")
DST_DIR = Path("data/m1_vn_vehicle-detect")
CHECK_BUS_DIR = DST_DIR / "_check_bus"
APPLY_CLEANED_CHECK = True

TARGET_IDS = {"car": 0, "motorcycle": 1, "truck": 2, "bus": 3}
TARGET_CLASS_NAMES = ("car", "motorcycle", "truck", "bus")
LEGACY_SIX_TO_TARGET_ID = (None, 1, 0, 0, 2, 3)


def save_crop(img_bgr, box, out_path):
    height, width = img_bgr.shape[:2]
    cx, cy, box_w, box_h = box
    x1 = max(0, int((cx - box_w / 2) * width))
    y1 = max(0, int((cy - box_h / 2) * height))
    x2 = min(width, int((cx + box_w / 2) * width))
    y2 = min(height, int((cy + box_h / 2) * height))
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(out_path), crop))


def apply_cleaned_checks():
    meta_path = DST_DIR / "_check_meta.json"
    if not meta_path.exists():
        print("Không tìm thấy file:", meta_path)
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fixed_count = 0
    for item in meta:
        if Path(item["crop_path"]).exists():
            continue
        label_path = Path(item["lbl_path"])
        lines = label_path.read_text(encoding="utf-8").splitlines()
        index = int(item["box_idx"])
        if index < len(lines):
            fields = lines[index].split()
            if fields:
                fields[0] = str(item["revert_to_id"])
                lines[index] = " ".join(fields)
                label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                fixed_count += 1
    print(f"Đã cập nhật {fixed_count} nhãn bus bị loại khỏi thư mục kiểm tra.")


def _class_names(value):
    if isinstance(value, dict):
        return [str(value.get(index, value.get(str(index), ""))).strip().lower()
                for index in range(len(value))]
    return [str(name).strip().lower() for name in value]


def main():
    if APPLY_CLEANED_CHECK:
        apply_cleaned_checks()
        return

    source_yaml = SRC_DIR / "data.yaml"
    source_config = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    source_names = _class_names(source_config["names"])
    if tuple(source_names) == TARGET_CLASS_NAMES:
        id_map = {index: index for index in range(len(TARGET_CLASS_NAMES))}
    elif len(source_names) == len(LEGACY_SIX_TO_TARGET_ID):
        id_map = dict(enumerate(LEGACY_SIX_TO_TARGET_ID))
    else:
        raise ValueError(
            "Thứ tự lớp nguồn phải là M1 4 lớp hoặc bộ 6 lớp theo thứ tự ID chuẩn."
        )

    if CHECK_BUS_DIR.exists():
        shutil.rmtree(CHECK_BUS_DIR)
    CHECK_BUS_DIR.mkdir(parents=True, exist_ok=True)
    metadata = []
    bus_count = 0

    for split in ("train", "valid", "test"):
        image_dir = SRC_DIR / split / "images"
        label_dir = SRC_DIR / split / "labels"
        if not image_dir.is_dir():
            continue
        output_split = "val" if split == "valid" else split
        output_images = DST_DIR / "images" / output_split
        output_labels = DST_DIR / "labels" / output_split
        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)

        for image_path in sorted(image_dir.glob("*.*")):
            if not image_path.is_file():
                continue
            shutil.copy2(image_path, output_images / image_path.name)
            source_label = label_dir / f"{image_path.stem}.txt"
            output_label = output_labels / f"{image_path.stem}.txt"
            boxes = []
            if source_label.is_file():
                for line in source_label.read_text(encoding="utf-8").splitlines():
                    fields = line.split()
                    if not fields:
                        continue
                    source_id = int(fields[0])
                    if source_id not in id_map:
                        raise ValueError(f"Class ID lạ {source_id} trong {source_label}")
                    target_id = id_map[source_id]
                    if target_id is None:
                        continue
                    coords = [float(value) for value in fields[1:5]]
                    boxes.append([target_id, *coords, target_id])

            image_bgr = None
            for index, box in enumerate(boxes):
                if box[0] != TARGET_IDS["bus"]:
                    continue
                if image_bgr is None:
                    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image_bgr is not None:
                    crop_path = CHECK_BUS_DIR / f"{output_split}__{image_path.stem}__{index}.jpg"
                    if save_crop(image_bgr, box[1:5], crop_path):
                        bus_count += 1
                        metadata.append({"crop_path": str(crop_path), "lbl_path": str(output_label),
                                         "box_idx": index, "revert_to_id": TARGET_IDS["truck"]})

            output_label.write_text(
                "\n".join(f"{box[0]} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f} {box[4]:.6f}" for box in boxes)
                + ("\n" if boxes else ""),
                encoding="utf-8",
            )

    (DST_DIR / "_check_meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Hoàn tất M1 4 lớp; đã trích {bus_count} bus crop để kiểm tra.")


if __name__ == "__main__":
    main()
