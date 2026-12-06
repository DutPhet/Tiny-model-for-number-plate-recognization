import random
import shutil
from collections import defaultdict
from pathlib import Path
import cv2
from ultralytics import YOLO

CLEAN_DATASET_DIR = Path(r"E:\DuAn\Tiny_model_v2\data\m1_vn_vehicle-detect")
FRAMES_DIR = Path(r"E:\DuAn\Tiny_model_v2\data\CCTV-giao-thong-da-nang\frames")
OUT_DIR = Path(r"E:\DuAn\Tiny_model_v2\data\CCTV-giao-thong-da-nang\auto_labeled")
WORK_DIR = Path(r"E:\DuAn\Tiny_model_v2\data\_tmp_teacher_cls")

DET_CONF = 0.35          # Ngưỡng bắt xe chuẩn cho yolo11x (không vứt bỏ ảnh)
MIN_BOX_PX = 18          # Bỏ qua chấm xe quá nhỏ (< 18px) ở tít chân trời
MAX_CROPS_PER_CLASS = 2500
IMG_SIZE_DET = 1280
IMG_SIZE_CLS = 128
BATCH_SIZE = 4           # Giữ mức 4 để không tràn 8GB VRAM
M1_CLASS_COUNT = 4


def find_split_dirs(dataset_dir: Path) -> list[tuple[Path, Path]]:
    candidates = [
        (dataset_dir / "train" / "images", dataset_dir / "train" / "labels"),
        (dataset_dir / "valid" / "images", dataset_dir / "valid" / "labels"),
        (dataset_dir / "val" / "images", dataset_dir / "val" / "labels"),
        (dataset_dir / "images" / "train", dataset_dir / "labels" / "train"),
        (dataset_dir / "images" / "valid", dataset_dir / "labels" / "valid"),
        (dataset_dir / "images" / "val", dataset_dir / "labels" / "val"),
    ]
    found = [(img_d, lbl_d) for img_d, lbl_d in candidates if img_d.exists() and lbl_d.exists()]
    if not found:
        raise FileNotFoundError(f"Không tìm thấy thư mục images/labels trong {dataset_dir}")
    return found


def train_vehicle_classifier() -> YOLO:
    best_weights = WORK_DIR / "runs" / "vn_vehicle_cls" / "weights" / "best.pt"
    if best_weights.exists():
        print(f"Dùng lại model phân loại đã train: {best_weights}")
        return YOLO(str(best_weights))

    split_dirs = find_split_dirs(CLEAN_DATASET_DIR)
    crops_by_cls: dict[int, list[Path]] = defaultdict(list)
    crop_cache = WORK_DIR / "raw_crops"
    if crop_cache.exists():
        shutil.rmtree(crop_cache)
    crop_cache.mkdir(parents=True, exist_ok=True)

    for img_dir, lbl_dir in split_dirs:
        for lbl_file in lbl_dir.glob("*.txt"):
            lines = [l.strip() for l in lbl_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            if not lines:
                continue
            img_path = next(
                (img_dir / f"{lbl_file.stem}{ext}" for ext in [".jpg", ".jpeg", ".png"]
                 if (img_dir / f"{lbl_file.stem}{ext}").exists()),
                None,
            )
            if img_path is None:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            for idx, line in enumerate(lines):
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                if not 0 <= cls_id < M1_CLASS_COUNT:
                    continue
                if len(crops_by_cls[cls_id]) >= MAX_CROPS_PER_CLASS:
                    continue
                xc, yc, bw, bh = map(float, parts[1:5])
                x1, y1 = max(0, int((xc - bw / 2) * w)), max(0, int((yc - bh / 2) * h))
                x2, y2 = min(w, int((xc + bw / 2) * w)), min(h, int((yc + bh / 2) * h))
                if (x2 - x1) < MIN_BOX_PX or (y2 - y1) < MIN_BOX_PX:
                    continue
                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                out_p = crop_cache / f"cls_{cls_id}__{lbl_file.stem}__{idx}.jpg"
                cv2.imwrite(str(out_p), crop)
                crops_by_cls[cls_id].append(out_p)

    ds_dir = WORK_DIR / "cls_dataset"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    random.seed(42)
    for cls_id, files in sorted(crops_by_cls.items()):
        if len(files) < 10:
            continue
        random.shuffle(files)
        val_n = max(1, int(len(files) * 0.15))
        cls_folder = f"cls_{cls_id}"
        for split_name, split_files in [("val", files[:val_n]), ("train", files[val_n:])]:
            d = ds_dir / split_name / cls_folder
            d.mkdir(parents=True, exist_ok=True)
            for f in split_files:
                shutil.move(str(f), str(d / f.name))

    try:
        cls_model = YOLO("yolo11s-cls.pt")
    except Exception:
        cls_model = YOLO("yolov8s-cls.pt")

    cls_model.train(
        data=str(ds_dir),
        epochs=15,
        imgsz=IMG_SIZE_CLS,
        batch=64,
        workers=0,
        project=str(WORK_DIR / "runs"),
        name="vn_vehicle_cls",
        verbose=False,
    )
    shutil.rmtree(crop_cache, ignore_errors=True)
    shutil.rmtree(ds_dir, ignore_errors=True)
    return YOLO(str(best_weights))


def auto_label():
    cls_model = train_vehicle_classifier()
    cls_idx_to_target_id = {
        k: int(v.split("_")[1])
        for k, v in cls_model.names.items()
        if v.startswith("cls_")
    }

    try:
        det_model = YOLO("yolo11x.pt")
    except Exception:
        det_model = YOLO("yolov8x.pt")

    ALL_VEHICLE_COCO = [1, 2, 3, 5, 7]

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    out_img_dir = OUT_DIR / "images"
    out_lbl_dir = OUT_DIR / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    frames = sorted(p for p in FRAMES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    total = len(frames)
    labeled_images = 0
    total_boxes = 0

    print(f"\nBắt đầu gán nhãn toàn bộ {total} ảnh...")
    for i in range(0, total, BATCH_SIZE):
        batch_paths = [str(p) for p in frames[i : i + BATCH_SIZE]]
        results = det_model.predict(
            source=batch_paths,
            imgsz=IMG_SIZE_DET,
            conf=DET_CONF,
            iou=0.5,
            classes=ALL_VEHICLE_COCO,
            half=True,
            verbose=False,
        )

        for res in results:
            img_path = Path(res.path)
            boxes = res.boxes
            img = res.orig_img
            h, w = img.shape[:2]

            crops_to_cls = []
            crop_meta = []

            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    if (x2 - x1) < MIN_BOX_PX or (y2 - y1) < MIN_BOX_PX:
                        continue

                    crop = img[max(0, int(y1)):min(h, int(y2)), max(0, int(x1)):min(w, int(x2))]
                    if crop.size == 0:
                        continue

                    xc = ((x1 + x2) / 2.0) / w
                    yc = ((y1 + y2) / 2.0) / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h

                    crops_to_cls.append(crop)
                    crop_meta.append((xc, yc, bw, bh))

            yolo_lines = []
            if crops_to_cls:
                cls_results = cls_model.predict(source=crops_to_cls, imgsz=IMG_SIZE_CLS, verbose=False)
                for c_res, (xc, yc, bw, bh) in zip(cls_results, crop_meta):
                    top_idx = int(c_res.probs.top1)
                    if top_idx in cls_idx_to_target_id:
                        target_id = cls_idx_to_target_id[top_idx]
                        if not 0 <= target_id < M1_CLASS_COUNT:
                            continue
                        yolo_lines.append(f"{target_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            # Lưu toàn bộ ảnh + file nhãn tương ứng (kể cả ảnh đường vắng không có xe)
            shutil.copy2(img_path, out_img_dir / img_path.name)
            (out_lbl_dir / f"{img_path.stem}.txt").write_text(
                ("\n".join(yolo_lines) + "\n") if yolo_lines else "",
                encoding="utf-8",
            )
            labeled_images += 1
            total_boxes += len(yolo_lines)

        done = min(i + BATCH_SIZE, total)
        if done % (BATCH_SIZE * 25) == 0 or done == total:
            print(f"Tiến độ: {done}/{total} ảnh | Tổng nhãn đã tạo: {total_boxes}")

    print(f"\nHoàn tất! Đã gán nhãn xong toàn bộ {labeled_images} ảnh ({total_boxes} nhãn) tại:\n{OUT_DIR}")


if __name__ == "__main__":
    auto_label()
