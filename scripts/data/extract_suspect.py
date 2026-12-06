import shutil
from collections import defaultdict
from pathlib import Path
import cv2
from ultralytics import YOLO

AUTO_LABELED_DIR = Path(r"E:\DuAn\Tiny_model_v2\data\CCTV-giao-thong-da-nang\auto_labeled")
IMG_DIR = AUTO_LABELED_DIR / "images"
LBL_DIR = AUTO_LABELED_DIR / "labels"
SUSPECT_ROOT = AUTO_LABELED_DIR / "_suspects"
CLS_WEIGHTS = Path(r"E:\DuAn\Tiny_model_v2\data\_tmp_teacher_cls\runs\vn_vehicle_cls\weights\best.pt")

BATCH_SIZE = 4
IMG_SIZE_DET = 1280
IMG_SIZE_CLS = 128
CROP_PADDING = 0.12  # Mở rộng lề 12% để nhìn rõ cả đầu/đuôi xe khi duyệt bằng mắt


def box_iou(b1, b2) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (area1 + area2 - inter + 1e-6)


def save_crop(img, box_xyxy, out_path: Path):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    pad_w = (x2 - x1) * CROP_PADDING
    pad_h = (y2 - y1) * CROP_PADDING
    cx1 = max(0, int(x1 - pad_w))
    cy1 = max(0, int(y1 - pad_h))
    cx2 = min(w, int(x2 + pad_w))
    cy2 = min(h, int(y2 + pad_h))
    crop = img[cy1:cy2, cx1:cx2]
    if crop.size > 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])


def extract_suspects():
    if not CLS_WEIGHTS.exists():
        raise FileNotFoundError(f"Không tìm thấy model phân loại tại: {CLS_WEIGHTS}")

    if SUSPECT_ROOT.exists():
        shutil.rmtree(SUSPECT_ROOT)
    SUSPECT_ROOT.mkdir(parents=True, exist_ok=True)

    cls_model = YOLO(str(CLS_WEIGHTS))
    cls_idx_to_id = {
        k: int(v.split("_")[1])
        for k, v in cls_model.names.items()
        if v.startswith("cls_")
    }

    try:
        det_model = YOLO("yolo11x.pt")
    except Exception:
        det_model = YOLO("yolov8x.pt")

    ALL_VEHICLE_COCO = [1, 2, 3, 5, 7]
    imgs = sorted(p for p in IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    total = len(imgs)
    counts = defaultdict(int)

    print(f"Đang quét {total} ảnh để gom các nhãn nghi ngờ sai...")
    for i in range(0, total, BATCH_SIZE):
        batch_paths = [str(p) for p in imgs[i : i + BATCH_SIZE]]
        det_results = det_model.predict(
            source=batch_paths,
            imgsz=IMG_SIZE_DET,
            conf=0.35,
            iou=0.5,
            classes=ALL_VEHICLE_COCO,
            half=True,
            verbose=False,
        )

        for res in det_results:
            img_path = Path(res.path)
            lbl_path = LBL_DIR / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            lines = [l.strip() for l in lbl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if not lines:
                continue

            img = res.orig_img
            h, w = img.shape[:2]

            # Lấy thông tin detector để đối chiếu độ tự tin & loại COCO
            det_boxes = []
            if res.boxes is not None:
                for b in res.boxes:
                    det_boxes.append((
                        b.xyxy[0].tolist(),
                        float(b.conf.item()),
                        int(b.cls.item()),
                    ))

            crops = []
            meta = []
            for line_idx, line in enumerate(lines):
                parts = line.split()
                if len(parts) < 5:
                    continue
                cur_id = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])
                x1, y1 = max(0.0, (xc - bw / 2) * w), max(0.0, (yc - bh / 2) * h)
                x2, y2 = min(float(w), (xc + bw / 2) * w), min(float(h), (yc + bh / 2) * h)

                crop = img[int(y1):int(y2), int(x1):int(x2)]
                if crop.size == 0:
                    continue

                # Khớp với det_box tương ứng
                best_iou, det_conf, coco_cls = 0.0, 1.0, -1
                for d_xyxy, d_conf, d_cls in det_boxes:
                    iou = box_iou((x1, y1, x2, y2), d_xyxy)
                    if iou > best_iou:
                        best_iou, det_conf, coco_cls = iou, d_conf, d_cls

                crops.append(crop)
                meta.append((line_idx, cur_id, (x1, y1, x2, y2), det_conf, coco_cls))

            if not crops:
                continue

            cls_results = cls_model.predict(source=crops, imgsz=IMG_SIZE_CLS, verbose=False)
            for c_res, (line_idx, cur_id, xyxy, det_conf, coco_cls) in zip(cls_results, meta):
                probs = c_res.probs.data.tolist()
                ranked = sorted(
                    [(cls_idx_to_id[idx], p) for idx, p in enumerate(probs) if idx in cls_idx_to_id],
                    key=lambda x: x[1],
                    reverse=True,
                )
                top1_id, top1_p = ranked[0]
                alt_id, alt_p = next(((cid, p) for cid, p in ranked if cid != cur_id), (cur_id, 0.0))

                # 1. Nghi ngờ bắt nhầm vật thể không phải xe (độ tự tin detector thấp)
                if det_conf < 0.52 and top1_p < 0.80:
                    folder = "_suspect_xoa_box"
                    fname = f"{img_path.stem}__line{line_idx:03d}__cur{cur_id}.jpg"
                    save_crop(img, xyxy, SUSPECT_ROOT / folder / fname)
                    counts[folder] += 1
                    continue

                # Bộ phân loại thiếu tự tin (< 0.85) hoặc lệch với dự đoán gốc của yolo11x.
                coco_says_big = coco_cls in {5, 7}  # bus hoặc truck trong COCO
                coco_says_2wheel = coco_cls in {1, 3}
                is_general_suspect = (
                    top1_p < 0.85
                    or (cur_id in {0, 1} and coco_says_big)
                    or (cur_id != 1 and coco_says_2wheel)
                )

                if is_general_suspect and alt_id != cur_id:
                    folder = f"_suspect_{cur_id}_sang_{alt_id}"
                    fname = f"{img_path.stem}__line{line_idx:03d}__cur{cur_id}__new{alt_id}.jpg"
                    save_crop(img, xyxy, SUSPECT_ROOT / folder / fname)
                    counts[folder] += 1

        done = min(i + BATCH_SIZE, total)
        if done % (BATCH_SIZE * 50) == 0 or done == total:
            print(f"Tiến độ quét: {done}/{total} ảnh...")

    print("\nHoàn tất gom ảnh nghi ngờ tại:", SUSPECT_ROOT)
    for folder, cnt in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  - {folder}: {cnt} ảnh")


if __name__ == "__main__":
    extract_suspects()
