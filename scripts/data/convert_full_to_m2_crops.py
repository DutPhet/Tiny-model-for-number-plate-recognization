from pathlib import Path
import cv2
from ultralytics import YOLO

# Đường dẫn tới thư mục ảnh/nhãn toàn cảnh bạn vừa tải từ Roboflow
SRC_IMG_DIR = Path(r"E:\DuAn\Tiny_model_v2\data\raw_plate_full\images")
SRC_LBL_DIR = Path(r"E:\DuAn\Tiny_model_v2\data\raw_plate_full\labels")

# Thư mục xuất ra ảnh crop xe + nhãn biển số 2 lớp chuẩn M2
OUT_IMG_DIR = Path(r"E:\DuAn\Tiny_model_v2\data\m2_from_full\images")
OUT_LBL_DIR = Path(r"E:\DuAn\Tiny_model_v2\data\m2_from_full\labels")

# Dùng yolo11n.pt (COCO: 2=car, 3=motorcycle, 5=bus, 7=truck) hoặc best.pt của M1 (1..5)
DETECTOR_WEIGHTS = "yolo11n.pt"
VEHICLE_CLS_IDS = {2, 3, 5, 7}  # Đổi thành {1, 2, 3, 4, 5} nếu dùng best.pt của M1
PAD_RATIO = 0.08  # Đúng chuẩn mục 3.2 & 5.1 đặc tả


def main():
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_LBL_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(DETECTOR_WEIGHTS)

    saved_crops = 0
    for img_path in sorted(SRC_IMG_DIR.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        lbl_path = SRC_LBL_DIR / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h_img, w_img = img.shape[:2]

        # Đọc tọa độ pixel của các biển số gốc trên ảnh toàn cảnh
        gt_plates = []
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            _, cx, cy, bw, bh = map(float, parts)
            px1 = (cx - bw / 2.0) * w_img
            py1 = (cy - bh / 2.0) * h_img
            px2 = (cx + bw / 2.0) * w_img
            py2 = (cy + bh / 2.0) * h_img
            gt_plates.append((px1, py1, px2, py2))

        if not gt_plates:
            continue

        # Phát hiện xe trên ảnh gốc và cắt crop + quy đổi tọa độ biển số
        res = model.predict(img, conf=0.35, verbose=False)[0]
        for idx, box in enumerate(res.boxes):
            if int(box.cls[0]) not in VEHICLE_CLS_IDS:
                continue
            vx1, vy1, vx2, vy2 = box.xyxy[0].tolist()
            pad_w = (vx2 - vx1) * PAD_RATIO
            pad_h = (vy2 - vy1) * PAD_RATIO
            cx1 = max(0, int(round(vx1 - pad_w)))
            cy1 = max(0, int(round(vy1 - pad_h)))
            cx2 = min(w_img, int(round(vx2 + pad_w)))
            cy2 = min(h_img, int(round(vy2 + pad_h)))
            crop_w, crop_h = cx2 - cx1, cy2 - cy1
            if crop_w < 32 or crop_h < 32:
                continue

            new_labels = []
            for px1, py1, px2, py2 in gt_plates:
                pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
                # Chỉ giữ biển số có tâm nằm gọn bên trong khung xe vừa cắt
                if not (cx1 <= pcx <= cx2 and cy1 <= pcy <= cy2):
                    continue

                nx1 = max(0.0, px1 - cx1)
                ny1 = max(0.0, py1 - cy1)
                nx2 = min(float(crop_w), px2 - cx1)
                ny2 = min(float(crop_h), py2 - cy1)
                nw, nh = nx2 - nx1, ny2 - ny1
                if nw < 8 or nh < 6:
                    continue

                # Phân loại tự động: tỷ lệ rộng/cao >= 2.2 -> plate_1line (0), ngược lại -> plate_2line (1)
                plate_cls = 0 if (nw / nh) >= 2.2 else 1
                rcx = ((nx1 + nx2) / 2.0) / crop_w
                rcy = ((ny1 + ny2) / 2.0) / crop_h
                rw = nw / crop_w
                rh = nh / crop_h
                new_labels.append(f"{plate_cls} {rcx:.6f} {rcy:.6f} {rw:.6f} {rh:.6f}")

            if new_labels:
                stem = f"{img_path.stem}__crop{idx:02d}"
                cv2.imwrite(str(OUT_IMG_DIR / f"{stem}.jpg"), img[cy1:cy2, cx1:cx2])
                (OUT_LBL_DIR / f"{stem}.txt").write_text("\n".join(new_labels) + "\n", encoding="utf-8")
                saved_crops += 1

    print(f"Đã chuyển đổi xong {saved_crops} ảnh crop xe kèm nhãn biển số 2 lớp tại: {OUT_IMG_DIR.parent}")


if __name__ == "__main__":
    main()