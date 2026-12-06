import random
import shutil
from pathlib import Path
import cv2

AUTO_LABELED_DIR = Path(r"E:\DuAn\Tiny_model_v2\data\CCTV-giao-thong-da-nang\auto_labeled")
IMG_DIR = AUTO_LABELED_DIR / "images"
LBL_DIR = AUTO_LABELED_DIR / "labels"
PREVIEW_DIR = AUTO_LABELED_DIR / "_preview"

SAMPLE_COUNT = 60  # Số lượng ảnh lấy ngẫu nhiên để xem thử

# Màu sắc riêng (BGR) và tên gợi nhớ cho từng Class ID
CLASS_STYLES = {
    0: ((0, 165, 255), "ID 0"),          # Cam
    1: ((255, 200, 0), "ID 1"),          # Xanh lơ
    2: ((0, 255, 0), "ID 2 (car)"),      # Xanh lá
    3: ((0, 0, 255), "ID 3 (van)"),      # Đỏ
    4: ((255, 0, 255), "ID 4"),          # Tím
    5: ((0, 255, 255), "ID 5"),          # Vàng
}


def main():
    if not IMG_DIR.exists() or not LBL_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục images/labels tại {AUTO_LABELED_DIR}")

    if PREVIEW_DIR.exists():
        shutil.rmtree(PREVIEW_DIR)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    all_imgs = [p for p in IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not all_imgs:
        print("Thư mục images đang trống.")
        return

    random.seed(42)
    sampled = random.sample(all_imgs, min(SAMPLE_COUNT, len(all_imgs)))

    for img_path in sampled:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        lbl_path = LBL_DIR / f"{img_path.stem}.txt"
        if lbl_path.exists():
            lines = [l.strip() for l in lbl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            for line in lines:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])

                x1 = max(0, int((xc - bw / 2) * w))
                y1 = max(0, int((yc - bh / 2) * h))
                x2 = min(w - 1, int((xc + bw / 2) * w))
                y2 = min(h - 1, int((yc + bh / 2) * h))

                color, label_text = CLASS_STYLES.get(cls_id, ((255, 255, 255), f"ID {cls_id}"))
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

                # Vẽ nền chữ nhỏ trên góc khung để dễ đọc
                (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                ty1 = max(0, y1 - th - 6)
                cv2.rectangle(img, (x1, ty1), (x1 + tw + 6, ty1 + th + 6), color, -1)
                cv2.putText(img, label_text, (x1 + 3, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

        cv2.imwrite(str(PREVIEW_DIR / img_path.name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"Đã vẽ xong {len(sampled)} ảnh kiểm tra tại:\n{PREVIEW_DIR}")


if __name__ == "__main__":
    main()