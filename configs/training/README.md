# Thư mục `configs/training/` — Cấu hình Huấn luyện (M1, M2, M3)

Tuân thủ **§2.1**, **§3.4A** và **§6.4** của đặc tả kỹ thuật v3.0.

## 1. Tệp trong Thư mục

| Tệp | Module | Mô tả |
| :--- | :--- | :--- |
| [`m1_vehicle.yaml`](m1_vehicle.yaml) | M1 (`YOLO11n`, 6 lớp xe) | Khởi tạo `yolo11n.pt`, `imgsz=640` (suy luận kiểm định trên letterbox `640×384`), `epochs=150`, `cls=1.0`, `AdamW` |
| [`m2_plate.yaml`](m2_plate.yaml) | M2 (`YOLO11n`, 2 lớp layout) | Khởi tạo `yolo11n.pt`, `imgsz=320`, `fliplr=0.0` (giữ hình dạng ký tự), `epochs=120`, dùng ROI đã sinh bởi `make_m2_dataset.py` |
| [`m3_rec.yml`](m3_rec.yml) | M3 (`latin_PP-OCRv5_mobile_rec`) | PaddleOCR 3.x, `rec_image_shape=[3, 48, 224]`, `max_text_length=10`, nhánh phụ GTC-NRTR khi train, **suy luận chỉ dùng nhánh CTC** |
| [`plate_dict.txt`](plate_dict.txt) | Từ điển M3 (31 ký tự) | `"0123456789ABCDEFGHKLMNPRSTUVXYZ"` (loại `I, J, O, Q, W`; blank = chỉ số `0` → tổng 32 lớp) |

## 2. Quy tắc Bắt buộc
1. **Không** đưa tham số suy luận vào thư mục này (§2.1).
2. M2 và M3 PHẢI dùng dữ liệu đã tiền xử lý đồng nhất train–serve (`scripts/make_m2_dataset.py`, `scripts/make_m3_dataset.py`, §6.3).
3. Chốt phiên bản `ultralytics`, `paddlepaddle`, `paddleocr`, `paddle2onnx` trong [`requirements-train.txt`](../../requirements-train.txt).
