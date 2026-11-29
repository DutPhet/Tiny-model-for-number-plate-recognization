# Thư mục `scripts/` — Dữ liệu, Huấn luyện, Hiệu chuẩn, Xuất Mô hình & Đánh giá

Tuân thủ **§6**, **§7**, **§8** và **§10** của đặc tả kỹ thuật v3.0.

## Danh sách Kịch bản (16 tệp theo §10)

### 1. Chia tập & Chống rò rỉ dữ liệu (§6.5)
- [`make_splits.py`](make_splits.py): Chia `train/val/test = 70/15/15` theo `group_id` có phân tầng (ngày/đêm, mưa/khô, ngược sáng, thiết bị), đóng băng thành `data/splits/split_vN.json` kèm SHA-256.
- [`check_leakage.py`](check_leakage.py): Kiểm tra trùng lặp giữa các tập bằng SHA-256 + pHash/dHash (Hamming $\le 6$) và nhóm chuỗi biển số chuẩn hóa (chạy trong CI).

### 2. Sinh dữ liệu đồng nhất Train–Serve (§6.3)
- [`make_m2_dataset.py`](make_m2_dataset.py): Sinh sẵn ảnh ROI `320×320` cho M2 bằng chính `extract_plate_search_roi` + `roi.per_class` từ `configs/inference.json` (và profile).
- [`make_m3_dataset.py`](make_m3_dataset.py): Sinh ảnh `48×224` cho M3 bằng chính `ocr_preprocess` (unwrap biển 2 dòng, đệm phải biển 1 dòng) kèm tăng cường ngoại tuyến (motion blur, JPEG, nhiễu Gauss, gamma, phối cảnh nhẹ) trước unwrap.

### 3. Huấn luyện Mô hình (§6.4)
- [`train_m1.py`](train_m1.py): Fine-tune YOLO11n M1 (6 lớp xe) theo `configs/training/m1_vehicle.yaml` (hỗ trợ repeat-factor $r_c = \max(1, \sqrt{0.1 / f_c})$).
- [`train_m2.py`](train_m2.py): Fine-tune YOLO11n M2 (2 lớp layout) theo `configs/training/m2_plate.yaml`.
- [`train_m3.sh`](train_m3.sh): Fine-tune PaddleOCR `latin_PP-OCRv5_mobile_rec` theo `configs/training/m3_rec.yml` và `configs/training/plate_dict.txt`.

### 4. Hiệu chuẩn Tham số & Luật (§3.1C, §3.2D, §3.4D–E)
- [`calibrate_hood.py`](calibrate_hood.py): Ước lượng `m1.hood_cutoff_ratio` trên $\ge 300$ khung bằng độ lệch chuẩn theo thời gian từng hàng ảnh xám, ghi vào `configs/profiles/<device_id>.json`.
- [`calibrate_roi.py`](calibrate_roi.py): Tính `roi.per_class` (`top_trim_ratio`, `pad_ratio`) trên cặp `(xe, biển)` GT tập `train` (§3.2D).
- [`calibrate_sharpness.py`](calibrate_sharpness.py): Tính `ocr_voting.min_sharpness = P_20` trên các crop đọc đúng ở `val`, tách thiết bị và ngày/đêm, ghi vào `configs/profiles/<device_id>.json`.
- [`build_province_codes.py`](build_province_codes.py): Dựng `province_codes` theo Thông tư 51/2025/TT-BCA hợp các mã đã từng cấp vào `configs/plate_rules.json`.

### 5. Xuất Mô hình, Dựng Engine & Lượng tử hóa (§8.1–8.3)
- [`export_yolo.py`](export_yolo.py): Xuất M1 (`640×384`, batch=1) và M2 (`320×320`, batch động `1..K`) sang ONNX FP32 + sinh `.meta.json` + kiểm tra tương đương ($\text{IoU} \ge 0.98$, lệch điểm $\le 0.01$ trên $\ge 200$ ảnh `val`).
- [`export_ppocr.py`](export_ppocr.py): Xuất M3 sang ONNX bằng Paddle2ONNX (nhánh CTC, `ctc_probs_NTC`, $T \ge 21$, kiểm tra tổng xác suất $= 1 \pm 10^{-3}$) + sinh `.meta.json` + kiểm tra trùng khớp $\ge 99.5\%$ trên $\ge 2,000$ crop `val`.
- [`build_engine.py`](build_engine.py): Biên dịch engine TensorRT (Tier A) / RKNN (Tier B) từ ONNX đã kiểm tra checksum, lưu tại `weights/engines/<device_id>/` kèm `.engine.json`.
- [`calibrate_int8.py`](calibrate_int8.py): Hiệu chuẩn & kiểm tra cổng chấp nhận INT8 trên tập `train` hiệu chuẩn ($\ge 500$ khung M1, $\ge 300$ ROI M2, $\ge 1,000$ crop M3) và cổng đối chiếu `val` (§8.3).

### 6. Đánh giá & Ablation (§7.1, §7.3)
- [`evaluate.py`](evaluate.py): Tính đầy đủ bộ chỉ số M1, M1 phân loại cấp track, Tracking (`IDF1`, ID switches/phút), M2, M3 (`Exact Plate Accuracy`, `CER`, `ECE`, đường cong CER theo px), và E2E (`Lock Rate`, `Locked Plate Accuracy`, `Time-to-Lock`, `FPR` nền tĩnh, `dup_locked_text`).
