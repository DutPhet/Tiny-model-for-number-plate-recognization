# Thư mục `weights/` — Mô hình Triển khai & Chuỗi Cung ứng

Tuân thủ **§2.2**, **§8.1–8.2**, **§9.2** và **§10** của đặc tả kỹ thuật v3.0.

## 1. Cấu trúc Dự kiến

| Tệp / Thư mục | Mô tả |
| :--- | :--- |
| `vehicle_yolo11n.onnx` + `vehicle_yolo11n.meta.json` | Mô hình M1 (YOLO11n, 6 lớp xe, đầu vào `(1, 3, 384, 640)`, đầu ra `(1, 10, 5040)`) |
| `plate_yolo11n.onnx` + `plate_yolo11n.meta.json` | Mô hình M2 (YOLO11n, 2 lớp layout, đầu vào `(B, 3, 320, 320)`, đầu ra `(B, 6, 2100)`) |
| `plate_rec_ppocrv5.onnx` + `plate_rec_ppocrv5.meta.json` | Mô hình M3 (`latin_PP-OCRv5_mobile_rec`, 32 lớp CTC, đầu vào `(B, 3, 48, 224)`, `ctc_probs_NTC`) |
| [`MANIFEST.sha256`](MANIFEST.sha256) | Bảng checksum SHA-256 cho toàn bộ tệp mô hình triển khai |
| [`engines/`](engines/README.md) | Engine TensorRT / RKNN biên dịch theo `<device_id>` (không đưa vào Git) |

## 2. Quy tắc Bắt buộc
1. Tổng dung lượng 3 mô hình ONNX PHẢI $\le 40\text{ MB}$ (§1.4).
2. Mọi tệp ONNX khi nạp PHẢI khớp [`MANIFEST.sha256`](MANIFEST.sha256); sai khác thoát mã `3` (§4.2, §9.2).
3. Sidecar `.meta.json` phải hợp lệ theo [`configs/schemas/model_meta.schema.json`](../configs/schemas/model_meta.schema.json) và khớp [`configs/model_contracts.json`](../configs/model_contracts.json).
4. **Tuyệt đối không** triển khai hoặc nạp `.pt`, `.pdparams` trong môi trường chạy (§9.2).
5. Tệp nhị phân `.onnx` nên lưu qua Git LFS hoặc Release Artifact (không commit thẳng vào Git thường).
