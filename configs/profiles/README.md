# Thư mục `configs/profiles/` — Hồ sơ Hiệu chuẩn Theo Thiết bị

Mỗi tệp `<device_id>.json` chứa các tham số phụ thuộc phần cứng camera và góc gắn trên kính lái, được sinh/cập nhật tự động bởi các kịch bản hiệu chuẩn trong `scripts/`:

- `m1.hood_cutoff_ratio`: sinh bởi [`scripts/calibrate_hood.py`](../../scripts/calibrate_hood.py) (§3.1C).
- `ocr_voting.min_sharpness`: sinh bởi [`scripts/calibrate_sharpness.py`](../../scripts/calibrate_sharpness.py) ($P_{20}$ trên tập `val`, tách thiết bị/ngày-đêm, §3.4E).
- `roi.per_class`: sinh bởi [`scripts/calibrate_roi.py`](../../scripts/calibrate_roi.py) trên cặp `(xe, biển)` GT tập `train` (§3.2D).

## Sử dụng
Truyền `--profile <device_id>` khi chạy `edge-alpr`. Xem mẫu tại [`example_dashcam.json`](example_dashcam.json).
Mọi tệp profile được kiểm tra bằng [`configs/schemas/profile_override.schema.json`](../schemas/profile_override.schema.json).
