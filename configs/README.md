# Thư mục `configs/` — Kiến trúc Cấu hình & Hợp đồng

Tuân thủ **§2.1** và **Phụ lục A** của đặc tả kỹ thuật v3.0.

## 1. Danh sách Tệp Cấu hình

| Tệp / Thư mục | Phạm vi | Ghi chú |
| :--- | :--- | :--- |
| [`model_contracts.json`](model_contracts.json) | Hợp đồng mô hình triển khai (M1, M2, M3) | Khai báo `onnx`, `num_classes`/`charset`, `input_hw` `(H, W)`, `class_names`, `output_layout`, `score_activation` |
| [`inference.json`](inference.json) | Siêu tham số vận hành mặc định (Phụ lục A) | Bao gồm đầy đủ 13 nhóm khóa: `runtime`, `m1`, `guard`, `class_stabilizer`, `roi`, `priority`, `tracker`, `cmc`, `m2`, `m3`, `ocr_voting`, `display`, `eval` |
| [`plate_rules.json`](plate_rules.json) | Luật biển số Việt Nam (§3.4D) | `enabled_templates`, `province_check`, `province_codes`, `class_template_prior`, `unsupported_series`, `moto_old_display_classes` |
| [`tiers/A.json`](tiers/A.json), [`tiers/B.json`](tiers/B.json), [`tiers/C.json`](tiers/C.json) | Ghi đè theo hạng thiết bị (§1.4, §2.1) | Ghi đè `priority.k`, `runtime.plate_queue_depth`, `m1.m1_stride`, `runtime.precision`, `cmc.mode`, `runtime.backend` |
| [`profiles/`](profiles/README.md) | Ghi đè theo thiết bị / vị trí gắn camera | Chứa `<device_id>.json` (`m1.hood_cutoff_ratio`, `ocr_voting.min_sharpness`, `roi.per_class`) |
| [`schemas/`](schemas/README.md) | JSON Schema kiểm tra hợp lệ | Mọi khóa lạ hoặc sai kiểu/khoảng giá trị đều ném `ConfigError` |
| [`training/`](training/README.md) | Cấu hình huấn luyện M1, M2, M3 và từ điển 31 ký tự | Tuyệt đối không chứa tham số suy luận (§2.1) |

## 2. Quy tắc Nạp & Ghi đè (§2.1)

1. **Thứ tự ghi đè (thấp → cao):**
   `inference.json` → `tiers/<tier>.json` → `profiles/<device_id>.json` → cờ CLI.
2. **Kiểm tra lược đồ nghiêm ngặt:** Mọi tệp đều có `schema_version = 3` và được kiểm tra qua `configs/schemas/`.
3. **Nguồn sự thật duy nhất cho ROI:** `roi.per_class` trong `inference.json` / profile. Kịch bản `scripts/make_m2_dataset.py` PHẢI đọc trực tiếp từ đây (§6.3).
4. **Truy vết:** Cấu hình sau khi gộp được băm thành `config_sha256` để ghi vào báo cáo và `train_meta`.
5. **Bảo mật:** Không lưu mật khẩu/URL RTSP có thông tin xác thực trong `configs/` (§9.2).
