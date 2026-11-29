# Changelog

Mọi thay đổi đối với các giá trị `[ĐO]` (ngân sách hiệu năng, ngưỡng nghiệm thu) sau khi đo trên thiết bị đích hoặc tập `val`/`test` PHẢI được ghi nhận tại đây kèm lý do (theo Quy ước đọc tài liệu và §7.1 của đặc tả kỹ thuật v3.0).

## [3.0.0] - 2026-11-29

### Khởi tạo cấu trúc dự án theo Đặc tả Kỹ thuật v3.0
- Chuẩn hóa cấu trúc thư mục theo §10 (`src/edge_alpr/`, `configs/`, `scripts/`, `weights/`, `data/`, `samples/`, `reports/`, `tests/`).
- Thiết lập hợp đồng cấu hình (`configs/*.json`, `configs/tiers/{A,B,C}.json`, `configs/schemas/*.schema.json`, `configs/training/`).
- Thiết lập hợp đồng dữ liệu và giao diện (`types.py`, `contracts.py`, `config.py`, `inference/backend.py`, `cli.py`).
- Bổ sung `README.md` chi tiết cho từng phân hệ và thư mục.
