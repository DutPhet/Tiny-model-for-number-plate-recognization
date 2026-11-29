# Thư mục `reports/` — Đầu ra Suy luận, Đánh giá & Benchmark (Không đưa vào Git)

Tuân thủ **§4.2**, **§5.1**, **§8.5**, **§9.1** và **§10** của đặc tả kỹ thuật v3.0.

## Nội dung Đầu ra
- Video/ảnh trực quan hóa (có thể làm mờ biển khi bật `--blur-plates`).
- Tệp JSON Lines (`--output-json PATH`), mỗi dòng là một `FrameAlprResult` (§5.1). Chuỗi biển bị lược khi bật `--no-plate-log`.
- Báo cáo đánh giá định lượng (`scripts/evaluate.py`, §7.1, §7.3) và báo cáo hiệu năng thiết bị (`--bench`, §8.5) luôn kèm `config_sha256` và checksum mô hình (§2.1).

## Quyền riêng tư (§9.1)
`reports/` tuyệt đối **không** đưa vào hệ quản lý phiên bản Git.
