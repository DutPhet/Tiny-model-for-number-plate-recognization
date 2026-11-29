# Thư mục `samples/` — Clip Kiểm thử & Bộ đo Thiết bị (`--bench`)

Tuân thủ **§8.5** và **§10** của đặc tả kỹ thuật v3.0.

## Nội dung
Đặt các clip kiểm thử và tối thiểu 3 clip chuẩn cố định phục vụ `--bench` (marker `edge`):
- `bench_day_dense.mp4`: ban ngày, mật độ xe đông ($\ge 10$ xe).
- `bench_night.mp4`: ban đêm / thiếu sáng.
- `bench_rain.mp4`: trời mưa / mặt đường ướt.

## Quy trình đo (§8.5)
- Warm-up `50` khung, đo `3,000` khung trên hồ sơ $1280 \times 720$ @ $30$ FPS.
- Ghi lại chế độ công suất, xung nhịp, nhiệt độ, phiên bản runtime vào báo cáo.
- Các tệp video lớn (`.mp4`, `.avi`) không commit trực tiếp vào Git.
