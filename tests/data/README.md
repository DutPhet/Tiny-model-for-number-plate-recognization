# Thư mục `tests/data/` — Bảng Dữ liệu Kiểm thử Luật Biển số

Tuân thủ **§7.2** của đặc tả kỹ thuật v3.0.

- [`plates_positive.csv`](plates_positive.csv): Các chuỗi biển hợp chuẩn gồm ô tô (`T1`), xe máy cũ (`T2`), xe máy cấp mới 2 chữ cái (`T1`), xe máy điện `MD` (`T2`), rơ-moóc `R` (`T1`), cùng nhãn xe và chuỗi hiển thị kỳ vọng.
- [`plates_negative.csv`](plates_negative.csv): Các chuỗi bị từ chối gồm nhiễu không có mã tỉnh (`LM310P8`), toàn số (`0110410`), chứa `I/O/Q/W`, quá số (`29AB123456`), mã tỉnh không tồn tại ở chế độ `strict`, và biển ngoại giao/nước ngoài ở cả 2 thứ tự đọc (`80441NG02`, `80NG44102`, ...) kèm `expected_reason`.
