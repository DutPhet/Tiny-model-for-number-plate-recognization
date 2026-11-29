# Thư mục `data/` — Dữ liệu, Manifest & Splits (Không đưa vào Git)

Tuân thủ **§6.1–6.5** và **§10** của đặc tả kỹ thuật v3.0.

## Cấu trúc
- `manifests/`: tệp manifest mô tả nguồn, `group_id`, thiết bị, điều kiện (ngày/đêm/mưa/ngược sáng), độ phân giải/FPS, số khung, phiên bản nhãn, SHA-256 (§6.1).
- `splits/`: tệp `split_vN.json` sinh bởi [`scripts/make_splits.py`](../scripts/make_splits.py) kèm SHA-256, chia theo `group_id` tỉ lệ `70/15/15` phân tầng (§6.5).
- Dữ liệu ROI sinh sẵn cho M2 (`320×320`) và crop đã unwrap cho M3 (`48×224`) theo nguyên tắc đồng nhất train–serve (§6.3).

## Quy tắc Chống rò rỉ Dữ liệu (§6.5)
1. **Cấm** chia ngẫu nhiên theo khung; mọi khung cùng `group_id` nằm ở đúng một tập.
2. Cách ly chéo giữa 3 module: ROI/crop `train` của M2/M3 chỉ sinh từ `train` của M1; `val`/`test` sinh từ `val`/`test` của M1.
3. Kiểm tra trùng lặp bằng SHA-256 + pHash/dHash (Hamming $\le 6$) và nhóm chuỗi biển qua [`scripts/check_leakage.py`](../scripts/check_leakage.py).
4. Dữ liệu tổng hợp chỉ được nằm trong `train` ($\le 30\%$ của M3 `train`; $0\%$ ở `val`/`test`).
