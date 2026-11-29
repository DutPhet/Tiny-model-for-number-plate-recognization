# Phân hệ `src/edge_alpr/tracking/` — Bám vết, Ổn định Lớp & Chọn Top-$K$

Tuân thủ **§3.1D** và **§3.2** của đặc tả kỹ thuật v3.0.

## Thành phần

| Tệp | Mục đặc tả | Vai trò |
| :--- | :--- | :--- |
| [`cmc.py`](cmc.py) | §3.2A | Bù chuyển động camera (Optical Flow LK trên khung thu nhỏ $\le 480\text{ px}$, mặt nạ nắp capo + xe mở rộng $8\%$, chế độ `translation` / `similarity` / `off`, trả ma trận đơn vị khi thất bại và tăng `cmc_fail_count`) |
| [`kalman.py`](kalman.py) | §3.2B | Bộ lọc Kalman 8 chiều $\mathbf{x} = [c_x, c_y, w, h, v_x, v_y, v_w, v_h]^T$ tính bằng **`float64`** (`np.linalg.solve`), đơn vị px và **px/giây**, $\Delta t$ từ dấu thời gian |
| [`tracker.py`](tracker.py) | §3.2C | ByteTrack 2 vòng + $\text{BIoU}(\beta=0.18)$ + OCM + $P_{\text{geom}}$ + phạt lớp $P_{\text{cls}}$, hủy track theo giây (`max_lost_sec`, `max_coast_sec`), phát `on_track_removed(tid)`, hỗ trợ `m1_stride > 1` |
| [`class_stabilizer.py`](class_stabilizer.py) | §3.1D | Ổn định vector điểm lớp $\mathbf{q} \in \mathbb{R}^6$ theo EMA ($\lambda = 0.8$, trọng số $\sqrt{A_{\text{rel}}}$, `switch_ratio = 1.3`) |
| [`priority.py`](priority.py) | §3.2D | Cổng điều kiện vào hàng đợi (chưa khóa, $w/W \ge 0.08$, $h/H \ge 0.08$, fresh detection, không cooldown, không đang chạy trong worker) & tính $S_{\text{prio}}$ dùng `y2_raw` |

## Ràng buộc Bắt buộc
- Phễu kích thước nối tiếp: M1 guard ($w \ge 0.028W, h \ge 0.05H$) → tracker ($\text{diện tích} \ge 0.0025\,WH$) → cổng ưu tiên ($w/W, h/H \ge 0.08$).
- Khi `m1_stride > 1`, khung không chạy M1 vẫn chạy CMC + Kalman nhưng **không** tính là mất khớp và không gửi `RoiJob` (vì không phải *fresh detection*).
- Khi track bị hủy, `on_track_removed(track_id)` PHẢI dọn sạch bộ nhớ ở `PlateVoteAggregator`, `ClassStabilizer` và trạng thái plate worker.
