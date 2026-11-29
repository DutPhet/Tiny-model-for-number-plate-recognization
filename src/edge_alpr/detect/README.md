# Phân hệ `src/edge_alpr/detect/` — Phát hiện Phương tiện (M1) & Định vị Biển số (M2)

Tuân thủ **§3.1** và **§3.3** của đặc tả kỹ thuật v3.0.

## Thành phần

| Tệp | Module | Hợp đồng vào/ra |
| :--- | :--- | :--- |
| [`vehicle.py`](vehicle.py) | M1 (`YOLO11n`, 6 lớp xe) | Đầu vào letterbox `(1, 3, 384, 640)`; đầu ra `(1, 10, 5040)` (`yolo_cxcywh_cls`, đã sigmoid); qua `postprocess_m1` trả `list[Detection]` |
| [`plate.py`](plate.py) | M2 (`YOLO11n`, 2 lớp layout) | Đầu vào ROI cắt từ `frame_full` letterbox `(B, 3, 320, 320)`, `1 ≤ B ≤ K`; đầu ra `(B, 6, 2100)`; NMS `0.50`, `score >= 0.40`, `top_k = 1` |

## Ràng buộc Bắt buộc
- Tham số tiền xử lý (`pad_value`, `color_order`, `scale`, `mean`, `std`, `resize`) **lấy từ sidecar `.meta.json`**, không hard-code (§2.2).
- Tiền xử lý và giải mã đầu ra YOLO PHẢI được vector hóa hoặc chạy trên GPU/C++, không dùng vòng lặp Python theo từng neo (§8.4).
- Tâm biển M2 sau chiếu ngược PHẢI nằm trong `vehicle_box_xyxy` của job; nếu không tính là `center_outside_vehicle` (§3.3).
