# Edge ALPR Realtime v5.0

Edge ALPR chạy trên camera giao thông góc nhìn trên cao và cung cấp hai chế độ độc lập:

- `traffic`: M1 theo dõi, phân loại xe, M2 tìm biển, M3 đọc biển và M5 phân loại màu. Xe `bicycle` luôn bỏ qua tác vụ biển số.
- `security`: M4 phát hiện khuôn mặt trên toàn khung hình để làm mờ ẩn danh; không gắn mặt với track xe và không nhận dạng danh tính.

Runtime trong `src/edge_alpr/` chỉ dùng NumPy, OpenCV, ONNX Runtime và PyYAML. Các thư viện huấn luyện/xuất mô hình chỉ được dùng bởi script.

## Cài đặt

Runtime:

```bash
python -m pip install -e .
```

Kiểm thử và tạo ONNX:

```bash
python -m pip install -e ".[dev]"
python -m pip install -e ".[train]"
```

## Hợp đồng 5 mô hình ONNX

| Mô hình | Input | Batch | Output | Lớp / chế độ |
| --- | --- | --- | --- | --- |
| M1 Vehicle | `(1, 3, 384, 640)` | Tĩnh, `1` | `(1, 10, 5040)` | `bicycle`, `motorcycle`, `car`, `van_pickup`, `truck`, `bus`; traffic |
| M2 Plate | `(B, 3, 384, 384)` | Động | `(B, 6, 3024)` | `plate_1line`, `plate_2line`; traffic |
| M3 OCR | `(B, 3, 48, 224)` | Động | `(B, T>=21, 32)` | 31 ký tự + blank CTC; traffic |
| M4 Face | `(1, 3, 384, 640)` | Tĩnh, `1` | `(1, 5, 5040)` | `face`; security, toàn khung |
| M5 Color | `(B, 3, 128, 128)` | Động | `(B, 10)` | 10 lớp màu; traffic |

Các phép biến đổi đầu vào tuân theo metadata ONNX và sidecar `.meta.json`. M1 và M4 dùng letterbox khung hình; M2 dùng ROI xe; M3 dùng crop biển đã unwrap; M5 dùng crop thân xe. M4 luôn chạy batch tĩnh bằng 1. M1 có sáu lớp, bao gồm `bicycle` thay cho `three_wheeler`; xe đạp không được gửi sang M2/M3.

## Chuẩn bị vùng

Vẽ tương tác trên ảnh/video: click trái thêm đỉnh, click phải kết thúc đa giác, `z` hoàn tác, `r` vẽ lại, `s` lưu và `q`/`ESC` thoát.

```bash
python scripts/draw_zone.py --source samples/traffic.mp4 --config configs/config.yaml --mode capture
python scripts/draw_zone.py --source samples/traffic.mp4 --config configs/config.yaml --mode ignore
python scripts/draw_zone.py --source samples/gate.mp4 --config configs/config.yaml --mode monitor
```

Chế độ không GUI nhận tọa độ chuẩn hóa `[0, 1]`; `capture` ghi `camera.capture_polygon`, `ignore` nối thêm `camera.ignore_polygons`, `monitor` ghi `security.monitor_polygon`:

```bash
python scripts/draw_zone.py --config configs/config.yaml --mode monitor \
  --points "0.15,0.20 0.85,0.20 0.90,0.90 0.10,0.90" --no-gui
```

## Chuẩn bị dữ liệu và huấn luyện

Giữ các frame từ cùng video trong cùng một split để tránh rò rỉ dữ liệu. `check-yolo` xác thực class ID theo đúng contract: M1 có sáu lớp xe, M2 hai lớp biển, M4 một lớp `face` trên ảnh toàn khung.

```bash
python scripts/prepare_datasets.py check-yolo --root data/m1 --task m1
python scripts/prepare_datasets.py check-yolo --root data/m2 --task m2
python scripts/prepare_datasets.py check-yolo --root data/m4 --task m4
python scripts/prepare_datasets.py prep-ocr --labels data/m3/labels.tsv --images-dir data/m3/images --output-dir data/m3/prepared
python scripts/prepare_datasets.py prep-color --root data/m5
```

`train_yolo.py --dry-run` in cấu hình mà không nạp framework huấn luyện. M1 dùng `(384, 640)` với `rect=True`; M2 dùng `384`; M4 dùng `(384, 640)` với `rect=True`; M5 dùng `128`, `task=classify`, `hsv_h=0`, `hsv_s=0`, `auto_augment=None`.

```bash
python scripts/train_yolo.py --task m1 --data data/m1/data.yaml --dry-run
python scripts/train_yolo.py --task m1 --data data/m1/data.yaml --epochs 150 --batch 16 --device 0
python scripts/train_yolo.py --task m2 --data data/m2/data.yaml --epochs 100
python scripts/train_yolo.py --task m4 --data data/m4/data.yaml --epochs 100
python scripts/train_yolo.py --task m5 --data data/m5 --epochs 100
```

M3 dùng pipeline PaddleOCR hiện có, ví dụ `scripts/train_m3.sh` hoặc `scripts/train_m3.ps1`.

## Xuất và kiểm tra ONNX

`--dynamic` bật batch động cho M2, M3 và M5. M1 và M4 luôn batch tĩnh bằng 1.

```bash
python scripts/export_onnx.py --task m1 --checkpoint runs/train/m1_vehicle/weights/best.pt --output weights/vehicle_yolo11n.onnx
python scripts/export_onnx.py --task m2 --checkpoint runs/train/m2_plate/weights/best.pt --output weights/plate_yolo11n.onnx --dynamic
python scripts/export_onnx.py --task m3 --checkpoint runs/train/m3_rec/best_accuracy.pdparams --output weights/plate_rec_ppocrv5.onnx --dynamic
python scripts/export_onnx.py --task m4 --checkpoint runs/train/m4_face/weights/best.pt --output weights/face_yolo11n.onnx
python scripts/export_onnx.py --task m5 --checkpoint runs/train/m5_color/weights/best.pt --output weights/vehicle_color_yolo11n_cls.onnx --dynamic
python scripts/verify_onnx_contracts.py --weights-dir weights --mode all
```

Verifier modes: `--mode traffic` kiểm tra M1/M2/M3/M5, `--mode security` chỉ M4, `--mode all` (mặc định) kiểm tra cả năm mô hình. Exporter kiểm tra shape đồ thị, chạy thử một batch giả qua ONNX Runtime và ghi metadata `version: "5.0"` vào ONNX cùng sidecar.

## Chạy demo

Traffic:

```bash
edge-alpr --mode traffic --source samples/traffic.mp4 --view-mode rear \
  --max-plate-batch 8 --output reports/traffic.mp4 --json-out reports/traffic.jsonl --show
```

Security:

```bash
edge-alpr --mode security --source samples/gate.mp4 --blur-faces \
  --output reports/gate_anon.mp4 --json-out reports/gate.jsonl --show
```

Khi cửa sổ demo đang mở, nhấn `p` để bật/tắt làm mờ biển trong traffic; `b` hoặc `f` để bật/tắt làm mờ mặt trong security; `q` hoặc `ESC` để thoát. Bỏ `--show` nếu chạy headless.

## Kiểm thử

```bash
python -m pytest
```
