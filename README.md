# ALPR Edge Dashcam: YOLO + LPRNet

Hệ thống nhận diện biển số xe Việt Nam theo thời gian thực (ALPR) tối ưu cho camera hành trình (dashcam) và thiết bị biên, gồm 3 module nối tiếp:

| Module | Nhiệm vụ | Mô hình | Đầu vào |
|---|---|---|---|
| **1** | Phát hiện xe + bám vết đa đối tượng | YOLO (`v8n` / `11n`) + `DashcamHybridTracker` (BoT-SORT / OC-SORT / ByteTrack + CMC) | `640` |
| **2** | Phát hiện biển số trong ROI thân dưới xe | YOLO (`v8n` / `11n`) | `384` |
| **3** | Đọc chuỗi ký tự biển số (không dùng RNN) | LPRNet + CTC (~0.35M tham số, hỗ trợ biển 1 dòng & 2 dòng) | `48×192` |

### Luồng xử lý
```text
Frame -> Module 1 (YOLO xe) -> DashcamHybridTracker (+ CMC bù rung camera)
      -> Chọn tối đa K xe gần nhất chưa khóa biển
      -> Cắt ROI thân dưới xe -> Module 2 (YOLO biển số)
      -> Crop biển (tự tách 2 dòng nếu h/w > 0.65) -> Module 3 (LPRNet + CTC)
      -> PlateVoteAggregator (bỏ phiếu theo độ nét + conf + regex biển VN) -> Khóa sớm
```

---

## Cấu trúc thư mục

```text
Tiny-model-for-number-plate-recognization/
├── configs/
│   ├── charset.txt              # Bảng 31 ký tự biển VN (bỏ I, J, O, Q, W)
│   ├── m1_vehicle.yaml          # Config dataset Module 1 (train/val/test)
│   └── m2_plate.yaml            # Config dataset Module 2 (train/val/test)
├── datasets/processed/          # Dữ liệu đã tiền xử lý cho 3 module (không commit lên Git)
├── demo_vids/                   # Video dashcam để chạy demo & benchmark (.mp4)
├── report/                      # Báo cáo LaTeX (main.tex) & notebook phân tích (metrics_analysis.ipynb)
├── runs/                        # Checkpoint train, export, log CSV, video ghi lại
├── scripts/
│   └── prepare_data.py          # Chuẩn bị dữ liệu & chia train/val chống rò rỉ
├── requirements.txt             # Danh sách thư viện Python cần thiết
└── src/
    ├── models/
    │   ├── yolo_detector.py     # Wrapper Ultralytics (.pt/.onnx/.engine)
    │   ├── tracker.py           # Hybrid Tracker + Sparse Optical Flow CMC
    │   ├── lprnet_ocr.py        # LPRNet + CTC decode + nạp .pth / .onnx
    │   └── plate_voter.py       # Bỏ phiếu theo track_id & khóa sớm
    ├── train/
    │   ├── train_yolo.py        # Train Module 1 & Module 2
    │   ├── train_lprnet.py      # Train Module 3 (EMA, AMP, cosine LR)
    │   └── lpr_dataset.py       # Dataset + augmentation cho dashcam
    ├── app/
    │   ├── config.py            # Tự tìm trọng số mới nhất trong runs/
    │   ├── sensor_stream.py     # Thread đọc camera/video (luôn giữ frame mới nhất)
    │   ├── pipeline.py          # Ghép 3 module thành pipeline hoàn chỉnh
    │   ├── alpr_worker.py       # Thread suy luận tách khỏi UI
    │   ├── osd_renderer.py      # Vẽ khung xe, biển số, bảng thống kê & FPS
    │   ├── run_alpr.py          # Chương trình chạy realtime chính
    │   └── check_test_bbox.py   # Kiểm tra nhãn YOLO & đối chiếu dự đoán
    ├── export/
    │   └── export_edge.py       # Xuất YOLO + LPRNet sang ONNX / TensorRT / NCNN...
    └── benchmark/
        └── edge_profiler.py     # Đo độ trễ từng module & toàn pipeline
```

---

## 1. Cài đặt môi trường

Khuyến nghị tạo môi trường ảo Python `3.10+`:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# Nếu dùng GPU NVIDIA, cài PyTorch CUDA trước theo pytorch.org rồi cài phần còn lại:
pip install -r requirements.txt
```

---

## 2. Chuẩn bị & kiểm tra dữ liệu

> **Nguyên tắc quan trọng:** Chia `train/val` **theo clip** (Module 1, 2) hoặc **theo chuỗi biển số** (Module 3), không chia ngẫu nhiên theo frame để tránh rò rỉ dữ liệu làm thổi phồng `mAP` / `Plate Acc`.

```bash
# Module 1: gộp các lớp xe thành 1 lớp `vehicle` (id=0)
python scripts/prepare_data.py detect --src data_source/frames --keep-classes 0,1,2,3

# Module 2: cắt ROI thân dưới xe đúng kiểu lúc inference (--plate-id = id lớp biển số gốc)
python scripts/prepare_data.py plate-roi --src data_source/frames --vehicle-ids 0,1,2,3 --plate-id 4 --copies 2

# Module 3: ảnh crop biển + nhãn (labels.txt hoặc *_ctc.txt; tự đọc configs/charset.txt)
python scripts/prepare_data.py ocr --src data_source/plates --labels-file data_source/plates/labels.txt --charset configs/charset.txt
```

Kiểm tra lại nhãn trước khi train:
```bash
python src/app/check_test_bbox.py --test-dir datasets/processed/module1_vehicle_det/val --show
python src/app/check_test_bbox.py --test-dir datasets/processed/module2_plate_roi_det/val --module 2 --show
```

---

## 3. Huấn luyện 3 module

```bash
# Huấn luyện Module 1 (xe) và Module 2 (biển số)
python src/train/train_yolo.py --module both --epochs 100 --model yolo11n.pt

# Hoặc train riêng từng module:
python src/train/train_yolo.py --module 1 --epochs 100
python src/train/train_yolo.py --module 2 --epochs 100

# Huấn luyện Module 3 (LPRNet + CTC)
python src/train/train_lprnet.py --epochs 80
# Tiếp tục từ last.pth nếu bị ngắt:
python src/train/train_lprnet.py --epochs 80 --resume
```

Trọng số đầu ra mặc định:
* Module 1: `runs/yolo/module1_vehicle/weights/best.pt`
* Module 2: `runs/yolo/module2_plate/weights/best.pt`
* Module 3: `runs/lprnet/module3_ocr/best.pth`

**Kết quả huấn luyện thực tế (Kaggle GPU T4, `yolo11n`):**

| Module | Epochs | Kết quả chính |
|---|---|---|
| **1 — Phát hiện xe** | 78 (early stop) | Precision `77.8%` · Recall `73.9%` · mAP@50 **`79.8%`** · mAP@50-95 `52.9%` |
| **2 — Biển số ROI** | 100 | Precision `83.1%` · Recall `85.4%` · mAP@50 **`87.5%`** · mAP@50-95 `55.3%` |
| **3 — LPRNet + CTC** | 100 | Plate Acc **`89.63%`** · Char Acc **`97.08%`** · Train CTC Loss `0.146` |

---

## 4. Chạy realtime

Đặt video test vào thư mục `demo_vids/` (ví dụ `demo_vids/clip_01_02m25s.mp4`), sau đó chạy:

```bash
# Chạy video trong demo_vids/ (lặp lại khi hết clip)
python src/app/run_alpr.py --source demo_vids/clip_01_02m25s.mp4 --loop

# Chạy webcam (0) hoặc RTSP, không hiện cửa sổ (--no-show), ghi video kết quả (--record)
python src/app/run_alpr.py --source 0 --fp32 --record
python src/app/run_alpr.py --source rtsp://user:pass@ip:554/stream --no-show --max-k 2
```

**Một số tham số thường dùng:**
* `--m1`, `--m2`, `--m3`: đường dẫn trọng số tùy chọn (`.pt`/`.onnx`/`.engine` cho M1/M2; `.pth`/`.onnx` cho M3). Bỏ trống để tự tìm trong `runs/`.
* `--max-k 2`: số xe gần nhất tối đa được đọc biển mỗi frame.
* `--lock-votes 4`: số phiếu tối thiểu để khóa biển số cho một `track_id`.
* `--no-cmc`: tắt bù chuyển động camera (CMC).

**Phím tắt trên cửa sổ hiển thị:** `Q` thoát | `T` chuyển Raw / Tracker | `C` bật/tắt CMC | `S` chụp ảnh | `R` reset tracker & bộ phiếu | `P` tạm dừng.  
Log các xe theo dõi được xuất ra `runs/alpr_realtime/alpr_tracks.csv`.

---

## 5. Đo hiệu năng & Xuất cho thiết bị biên

```bash
# Đo microbenchmark từng module + toàn pipeline trên video thật -> runs/benchmark.csv
python src/benchmark/edge_profiler.py --source demo_vids/clip_01_02m25s.mp4 --frames 200 --warmup 20

# Xuất cả 3 module sang runs/export/ (m1_vehicle.*, m2_plate.*, lprnet.onnx + lprnet.onnx.json)
python src/export/export_edge.py --format onnx
# Hoặc TensorRT / NCNN / OpenVINO:
python src/export/export_edge.py --format engine --half
python src/export/export_edge.py --format ncnn
```

Chạy lại bằng mô hình đã xuất (khuyến nghị dùng ONNX nếu máy chạy bằng CPU để tăng tốc suy luận):
```bash
python src/app/run_alpr.py --source demo_vids/clip_01_02m25s.mp4 --m1 runs/export/m1_vehicle.onnx --m2 runs/export/m2_plate.onnx --m3 runs/export/lprnet.onnx --loop
```

---

## Lưu ý kỹ thuật

* Module 1 cố tình đặt `conf` thấp (`0.15`) để tracker tự tách ngưỡng cao (`0.40`) / thấp (`0.15`) theo cơ chế ByteTrack.
* Không lật ngang ảnh OCR (`fliplr`) vì sẽ đảo ngược thứ tự ký tự. YOLO giữ `degrees=0.0` do camera gắn cố định trên xe.
* Nếu thay đổi `--img-w` của LPRNet, cần đảm bảo số bước thời gian $T = W / 4 \ge 2 \times \text{độ dài biển} + 1$.
* Ultralytics YOLO sử dụng giấy phép **AGPL-3.0**; cần cân nhắc nếu triển khai thương mại đóng mã nguồn.
* Nên đánh giá độ chính xác **end-to-end** (tỉ lệ xe đọc đúng biển cuối cùng sau khi khóa) bên cạnh metric từng module.
