# Edge Dashcam ALPR (`edge-alpr`) — YOLO11n + PP-OCRv5

Hệ thống **Nhận diện & Phân loại Phương tiện (6 lớp), Đọc Biển số Việt Nam Thời gian thực ở Biên** thiết kế theo kiến trúc **"Mỏ neo Không gian Chạy ngầm" hai tầng**, tuân thủ tuyệt đối [technical_specification_edge_alpr_v2.md](technical_specification_edge_alpr_v2.md) (phiên bản **3.0**).

## 1. Tổng quan Kiến trúc (2 tầng bất đồng bộ)

```text
[Luồng thu khung] ──frame_full + ts──▶ [Vòng chính] tiền xử lý → M1 → NMS/guard → tracker/CMC → hiển thị
                                           │  ▲
                              RoiJob (≤K, latest-wins)  │ PlateObservation (kèm ts khung)
                                           ▼  │
                                    [Plate worker] M2 → unwrap → M3 → luật VN → phiếu
```

- **Tầng 1 (Vòng chính — chi phí cố định):** M1 (`YOLO11n`, 6 lớp phương tiện: `motorcycle`, `car`, `van_pickup`, `truck`, `bus`, `three_wheeler`) trên ảnh letterbox `640×384` (H=384, W=640) → Guardrail → `ClassStabilizer` → Tracker (ByteTrack 2 vòng + Kalman 8D theo giây + BIoU + OCM + phạt lớp + CMC).
- **Tầng 2 (Plate worker bất đồng bộ — chi phí biến thiên trên ≤ K ROI):** Cắt ROI thân dưới từ khung nguồn gốc (`frame_full`) → M2 (`YOLO11n`, 2 lớp layout: `plate_1line`, `plate_2line`) trên `320×320` → Unwrap biển 2 dòng (Sobel-X) / đệm biển 1 dòng → M3 (`latin_PP-OCRv5_mobile_rec` CTC, từ điển 31 ký tự + blank=0) → Luật biển số VN (`T1`, `T2`, chặn `FOREIGN`, kiểm tra mã tỉnh, tiên nghiệm loại xe) → `PlateVoteAggregator` (khóa sớm + duy nhất chuỗi khóa).
- **Hiển thị sạch (Silent Anchor):** Chỉ vẽ xe qua cổng hiển thị (hoặc toàn bộ track khi bật `--debug-draw-all`).

## 2. Hạng thiết bị (Tier) & Chỉ tiêu SLA `[ĐO]`

| Tier | Thiết bị tham chiếu | Runtime | Độ chính xác | FPS duy trì | `m1_stride` | `K` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **A** | Jetson Orin Nano 8GB | TensorRT | FP16 (INT8 có cổng) | ≥ 30 | 1 | 2 |
| **B** | Rockchip RK3588 | RKNN | INT8 | ≥ 20 | 2 | 2 |
| **C** | CPU ARM (Raspberry Pi 5) | ONNX Runtime / NCNN | INT8 / FP32 | ≥ 10 (best-effort) | 3 | 1 |

## 3. Cấu trúc Thư mục Dự án

| Thư mục / Tệp | Vai trò | Tài liệu chi tiết |
| :--- | :--- | :--- |
| [`technical_specification_edge_alpr_v2.md`](technical_specification_edge_alpr_v2.md) | **Đặc tả kỹ thuật gốc (Ground Truth, v3.0)** | — |
| [`pyproject.toml`](pyproject.toml) | Đóng gói `edge_alpr`, entrypoint `edge-alpr` (không `torch`/`paddle`/`ultralytics`) | — |
| [`requirements-train.txt`](requirements-train.txt) | Phụ thuộc huấn luyện & xuất mô hình (`ultralytics`, `paddleocr`, `paddle2onnx`) | — |
| [`CHANGELOG.md`](CHANGELOG.md) | Nhật ký thay đổi các ngưỡng/ngân sách `[ĐO]` | — |
| [`configs/`](configs/README.md) | Hợp đồng mô hình, siêu tham số suy luận, luật biển VN, Tier, Profile, Schema & Huấn luyện | [configs/README.md](configs/README.md) |
| [`weights/`](weights/README.md) | Mô hình ONNX + sidecar `.meta.json`, `MANIFEST.sha256`, `engines/<device_id>/` | [weights/README.md](weights/README.md) |
| [`data/`](data/README.md) | Manifest & splits (không đưa vào Git) | [data/README.md](data/README.md) |
| [`samples/`](samples/README.md) | Clip kiểm thử và bộ đo benchmark `bench_*.mp4` | [samples/README.md](samples/README.md) |
| [`reports/`](reports/README.md) | Kết quả đầu ra ảnh/video/JSONL (không đưa vào Git) | [reports/README.md](reports/README.md) |
| [`scripts/`](scripts/README.md) | Kịch bản chia tập, chống rò rỉ, sinh dữ liệu, huấn luyện, hiệu chuẩn, xuất/dựng engine, đánh giá | [scripts/README.md](scripts/README.md) |
| [`src/edge_alpr/`](src/edge_alpr/README.md) | Mã nguồn runtime sạch (chỉ phụ thuộc `numpy`, `opencv`, `jsonschema` + backend) | [src/edge_alpr/README.md](src/edge_alpr/README.md) |
| [`tests/`](tests/README.md) | Bộ kiểm thử tự động `pytest` và dữ liệu mẫu kiểm thử | [tests/README.md](tests/README.md) |

## 4. Cài đặt & Sử dụng nhanh

```bash
# Cài đặt môi trường chạy (không kéo theo torch/paddle/ultralytics)
pip install -e ".[onnx,dev]"

# Kiểm tra CLI
edge-alpr --help

# Chạy bộ kiểm thử đơn vị (< 2s)
pytest -m "not slow and not gpu and not edge"
```

## 5. Ràng buộc Tuyệt đối từ Đặc tả
1. **Không** import `torch`, `paddle`, `ultralytics` trong `src/edge_alpr/`.
2. **Không** triển khai trực tiếp `.pt` hoặc `.pdparams`; chỉ nạp ONNX/engine khớp `weights/MANIFEST.sha256` và sidecar `.meta.json`.
3. Thứ tự kích thước ảnh và `input_hw` luôn là **`(H, W)`**; hệ tọa độ box là `xyxy` float theo pixel ảnh gốc.
4. Thứ tự ghi đè cấu hình: `inference.json` → `tiers/<tier>.json` → `profiles/<device_id>.json` → cờ CLI.
5. `reports/`, `data/`, `weights/engines/` không đưa vào Git; hỗ trợ `--blur-plates` và `--no-plate-log` cho quyền riêng tư.
