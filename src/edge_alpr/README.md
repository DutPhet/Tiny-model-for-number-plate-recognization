# Gói `src/edge_alpr/` — Mã nguồn Môi trường Chạy (Runtime)

Tuân thủ **§2–§5**, **§8.4**, **§9** và **§10** của đặc tả kỹ thuật v3.0.

## Ràng buộc Môi trường Chạy (§8.4)
- **KHÔNG** import `torch`, `paddle`, `ultralytics`. Chỉ dùng `numpy`, `opencv`, `jsonschema` và runtime suy luận (`tensorrt` / `rknn` / `onnxruntime`).
- Kích thước ảnh và `input_hw` luôn theo thứ tự `(H, W)`.
- Tọa độ hộp luôn là `xyxy` kiểu `float` theo pixel ảnh gốc.

## Bản đồ Mô-đun

| Thành phần | Mục đặc tả | Tài liệu |
| :--- | :--- | :--- |
| [`types.py`](types.py) | Hợp đồng dữ liệu trao đổi (`Detection`, `RoiJob`, `PlateObservation`, `TrackedPlateResult`, `FrameAlprResult`) | §3.1C, §5.1 |
| [`config.py`](config.py) | Nạp, gộp theo thứ tự ưu tiên, kiểm tra JSON Schema (`ConfigError`) & `config_sha256` | §2.1 |
| [`contracts.py`](contracts.py) | Kiểm tra sidecar `.meta.json`, `ContractMismatchError`, `MANIFEST.sha256` | §2.2, §9.2 |
| [`roi.py`](roi.py) | Cắt ROI thân dưới từ `frame_full` (`extract_plate_search_roi`) dùng chung cho serve và sinh dữ liệu M2 | §3.2D, §6.3 |
| [`postprocess.py`](postprocess.py) | Giải mã M1/M2, NMS không phân biệt lớp, thứ tự Guardrail bắt buộc | §3.1B–C, §3.3 |
| [`visualize.py`](visualize.py) | Cổng hiển thị, hysteresis, chiếu lại khung biển, chống đè nhãn, HUD, `--blur-plates` | §4.1 |
| [`cli.py`](cli.py) | Entrypoint `edge-alpr`, phân tích đối số, mã thoát `0/2/3/4/5` | §4.2 |
| [`inference/`](inference/README.md) | Giao diện trừu tượng `InferenceBackend`, `Detector` và backend TensorRT / RKNN / ONNX Runtime | §5.2 |
| [`detect/`](detect/README.md) | Bộ phát hiện M1 (6 lớp xe) & M2 (2 lớp layout biển số) | §3.1, §3.3 |
| [`tracking/`](tracking/README.md) | CMC, Kalman 8D theo giây, ByteTrack 2 vòng, Top-$K$, `ClassStabilizer` | §3.1D, §3.2 |
| [`plate/`](plate/README.md) | Luật biển số VN, tiền xử lý unwrap M3, giải mã CTC, `PlateVoteAggregator`, màu biển | §3.3, §3.4 |
| [`runtime/`](runtime/README.md) | Luồng thu khung, `plate_worker` bất đồng bộ, `pipeline` vòng chính & chế độ ảnh đơn | §1.5, §4.3 |
| [`eval/`](eval/README.md) | Các độ đo định lượng M1/M2/M3/Tracking/E2E | §7.1 |
