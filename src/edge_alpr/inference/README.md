# Phân hệ `src/edge_alpr/inference/` — Trừu tượng Backend Suy luận

Tuân thủ **§2.2**, **§5.2**, **§8.2** và **§8.4** của đặc tả kỹ thuật v3.0.

## Thành phần

| Tệp | Vai trò |
| :--- | :--- |
| [`backend.py`](backend.py) | Định nghĩa `Protocol` chuẩn `InferenceBackend` (`load`, `warmup`, `run`, `close`) và `Detector` (`preprocess`, `decode`) |
| [`trt.py`](trt.py) | Backend TensorRT (Tier A, FP16 mặc định / INT8 qua cổng §8.3), quản lý engine theo `<device_id>` và `.engine.json` |
| [`rknn.py`](rknn.py) | Backend RKNN (Tier B, RK3588 NPU, INT8 mặc định) |
| [`onnxrt.py`](onnxrt.py) | Backend ONNX Runtime (Tier C / môi trường phát triển, kiểm tra shape & sidecar `.meta.json`) |

## Quy tắc Bắt buộc
- Khi nạp mô hình, bắt buộc kiểm tra sidecar `.meta.json`, `MANIFEST.sha256` và `output.layout` ↔ `score_activation`; sai lệch ném `ContractMismatchError` (§2.2, §5.2).
- Hai luồng (vòng chính cho M1 và plate worker cho M2/M3) dùng **engine và CUDA stream riêng**, không chia sẻ tensor (§1.5).
- Warm-up `warmup_frames = 10` khung giả trước khi nhận luồng thật (§1.5).
