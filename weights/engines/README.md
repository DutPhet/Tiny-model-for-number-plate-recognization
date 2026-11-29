# Thư mục `weights/engines/` — Engine Theo Thiết bị (Không đưa vào Git)

Tuân thủ **§2.2**, **§8.2** và **§9.2** của đặc tả kỹ thuật v3.0.

## Cấu trúc
`weights/engines/<device_id>/<module>.<precision>.engine` kèm tệp siêu dữ liệu `<module>.<precision>.engine.json`:
- `onnx_sha256`
- phiên bản TensorRT / RKNN
- compute capability (Jetson/GPU)
- thời gian build

## Quy tắc
1. Engine TensorRT/RKNN **không di động**, PHẢI dựng trước bằng [`scripts/build_engine.py`](../../scripts/build_engine.py), không dựng khi chạy (§1.5, §8.2).
2. Bộ nạp tự phát hiện khi `onnx_sha256` hoặc phiên bản runtime thay đổi để yêu cầu dựng lại (§2.2).
3. Không nạp engine không rõ nguồn gốc không gắn với ONNX đã qua kiểm tra `MANIFEST.sha256` (§9.2).
