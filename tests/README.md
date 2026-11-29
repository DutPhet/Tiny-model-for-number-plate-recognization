# Thư mục `tests/` — Bộ Kiểm thử Tự động (`pytest`)

Tuân thủ **§7.2** của đặc tả kỹ thuật v3.0.

## Quy ước & Marker (§7.2)
- Bài kiểm thử đơn vị mặc định chạy bằng dữ liệu tổng hợp, hoàn thành **$< 2\text{ s}$** tổng cộng.
- Các marker trong `pyproject.toml`:
  - `slow`: bài kiểm thử chậm (chạy video tổng hợp/dataset lớn).
  - `gpu`: bài kiểm thử cần GPU/CUDA/TensorRT.
  - `edge`: bài kiểm thử trên thiết bị đích (`--bench`, kiểm tra lệch FP16/INT8 so với ONNX FP32, soak 60 phút).

## Dữ liệu & Phạm vi Kiểm thử
- [`data/`](data/README.md): Bảng kiểm thử chuẩn `plates_positive.csv` và `plates_negative.csv`.
- [`test_config_and_contracts.py`](test_config_and_contracts.py): Kiểm tra nạp/ghi đè cấu hình, JSON Schema (`ConfigError`), sidecar `.meta.json` (`ContractMismatchError`), từ điển 31 ký tự, không import `torch`/`paddle`/`ultralytics`, `extract_plate_search_roi`, và mã thoát CLI.

## Lệnh chạy
```bash
# Chạy unit tests nhanh (< 2s)
pytest -m "not slow and not gpu and not edge"
```
