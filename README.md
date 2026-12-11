# Edge ALPR v5.2

Edge ALPR phát hiện phương tiện, định vị biển số và nhận dạng ký tự trên video giao thông. Hai chế độ đang hỗ trợ là `traffic` (M1 → Tracker → M2 → M3) và `traffic_fullframe` (M2 quét toàn khung → M3). Chi tiết hợp đồng và cấu hình nằm trong [đặc tả v5.2](tech_spec_edge_alpr_v5_2.md).

## Trọng số chuẩn

| Module | Mô hình mặc định | Mô hình đối chiếu |
| --- | --- | --- |
| M1 | `weights/vehicle_yolo11n.onnx` | `weights/vehicle_dfine_n.onnx` |
| M2 | `weights/plate_yolo11n.onnx` | — |
| M3 | `weights/plate_rec_ppocrv5.onnx` | `weights/plate_rec_lprnet.onnx` |

Mỗi ONNX đi kèm sidecar `.meta.json`. Các run train nằm trong `runs/train/<run_name>/`: checkpoint trong `weights/`, còn `args.yaml`/`config.yml`, `results.csv`/`train_metrics.json` và `train.log` ở gốc run. Export dùng để đối chiếu nằm trong `runs/export/`; ONNX triển khai và sidecar chuẩn nằm trong `weights/`.

## Cài đặt và chạy

```powershell
$env:PYTHONUTF8 = "1"  # Hiển thị help/log tiếng Việt đúng trong Windows PowerShell
python -m pip install -e ".[dev,demo,report]"
python -m pip install -e ".[train]"  # chỉ cần khi huấn luyện
```

Chạy Web Demo bằng PowerShell tại thư mục repo:

```powershell
.\start_demo.ps1
```

Chạy CLI trên video:

```powershell
edge-alpr --mode traffic --source "samples/demo_crowded.mp4" --output "report/pipeline/traffic.mp4" --json-out "report/pipeline/traffic.jsonl"
edge-alpr --mode traffic_fullframe --source "samples/demo_crowded.mp4" --output "report/pipeline/fullframe.mp4" --json-out "report/pipeline/fullframe.jsonl"
```

## Công cụ

- `scripts/data/`: `extract_frames.py`, `prepare_m1_data.py`, `prepare_m2_data.py`, `prepare_m3_data.py`.
- `scripts/train/`: huấn luyện YOLO11n, D-FINE-N, PP-OCRv5 và LPRNet.
- `scripts/export/`: xuất ONNX và sidecar hợp đồng.
- `scripts/eval/`: đánh giá mô hình/pipeline, benchmark và kiểm tra hợp đồng ONNX.
- `scripts/report/`: tạo biểu đồ từ số liệu đã lưu trong `report/`.

```powershell
python -m scripts.data.prepare_m1_data --help
python -m scripts.data.prepare_m2_data --help
python -m scripts.data.prepare_m3_data --help
python -m scripts.train.train_yolo --task m1 --data data/m1_dataset_gemini/data.yaml --epochs 100 --batch-size 16 --workers 4 --name m1_vehicle_yolo11n
python -m scripts.train.train_dfine --data data/m1_dataset_gemini/data.yaml --epochs 100
python -m scripts.export.export_onnx --task m1 --checkpoint runs/train/m1_vehicle_yolo11n/weights/best.pt --output weights/vehicle_yolo11n.onnx
python -m scripts.eval.eval_models --task m1 --arch yolo --data data/m1_dataset_gemini/data.yaml --split val --provider cuda
python -m scripts.eval.verify_onnx_contracts --provider cuda --mode all --include-comparison
python -m pytest tests
```

Tạo lại biểu đồ báo cáo và biên dịch PDF LaTeX hai lượt để cập nhật mục lục và danh sách:

```powershell
python -m scripts.report.generate_report_figures --provider cuda --skip-runtime-samples
tectonic report/project/bao_cao.tex
tectonic report/project/bao_cao.tex
```

## Báo cáo và kiểm thử

`report/project/bao_cao.tex` là nguồn báo cáo; PDF, số liệu, benchmark, biểu đồ và bảng tái lập nằm trong các thư mục con tương ứng của `report/`. Chạy toàn bộ test bằng `python -m pytest tests`.

