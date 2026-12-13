# VN-EdgeAlpr v5.2

VN-EdgeAlpr phát hiện phương tiện, định vị biển số và nhận dạng ký tự trên video giao thông. Hai chế độ đang hỗ trợ là `traffic` (M1 → Tracker → M2 → M3) và `traffic_fullframe` (M2 quét toàn khung → M3). Chi tiết hợp đồng và cấu hình nằm trong [đặc tả v5.2](tech_spec_edge_alpr_v5_2.md).

## Trọng số chuẩn

| Module | Mô hình mặc định | Mô hình đối chiếu |
| --- | --- | --- |
| M1 | `weights/vehicle_yolo11n.onnx` | `weights/vehicle_dfine_n.onnx` |
| M2 | `weights/plate_yolo11n.onnx` | — |
| M3 | `weights/plate_rec_ppocrv5.onnx` | `weights/plate_rec_lprnet.onnx` |

Mỗi ONNX đi kèm sidecar `.meta.json`. PP-OCRv5 mặc định là bản v3 BGR từ `runs/train/m3_plate_ppocrv5_bgr/`. D-FINE-N và LPRNet dùng checkpoint gốc. Xem kết quả từng phiên bản trong `report/tables/model_selection.csv`.

M1 YOLO11n dùng trọng số ngày–đêm v2 với tên triển khai `vehicle_yolo11n.onnx`. Để `m1.model_path: null` cho phép chọn tệp theo `m1.arch` trong thư mục `--weights-dir`. Khi chỉ định `--m1-model` với `arch: auto`, pipeline đọc kiến trúc từ sidecar. Mặc định của Web Demo là `yolo_ppocr`.

D-FINE-N v1 là checkpoint epoch 19 của lần huấn luyện ban ngày. Cấu hình cũ được phục dựng, còn dữ liệu ngày–đêm hiện có phù hợp cho đối chiếu và thử nghiệm mới. Lệnh xuất thử dưới đây ghi vào thư mục riêng với tên mới cho từng lần chạy.

```powershell
$audit = Join-Path 'tmp' ('dfine-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
python -m scripts.export.export_dfine_onnx --weights runs/train/m1_vehicle_dfine_n/weights/best --output "$audit/vehicle_dfine_n.onnx" --val-data data/m1_day_night_balanced/data.yaml
```

Các run nằm trong `runs/train/<run_name>/` với checkpoint trong `weights/`, cấu hình, lịch sử epoch và log tại gốc run. Trọng số khởi tạo huấn luyện được lưu ở `tmp/weights/pretrained/`. Khi chuyển máy, cần mang theo thư mục này nếu muốn huấn luyện lại ngoại tuyến.

## Cài đặt và chạy

```powershell
$env:PYTHONUTF8 = "1"  # Hiển thị help/log tiếng Việt đúng trong Windows PowerShell
python -m pip install -r requirements.txt
# Hoặc cài repo ở chế độ phát triển, gồm test, Web Demo và biểu đồ:
python -m pip install -e ".[dev,demo,report]"
```

`requirements.txt` cài môi trường CPU cho inference và Web Demo. Để dùng NVIDIA GPU, trong môi trường riêng hãy gỡ `onnxruntime` rồi cài `onnxruntime-gpu` phù hợp với CUDA/cuDNN của máy; không cài đồng thời hai biến thể. Bộ phụ thuộc huấn luyện được tách riêng trong `requirements-train.txt` vì PyTorch/CUDA và PaddlePaddle có thể cần môi trường độc lập.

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

Các lệnh export D-FINE, LPRNet và PP-OCRv5 mặc định ghi model triển khai lần lượt vào `weights/vehicle_dfine_n.onnx`, `weights/plate_rec_lprnet.onnx` và `weights/plate_rec_ppocrv5.onnx`. Export YOLO nhận đường dẫn đích qua `--output`; dùng mẫu lệnh bên dưới để ghi đúng tên chuẩn. `requirements.txt` dành cho inference và Web Demo; `requirements-train.txt` dành cho train/export, với hướng dẫn tạo môi trường riêng cho các stack CUDA ở đầu tệp.

```powershell
python -m scripts.data.prepare_m1_data --help
python -m scripts.data.prepare_m2_data --help
python -m scripts.data.prepare_m3_data --help
python -m scripts.train.train_yolo --task m1 --data data/m1_day_night_balanced/data.yaml --epochs 80 --batch-size 16 --workers 4 --name m1_vehicle_yolo11n_day_night_v2
python -m scripts.train.train_dfine --data data/m1_day_night_balanced/data.yaml --epochs 100 --name dfine_retrain
python -m scripts.export.export_onnx --task m1 --checkpoint runs/train/m1_vehicle_yolo11n_day_night_v2/weights/best.pt --output weights/vehicle_yolo11n.onnx
python -m scripts.eval.eval_models --task m1 --arch yolo --data data/m1_day_night_balanced/data.yaml --split test --provider cuda --profile runtime --conf 0.001
python -m scripts.eval.eval_models --task m2 --data data/m2_dataset/data.yaml --split val --provider cuda --profile coco --conf 0.001
python -m scripts.eval.eval_models --task m3 --arch ppocr --manifest data/m3_dataset_vlm/test_m2_list.txt --provider cuda --layout-fallback aspect
python -m scripts.eval.verify_onnx_contracts --provider cuda --mode all --include-comparison
python -m scripts.eval.benchmark_multiclip --warmup 10 --frames 150
python -m pytest tests
```

Benchmark đa clip yêu cầu ONNX Runtime CUDA và RTX 4060; script kiểm tra provider thực tế, đồng bộ CUDA trước/sau mỗi frame và dừng nếu CUDA lỗi thay vì ghi số liệu CPU. Kết quả JSON nằm trong `report/benchmarks/multiclip_cuda_rtx4060.json`, CSV trong `report/tables/multiclip_cuda_rtx4060.csv`. Nhãn mật độ xe trong inventory là đánh giá định tính từ frame đại diện, không phải ground truth.

Tạo lại biểu đồ báo cáo và biên dịch PDF LaTeX hai lượt để cập nhật mục lục và danh sách:

```powershell
python -m scripts.eval.benchmark_pipeline --mode pipeline --matrix --video samples/demo_crowded.mp4 --provider cuda --warmup 10 --frames 150 --resolution 2560x1440 --json-out report/benchmarks/e2e_matrix_crowded.json
python -m scripts.report.generate_report_figures --provider cuda
python -m scripts.report.plot_multiclip_benchmark
tectonic report/project/bao-cao.tex
```

## Báo cáo và kiểm thử

[Bảng đối chiếu ONNX](report/tables/eval_profiles.md) tách riêng hai cấu hình YOLO. Dùng `--profile coco` để giữ các dự đoán điểm thấp khi đo AP và `--profile runtime` để đánh giá có bộ lọc triển khai. Với OCR thiếu nhãn bố cục, `--layout-fallback aspect` suy hai dòng khi rộng/cao dưới 2,2. Dùng `--layout-fallback single` để tái hiện cách cũ. Chỉ định `--json-out` riêng cho từng lần đo đối chứng.

Hình 1 được chỉnh trong [pipeline.drawio](report/project/pics/pipeline.drawio) và xuất bằng Draw.io dưới dạng PDF vector có cắt khoảng trắng và chừa lề, cùng thư mục với tên `pipeline.pdf`. Script tạo biểu đồ giữ nguyên hai tệp này.

`report/project/bao-cao.tex` là nguồn báo cáo. PDF, số liệu, benchmark, biểu đồ và bảng nằm trong các thư mục con của `report/`. Chạy toàn bộ test bằng `python -m pytest tests`.

Huấn luyện từ source dùng nhóm extra tương ứng, ví dụ `python -m pip install -e ".[train]"`; khi cần môi trường huấn luyện riêng, tham khảo lệnh YOLO/Paddle ở đầu `requirements-train.txt`.

