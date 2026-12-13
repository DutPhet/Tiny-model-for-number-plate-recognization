# Kết quả chọn phiên bản ONNX ngày 13/12/2026

Đo bằng `scripts/eval/eval_models.py` trong `.venv-yolo`, ONNX Runtime 1.22.0, RTX 4060 Laptop. Mỗi phiên suy luận đã kiểm tra CUDAExecutionProvider đứng đầu. Các dòng dùng một ảnh mỗi lần gọi. Độ trễ bao gồm tiền xử lý, suy luận và giải mã, loại thời gian đọc ảnh. FPS tương đương bằng 1.000 chia thời gian trung bình (ms), có tính lượt đầu vì script không chạy khởi động riêng. Các lượt đo diễn ra tuần tự, nên kết quả tốc độ còn phụ thuộc vào tải máy.

## Nhận dạng biển số

Dùng hai danh sách của `data/m3_dataset_vlm` với cùng cấu hình xử lý cho mỗi mô hình theo sidecar. Manifest hai cột được trình đọc gán mặc định một dòng. EM là tỷ lệ khớp toàn biển. Độ chính xác ký tự quy ước bằng 100% trừ CER. Các tỷ lệ tính theo phần trăm.

| Mô hình | Tập | Ảnh | EM thô / sau luật | CER thô / sau luật | Ký tự đúng thô / sau luật | p50 / p95 (ms) | FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| PP-OCRv5 gốc | val | 449 | 73,27 / 73,94 | 5,02 / 5,87 | 94,98 / 94,13 | 9,63 / 15,29 | 97,69 |
| PP-OCRv5 gốc | test_m2 | 133 | 60,90 / 61,65 | 7,90 / 8,52 | 92,10 / 91,48 | 10,18 / 14,31 | 89,49 |
| PP-OCRv5 VLM | val | 449 | 66,37 / 73,27 | 6,85 / 6,15 | 93,15 / 93,85 | 8,70 / 16,25 | 103,69 |
| PP-OCRv5 VLM | test_m2 | 133 | 52,63 / 53,38 | 11,68 / 12,20 | 88,32 / 87,80 | 8,80 / 14,05 | 102,73 |
| PP-OCRv5 v3 BGR | val | 449 | 74,61 / 81,07 | 4,81 / 4,20 | 95,19 / 95,80 | 10,27 / 18,36 | 88,16 |
| PP-OCRv5 v3 BGR | test_m2 | 133 | 62,41 / 65,41 | 8,25 / 7,99 | 91,75 / 92,01 | 12,05 / 16,01 | 48,34 |
| LPRNet gốc | val | 449 | 56,57 / 56,57 | 9,60 / 9,96 | 90,40 / 90,04 | 3,59 / 6,41 | 248,04 |
| LPRNet gốc | test_m2 | 133 | 39,85 / 39,85 | 18,09 / 18,88 | 81,91 / 81,12 | 3,33 / 5,94 | 238,41 |
| LPRNet v2 | val | 449 | 39,87 / 40,09 | 14,62 / 14,90 | 85,38 / 85,10 | 3,62 / 6,42 | 246,82 |
| LPRNet v2 | test_m2 | 133 | 17,29 / 17,29 | 25,20 / 26,08 | 74,80 / 73,92 | 3,63 / 5,89 | 239,37 |

Ưu tiên tỷ lệ khớp sau áp dụng luật trên test, đối chiếu với val và CER. PP-OCRv5 v3 đọc đúng thêm 5 biển trên 133 ảnh test so với bản gốc (87 so với 82). Bản gốc có CER thô thấp hơn trên test. LPRNet gốc có EM cao hơn v2 trên cả hai tập.

## Phát hiện phương tiện

Cả hai D-FINE-N dùng `data/m1_day_night_balanced/data.yaml`, sàn 0,001. P và R tại IoU 0,50 dùng cùng sàn để đối chiếu, có thể khác xa ngưỡng hoạt động. Tập test đã tham gia chọn phiên bản.

| Mô hình | Tập | Ảnh | mAP50 / mAP50–95 (%) | P / R (%) | AP50 ô tô / xe máy (%) | AP50 tải / buýt (%) | p50 / p95 (ms) | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| D-FINE-N gốc | val | 797 | 70,92 / 56,71 | 27,50 / 79,44 | 81,41 / 72,67 | 61,40 / 68,21 | 37,71 / 47,59 | 25,83 |
| D-FINE-N gốc | test | 817 | 50,93 / 32,51 | 16,95 / 83,97 | 71,07 / 74,67 | 27,04 / 30,93 | 38,02 / 47,87 | 25,58 |
| D-FINE-N v2 | val | 797 | 71,35 / 56,00 | 27,49 / 78,93 | 80,92 / 71,61 | 63,69 / 69,19 | 53,18 / 60,10 | 19,52 |
| D-FINE-N v2 | test | 817 | 47,88 / 30,32 | 17,39 / 83,45 | 71,50 / 72,36 | 18,06 / 29,61 | 49,83 / 59,65 | 20,12 |

Giữ D-FINE-N gốc theo mAP50–95 trên cả hai tập, mAP50 trên test và độ trễ. V2 nhỉnh hơn về mAP50 trên val. Hai tệp đều chạy trọn hai tập. Hai YOLO giữ nguyên, các hình sử dụng kết quả ONNX đã lưu của YOLO M1 test và M2 val.

## Truy vết tệp

Mỗi tên bên dưới có hai tệp đi kèm đuôi `.onnx` và `.meta.json`. Vị trí ở hai cột cuối tính từ gốc dự án.

| Bản | Tên tham chiếu | Tệp ONNX sau khi dọn | Thư mục huấn luyện sau khi dọn |
|---|---|---|---|
| PP-OCRv5 gốc | `plate_rec_ppocrv5` | `tmp/weights/plate_rec_ppocrv5.onnx` | `tmp/runs/train/m3_plate_ppocrv5` |
| PP-OCRv5 VLM | `plate_rec_ppocrv5_vlm` | `tmp/weights/plate_rec_ppocrv5_vlm.onnx` | `tmp/runs/train/m3_plate_ppocrv5_vlm` |
| PP-OCRv5 v3 BGR | `plate_rec_ppocrv5_v3` | `weights/plate_rec_ppocrv5.onnx` | `runs/train/m3_plate_ppocrv5_bgr` |
| LPRNet gốc | `plate_rec_lprnet` | `weights/plate_rec_lprnet.onnx` | `runs/train/m3_plate_lprnet` |
| LPRNet v2 | `plate_rec_lprnet_v2` | `tmp/weights/plate_rec_lprnet_v2.onnx` | `tmp/runs/train/m3_plate_lprnet_v2` |
| D-FINE-N gốc | `vehicle_dfine_n` | `weights/vehicle_dfine_n.onnx` | `runs/train/m1_vehicle_dfine_n` |
| D-FINE-N v2 | `vehicle_dfine_n_v2` | `tmp/weights/vehicle_dfine_n_v2.onnx` | `tmp/runs/train/m1_vehicle_dfine_n_balanced` |
| M1 YOLO11n v2 | `vehicle_yolo11n` | `weights/vehicle_yolo11n.onnx` | `runs/train/m1_vehicle_yolo11n_day_night_v2` |
| M2 YOLO11n | `plate_yolo11n` | `weights/plate_yolo11n.onnx` | `runs/train/m2_plate_yolo11n` |

Ba tệp khởi tạo huấn luyện chuyển từ `weights/pretrained/` sang `tmp/weights/pretrained/` gồm `Final_LPRNet_model.pth`, `latin_PP-OCRv5_mobile_rec_pretrained.pdparams` và `pretrained_plate_detector.pt`. Tên PP-OCRv5 không có hậu tố trong các JSON gốc trước đổi tên chỉ bản đầu tiên. Đối chiếu SHA-256 trong [CSV](../../tables/model_selection.csv) để xác định đúng phiên bản.

Các JSON so sánh gốc ở `tmp/evaluation_ocr_dfine/`. Số liệu cũ ở `tmp/before_ocr_v3/report/`. Ảnh cũ và ảnh đơn minh họa ở `tmp/bao-cao-unused/`. Báo cáo chính dùng [nguồn LaTeX](../../project/bao-cao.tex) và [hình](../../figures/). [Benchmark đa clip](../../benchmarks/multiclip_cuda_rtx4060.json) đo giữa clip, [benchmark bốn tổ hợp](../../benchmarks/e2e_matrix_crowded.json) đo đầu clip. Cả hai dùng 10 khung khởi động và 150 khung đo. Chưa có nhãn biển theo quỹ đạo để tính độ chính xác đầu cuối.
