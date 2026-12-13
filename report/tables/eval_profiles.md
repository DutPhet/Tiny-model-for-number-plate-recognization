# VN-EdgeAlpr · Đối chiếu ONNX trên RTX 4060 Laptop

CUDAExecutionProvider, TF32 mặc định, một ảnh mỗi lần gọi. p50 tính bằng ms, gồm tiền xử lý, suy luận và giải mã, loại thời gian đọc ảnh. Các chỉ số chất lượng tính bằng %. P và R tính gộp tại ngưỡng của mỗi hàng. AP nội suy 101 điểm theo trình đo của dự án. Cấu hình COCO dùng NMS theo lớp 0,70, tối đa 300 hộp và bỏ lọc hình học. Cấu hình runtime dùng NMS 0,50, giữ 60 hộp M1 trước lọc hình học và gộp khung hoặc 3 hộp M2.

## M1 · YOLO11n, sàn điểm 0,001

Bộ ngày–đêm có 797 ảnh validation và 817 ảnh test. Cả hai bản xuất dùng cùng 175 tensor FP32. Các cột theo lớp là AP50.

| Tập | Đầu vào H × W | Bộ lọc | P | R | mAP50 | mAP50:95 | Ô tô | Xe máy | Xe tải | Xe buýt | p50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val | 384 × 640 | coco | 16,70 | 96,59 | 82,94 | 64,93 | 94,55 | 88,23 | 72,19 | 76,80 | 29,87 |
| val | 384 × 640 | runtime | 46,60 | 75,74 | 68,45 | 54,00 | 80,39 | 67,87 | 60,67 | 64,87 | 33,88 |
| val | 640 × 640 | coco | 16,46 | 97,49 | 84,28 | 66,28 | 95,06 | 89,82 | 75,12 | 77,11 | 32,45 |
| val | 640 × 640 | runtime | 47,35 | 75,65 | 69,41 | 55,36 | 80,40 | 67,99 | 64,05 | 65,20 | 30,19 |
| test | 384 × 640 | coco | 13,90 | 87,87 | 47,20 | 29,45 | 76,45 | 73,68 | 16,99 | 21,69 | 35,03 |
| test | 384 × 640 | runtime | 30,97 | 72,11 | 42,60 | 26,34 | 68,76 | 64,16 | 16,06 | 21,45 | 37,08 |
| test | 640 × 640 | coco | 13,75 | 86,91 | 46,99 | 29,34 | 75,43 | 72,22 | 15,90 | 24,41 | 30,18 |
| test | 640 × 640 | runtime | 30,06 | 71,73 | 42,05 | 26,13 | 67,95 | 63,56 | 15,72 | 20,98 | 38,34 |

Giữ 384 × 640. Trên test, kích thước 640 × 640 giảm 0,21 điểm mAP50 với cấu hình COCO và 0,55 điểm với bộ lọc vận hành. D-FINE-N v1 trên test đạt 50,93% và p50 35,67 ms với bộ giải mã riêng. Hai hồ sơ benchmark video vẫn khớp SHA-256 của năm mô hình triển khai.

## M2 · YOLO11n, 661 ảnh validation, 842 hộp nhãn

| Bộ lọc | conf | P | R | F1 | mAP50 | mAP50:95 | AP50 một dòng | AP50 hai dòng | p50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| runtime | 0,4 | 96,41 | 86,10 | 90,97 | 88,51 | 70,09 | 94,28 | 82,74 | 17,47 |
| runtime | 0,25 | 95,44 | 86,94 | 90,99 | 88,99 | 70,32 | 94,28 | 83,70 | 20,30 |
| runtime | 0,001 | 56,85 | 87,77 | 69,00 | 89,46 | 70,50 | 94,28 | 84,64 | 17,60 |
| coco | 0,001 | 24,38 | 97,39 | 38,99 | 95,45 | 73,69 | 96,05 | 94,85 | 19,12 |

Mốc 88,51% được tái hiện ở 0,40. Điểm đỉnh khi huấn luyện là 96,986%, checkpoint được chọn ghi 96,928%. Số liệu đo AP không thay đổi ngưỡng chạy video.

## M3 · Đối chiếu cách xác định bố cục

Mỗi ô ghi kết quả giả định một dòng / suy theo tỷ lệ. Ưu tiên nhãn bố cục gốc nếu có.

| Tập | Mô hình | Số ảnh | Exact thô | Exact sau luật | CER thô | CER sau luật |
| --- | --- | --- | --- | --- | --- | --- |
| val | PP-OCRv5 v3 | 449 | 74,61 / 74,61 | 81,07 / 81,07 | 4,81 / 4,81 | 4,20 / 4,20 |
| val | LPRNet | 449 | 56,57 / 56,57 | 56,57 / 56,57 | 9,60 / 9,60 | 9,96 / 9,96 |
| test | PP-OCRv5 v3 | 133 | 62,41 / 62,41 | 65,41 / 65,41 | 8,25 / 8,25 | 7,99 / 7,99 |
| test | LPRNet | 133 | 39,85 / 39,85 | 39,85 / 39,85 | 18,09 / 18,09 | 18,88 / 18,88 |

Cả 582 ảnh đều có kích thước 48 × 224 và không có nhãn bố cục. Tỷ lệ rộng/cao không kích hoạt mở phẳng. Kiểm tra riêng trên 631 biển hai dòng đủ kích thước từ nhãn M2 đã gọi mở phẳng cho cả hai bộ đọc. Các ảnh này thiếu phiên âm để tính Exact hoặc CER.

[Số liệu đầy đủ](../diagnostics/eval_profiles.json)
