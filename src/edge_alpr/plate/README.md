# Phân hệ `src/edge_alpr/plate/` — Tiền xử lý OCR, M3 PP-OCRv5, Luật Biển VN, Gom phiếu & Màu biển

Tuân thủ **§3.3** (màu biển, độ nét) và **§3.4** của đặc tả kỹ thuật v3.0.

## Thành phần

| Tệp | Mục đặc tả | Vai trò |
| :--- | :--- | :--- |
| [`ocr_preprocess.py`](ocr_preprocess.py) | §3.4B, §6.3 | Chuẩn bị ảnh theo layout M2: `plate_1line` resize giữ tỉ lệ về $h=48$ + đệm phải $0$; `plate_2line` unwrap bằng cực tiểu đạo hàm Sobel-X trong $y \in [0.40h, 0.62h]$ + `INTER_CUBIC` ghép $(48, W_{\text{rec}})$. Dùng chung cho serve và `make_m3_dataset.py` |
| [`ocr.py`](ocr.py) | §3.4A, §3.4C | M3 `latin_PP-OCRv5_mobile_rec` CTC (31 ký tự + blank=0), giải mã `greedy` (mặc định) hoặc `beam_regex` (tùy chọn); tôn trọng `output.layout` (`ctc_probs_NTC` không softmax lại; `ctc_logits_TNC` mới softmax FP32); trả `ocr_conf_mean` và `ocr_conf_min` |
| [`rules.py`](rules.py) | §3.4D | Chuẩn hóa `clean`, chặn `FOREIGN` (`NG/NN/CV` theo cả 2 thứ tự) **trước** khi khớp `T1`/`T2`, kiểm tra mã tỉnh (`off`/`warn`/`strict`), tiên nghiệm mềm theo loại xe (`0.5`), và `format_plate_display` |
| [`voting.py`](voting.py) | §3.4E | `PlateVoteAggregator`: cổng chất lượng, phiếu độc lập ($\ge 0.10\text{ s}$), trọng số theo `ocr_conf_mean * sharpness * prior_mult`, khóa sớm, **duy nhất chuỗi khóa** trên track đang sống, audit tùy chọn, chống gán trùng `dup_plate_box` |
| [`color.py`](color.py) | §3.3 | Tách cụm nền bằng Otsu trên kênh V (quy đổi HSV OpenCV $H/2, S \cdot 255, V \cdot 255$), phân loại `white`/`yellow`/`blue`/`red`/`unknown`, ánh xạ `usage_category` (`DS`/`KD`/`CQ`/`QD`), bỏ phiếu màu theo `sharpness` |

## Ràng buộc Bắt buộc
- `is_valid_vn_plate(clean)` là **hàm duy nhất**, được gọi cả ở `pipeline.py` lẫn `PlateVoteAggregator.update()` (§3.4D).
- Chuỗi ngoại giao/tổ chức quốc tế (`FOREIGN`) bị gắn `unsupported_format` và không trở thành phiếu (§3.4D).
- Chuỗi nhập nhằng 8 ký tự `^\d{2}L\d{5}$` được `format_plate_display` định dạng lại mỗi khung vẽ theo loại xe ổn định hiện tại (`motorcycle` → `29-B1 1234`, khác → `30K-123.45`); sê-ri `MD` luôn hiển thị theo `T2` (`29-MD1 1234`) (§3.4D).
