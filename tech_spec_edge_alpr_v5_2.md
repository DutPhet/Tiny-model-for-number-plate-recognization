# Đặc tả Kỹ thuật: Hệ thống Nhận diện Giao thông ANPR ở Biên (BTL Edition)

| Mục | Giá trị |
| :--- | :--- |
| Phiên bản | **5.2 (BTL Edition — Nền tảng v5.1 + Chế độ Quét Biển Trực tiếp Full-Frame Tiled M2 & Sửa lỗi Nhầm Ký tự OCR theo Vị trí)** |
| Chế độ vận hành | Hai chế độ chạy độc lập từ chung một nền tảng ONNX Runtime:<br>- **`traffic` (Giao thông Cascade — tiêu chuẩn):** **M1** phát hiện & phân loại 4 loại xe $\rightarrow$ cắt ROI theo xe $\rightarrow$ **M2** định vị biển số theo lô ROI $\rightarrow$ **M3** đọc ký tự biển số VN.<br>- **`traffic_fullframe` (Giao thông Quét Biển Trực tiếp — chuyên trị ùn tắc/góc cao):** Chia vùng giao thông thành lưới ô chồng lấn $\rightarrow$ **M2** phát hiện trực tiếp toàn bộ biển số ở độ phân giải gốc 1:1 $\rightarrow$ **M3** đọc & hiệu chỉnh ký tự theo vị trí. |
| Kiến trúc chạy | Đường ống bất đồng bộ/tối ưu lô (batched) dùng **ONNX Runtime** (tự động nhận GPU CUDA nếu có, không thì chạy CPU), không phụ thuộc `torch`/`paddle`/`ultralytics` lúc suy luận. |
| Mô hình mặc định & So sánh | **Mặc định:** `YOLO11n` (M1, M2), `PP-OCRv5` (M3).<br>**Mở rộng so sánh kiến trúc mô hình:** `D-FINE-N` cho M1 (Transformer/DETR vs CNN) và `LPRNet` cho M3 (CNN siêu nhẹ vs PP-OCRv5).<br>**Mở rộng so sánh kiến trúc luồng xử lý:** `traffic` (Cascade M1 $\rightarrow$ M2) vs `traffic_fullframe` (Tiled Full-Frame M2 + M3). |
| Phạm vi | Dự án Bài tập lớn (BTL): tối ưu độ chính xác cả ở làn thông thoáng lẫn ùn tắc đông xe máy, kiến trúc mô-đun sạch, có bộ công cụ đánh giá & so sánh thực nghiệm đầy đủ. **Không** xử lý vi phạm giao thông. |

### Quy ước hệ tọa độ & ký hiệu

* **Hệ tọa độ:** pixel ảnh gốc, gốc ở góc trên-trái, $x$ sang phải, $y$ xuống dưới; box `xyxy` kiểu `float`. Kích thước ảnh luôn ghi theo thứ tự **(H, W)**.
* **Ba module ONNX** gồm M1 phát hiện xe, M2 định vị biển và M3 đọc ký tự.

---

## 1. Kiến trúc Hệ thống & Hai Chế độ Thực thi

### 1.1. Chế độ Giao thông Cascade (`--mode traffic`)

```text
Khung gốc (H, W)
  ├─► [Vòng chính — chạy mọi khung]
  │     1. M1 (mặc định YOLO11n 640x384 | so sánh D-FINE-N 640x640, batch=1): phát hiện & phân loại 4 lớp xe
  │     2. Hậu xử lý + Vùng: lọc điểm (+ NMS nếu YOLO) -> lọc ignore_polygons -> lọc hình học
  │     3. Tracker (Kalman 8D + ByteTrack 2 vòng + BIoU + phạt lớp) + ClassStabilizer
  │     4. BatchDispatcher (gom lô ROI từ khung gốc cho hàng đợi Biển số):
  │          • Lọc xe kỳ vọng biển (bỏ motorcycle ở góc front), bỏ xe đã khóa biển & cooldown,
  │            gom tối đa max_plate_batch (mặc định 8 GPU / 4 CPU, tối đa 16)
  │     5. Áp kết quả từ Worker -> Chiếu lại box biển -> Vẽ khung/nhãn + Ghi JSONL
  │
  └─► [Reader Worker — luồng nền bất đồng bộ, hàng đợi latest-wins theo track_id]
        └─► Nhánh Biển số (M2 + M3):
              Cắt ROI theo track_id -> Batch M2 (B x 3 x 384 x 384) -> Gắn 1-1 vào track_id
              -> Cắt biển -> Unwrap (nếu 2 dòng, theo target_hw của M3)
              -> Batch M3 (mặc định PP-OCRv5: B_p x 3 x 48 x 224 | so sánh LPRNet: B_p x 3 x 24 x 94)
              -> Hiệu chỉnh nhầm ký tự theo vị trí & Luật VN
```

- **Đặc điểm & Phạm vi tối ưu:** M1 chạy trên ảnh thu nhỏ; ROI cho M2 cắt từ khung gốc theo khung xe. Khi xe đã khóa biển (`is_locked == True`), ngừng hoàn toàn tác vụ M2/M3 cho track đó. Phù hợp nhất với **camera đặt thấp/trung bình, góc nhìn dọc làn, phương tiện tách bạch** (xe ít bị người ngồi sau hoặc vật cản che mất thân xe).
- **Hàng đợi Worker (Latest-Wins):** Ghi đè dữ liệu khung mới nhất nếu cùng `track_id` đang chờ; giữ tối đa `max_plate_batch` xe có điểm ưu tiên $S_{\text{prio}}$ cao nhất.
- **Dấu thời gian $t$:** Video tệp lấy `frame_idx / fps`; camera/RTSP lấy đồng hồ đơn điệu (`time.monotonic()`). Bước $\Delta t$ cho Kalman kẹp trong $[0.001,\ 0.5]\text{ s}$.
- **Chế độ ảnh đơn:** Chạy đồng bộ không dùng thread nền với `min_hits = 1`, `lock_min_votes = 1`.

### 1.2. Chế độ Giao thông Quét Biển Trực tiếp (`--mode traffic_fullframe`)

Khắc phục điểm nghẽn **chết dây chuyền (cascading failure)** của kiến trúc Cascade trong cảnh **kẹt xe dày đặc, camera góc cao, hoặc xe máy bị che khuất một phần thân xe** (khi M1 bắt nhầm lưng người lái hoặc bỏ sót xe bị che, khiến M2 không bao giờ được gọi vào vùng có biển).

```text
Khung gốc (H, W)
  ├─► [Nhánh A — Định vị Biển trực tiếp Toàn khung (chạy mỗi fullframe.scan_interval khung)]
  │     1. Chia vùng giám sát (y >= y_start_ratio * H) thành lưới ô chồng lấn (mặc định 4x3, overlap=0.22)
  │        để giữ nguyên độ nét gốc 1:1 của biển số nhỏ khi đưa vào M2 (384x384)
  │     2. Batch M2: suy luận theo từng cụm <= max_plate_batch -> Chiếu tọa độ về khung gốc
  │     3. Global NMS (IoU >= 0.40): gộp các phát hiện trùng lặp ở vùng biên chồng lấn giữa các ô lưới
  │     4. Lọc độ nét & Cắt biển -> Unwrap -> Batch M3 -> Hiệu chỉnh nhầm ký tự theo vị trí & Luật VN
  │
  └─► [Theo dõi biển & bỏ phiếu — FullFramePlateTracker]
        1. Ghép một-một bằng Hungarian theo tâm dự đoán từ vận tốc, cổng max(90 px, 2.2 × đường chéo biển).
        2. Làm mượt box biển bằng EMA (alpha 0.65). Chỉ xuất track có quan sát trong khung hiện tại.
        3. Hiện lần đọc hợp lệ đầu tiên khi conf_mean >= 0.70. Khóa ngay nếu đủ nét,
           conf_mean >= 0.85 và conf_min >= 0.70. Các lần đọc khác dùng bỏ phiếu và biên điểm.
        4. Biển 2 dòng loại ứng viên ONE_LETTER 7 ký tự. Suy loại phương tiện từ mẫu đã xác thực
           và layout. Trả unknown khi chưa có kết quả. vehicle_box_xyxy luôn null.
```

- **Tối ưu tốc độ thời gian thực (`scan_interval`):** Không bắt buộc quét lưới M2 ở mọi khung 60 FPS; cấu hình `fullframe.scan_interval` (mặc định `1` trên GPU mạnh hoặc `2` khi video 60 FPS) giúp cân bằng giữa FPS xử lý và tốc độ gom phiếu.
- **Tương thích đầu ra:** Trả về cùng đối tượng `FrameResult` và danh sách `TrackResult` (có đủ `track_id`, `vehicle_class`, `vehicle_box_xyxy`, `plate_box_xyxy`, `plate_display`, `is_locked`, `votes`) để dùng chung hoàn toàn bộ hiển thị `visualize.py`, ghi JSONL, Web Demo và bộ công cụ đánh giá `eval_e2e_video.py`.

- Web Demo ghép JPEG với kết quả theo phiên, nguồn và số khung hình. Chỉ vẽ khung biển mảnh trên khung đã quan sát. Ảnh chụp của cùng biển chuẩn hóa được gộp trong cửa sổ 8 giây và thay bằng ảnh có điểm cao hơn rõ rệt.

### 1.3. Cơ chế Hoán đổi Mô hình & Kiến trúc (Metadata & Config-Driven)

- Giữ nguyên 4 tổ hợp mô hình (`YOLO11n` vs `D-FINE-N` ở M1; `PP-OCRv5` vs `LPRNet` ở M3) và mở rộng thêm trục so sánh **2 kiến trúc luồng xử lý** (`traffic` Cascade vs `traffic_fullframe` Tiled) trên cùng tập video thực nghiệm.

---

## 2. Cấu hình & Hợp đồng Mô hình

### 2.1. Tệp cấu hình (2 tệp YAML)

- `configs/config.yaml`:
  - `app.mode`: `"traffic"` | `"traffic_fullframe"`.
  - `camera`: `view_mode` (`"both"` | `"front"` | `"rear"`, mặc định `"both"` cho phép đọc biển xe máy ở cả hai hướng), `capture_polygon`, `ignore_polygons`.
  - `fullframe`: Tham số riêng cho chế độ `traffic_fullframe`:
    - `grid_cols`: `4`, `grid_rows`: `3`, `tile_overlap`: `0.22`
    - `y_start_ratio`: `0.14` (bỏ dải trời/cây phía trên cùng để tiết kiệm ô lưới)
    - `nms_iou`: `0.40`, `min_sharpness`: `25.0`, `scan_interval`: `3`
    - `track_ttl_sec`: `2.5`, `lock_min_votes`: `2`, `lock_min_avg_score`: `0.68`
  - `m1`..`m3`, `guard`, `stabilizer`, `tracker`, `dispatcher`, `roi`, `voting`, `display`, `privacy`.
- `configs/plate_rules.yaml`: Biểu thức luật biển số VN, danh sách mã tỉnh, quy tắc định dạng hiển thị và cấu hình `ocr_confusion_correction` (bật/tắt tự sửa nhầm chữ–số theo vị trí và hệ số phạt mềm `ocr_correction_mult: 0.75`).

### 2.2. Hợp đồng Mô hình ONNX (`.onnx` + `.meta.json`)

**Bảng A — 3 Module Mặc định (M1 4 lớp, bỏ M5):**

| Module | `arch` | Tệp mặc định | Đầu vào `(N, C, H, W)` | Batch động | Đầu ra | Chế độ nạp |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `m1_vehicle` | `yolo` | `vehicle_yolo11n.onnx` | `(1, 3, 384, 640)` | Không | `(1, 8, 5040)` — 4 lớp xe | `traffic` |
| `m2_plate` | `yolo` | `plate_yolo11n.onnx` | `(B, 3, 384, 384)` | Có | `(B, 6, 3024)` — 2 lớp biển | `traffic`, `traffic_fullframe` |
| `m3_ocr` | `ppocr` | `plate_rec_ppocrv5.onnx` | `(B, 3, 48, 224)` | Có | `(B, T>=21, 32)` — 31 ký tự + blank | `traffic`, `traffic_fullframe` |

**Bảng B — 2 Mô hình Mở rộng So sánh:**

| Module | `arch` | Tệp mặc định | Đầu vào `(N, C, H, W)` | Batch động | Đầu ra | Chế độ nạp |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `m1_vehicle` | `dfine` | `vehicle_dfine_n.onnx` | `(1, 3, 640, 640)` | Không | `logits: (1, 300, 4)` & `boxes: (1, 300, 4)` | `traffic` |
| `m3_ocr` | `lprnet` | `plate_rec_lprnet.onnx` | `(B, 3, 24, 94)` | Có | `(B, T>=18, 32)` — 31 ký tự + blank | `traffic`, `traffic_fullframe` |

- Bộ nạp (`backend.py`) kiểm tra `module`, `arch`, `input_hw`, `class_names`/`charset` và hình dạng tensor; bắt buộc `m1_vehicle` có đúng 4 lớp `["car", "motorcycle", "truck", "bus"]`.

---

## 3. Chi tiết Kỹ thuật từng Module

### 3.1. Module 1 — Phát hiện & Phân loại Phương tiện (4 lớp)

- **4 lớp xe:** `0: car`, `1: motorcycle`, `2: truck`, `3: bus`.
- **`YOLO11n` (`arch: yolo`):** Letterbox `(384, 640)`, `score >= 0.25`, NMS `iou = 0.60`, `max_det = 60`.
- **`D-FINE-N` (`arch: dfine`):** Letterbox `(640, 640)`, `score >= 0.25`, `max_det = 60`, NMS-free mặc định.
- **Hậu xử lý & Ổn định:** Chiếu tọa độ về khung gốc $\rightarrow$ lọc `ignore_polygons` $\rightarrow$ lọc hình học ($w \ge 0.022W$, $h \ge 0.045H$, diện tích $\le 0.80WH$, tỉ lệ $h/w$) $\rightarrow$ `ClassStabilizer` ($\lambda = 0.8$, ngưỡng đổi lớp $1.3\times$).

### 3.2. Tracking & Gom lô (cho chế độ `traffic` Cascade)

- **Kalman 8D + ByteTrack 2 vòng + BIoU + Phạt lớp:** Giữ nguyên như v5.1 (`high_thresh = 0.50`, `low_thresh = 0.25`, `min_hits = 3`, `max_lost_sec = 1.0`, phạt `-0.60` giữa `motorcycle` và nhóm ô tô).
- **BatchDispatcher:** Lọc xe trong `capture_polygon`, chưa khóa biển, `plate_expected` theo `view_mode`, chọn tối đa `max_plate_batch` xe có $S_{\text{prio}} = 0.60(y_2/H) + 0.40\sqrt{wh/(WH)}$ cao nhất, cắt ROI đệm `pad_ratio = 0.08`.

### 3.3. Module 2 — Định vị Biển số (2 lớp: `plate_1line`, `plate_2line`)

- **Đầu vào:** Batch `(B, 3, 384, 384)` (letterbox đệm 114, RGB, chia 255.0).
- **Ở chế độ `traffic`:** Mỗi ROI là 1 khung xe (`top_k = 1`, `score >= 0.40`, tâm biển phải nằm trong `vehicle_box_xyxy`).
- **Ở chế độ `traffic_fullframe`:** Mỗi ROI là 1 ô lưới của khung hình (`top_k = 5`, `score >= 0.35`), chiếu tọa độ về khung gốc, khử trùng lặp giữa các ô lưới chồng lấn bằng Global NMS (`IoU >= 0.40`) rồi gửi các crop biển đủ nét đến M3.
- **Cắt biển & Độ nét:** Cắt từ ảnh gốc với đệm `0.04` mỗi cạnh ($h \ge 8, w \ge 16$), tính độ nét Laplacian chuẩn hóa chiều cao 48px.

### 3.4. Module 3 — Đọc Ký tự (CTC), Hiệu chỉnh Vị trí OCR & Bỏ phiếu

- **Bộ ký tự thống nhất:** 31 ký tự `"0123456789ABCDEFGHKLMNPRSTUVXYZ"` (`blank = 0`).
- **Tiền xử lý (`unwrap.py`):** `plate_1line` giữ tỉ lệ + đệm; `plate_2line` tách đôi theo hàng có đạo hàm ngang Sobel-X nhỏ nhất trong $[0.40h, 0.62h]$ rồi ghép ngang thành `(48, 224)` cho `PP-OCRv5` (dải đệm xám 114 rộng 10 px giữa hai dòng) hoặc `(24, 94)` cho `LPRNet`.
- **Hiệu chỉnh nhầm lẫn ký tự OCR theo vị trí biển Việt Nam (`rules.py`):**
  - Trước bước khớp regex `T1`/`T2`, nếu chuỗi chuẩn hóa chưa khớp mẫu hợp lệ (ví dụ M3 đọc chữ `S` thành số `5` trong `505189780` hoặc số `0` thành `D`), thực hiện hiệu chỉnh có kiểm soát theo vị trí cấu trúc biển VN (độ dài 7–9 ký tự):
    - **2 ký tự đầu (mã tỉnh):** ép ký tự dễ nhầm sang chữ số (`S -> 5`, `B -> 8`, `D/O -> 0`, `Z -> 2`, `I/L -> 1`, `G -> 6`).
    - **Ký tự thứ 3 (sê-ri chữ cái):** ép chữ số dễ nhầm sang chữ cái hợp lệ (`5 -> S`, `0 -> D`, `8 -> B`, `2 -> Z`, `6 -> G`, `1 -> L`).
    - **4–5 ký tự cuối (số thứ tự):** ép chữ cái dễ nhầm sang chữ số.
  - Nếu chuỗi sau hiệu chỉnh khớp regex `T1`/`T2` và mã tỉnh hợp lệ, chấp nhận ứng viên và nhân trọng số phiếu với `ocr_correction_mult = 0.75` (để chuỗi đọc đúng nguyên bản không qua hiệu chỉnh luôn được ưu tiên cao hơn).
- **Luật biển số VN & Bỏ phiếu (`rules.py`, `voting.py`):**
  - Chặn biển ngoại giao/nước ngoài (`NG`, `NN`, `CV`, `QT` $\rightarrow$ `unsupported_format`).
  - Khớp mẫu `T1` (`^[1-9][0-9]L{1,2}[0-9]{4,5}$`) và `T2` (`^[1-9][0-9](?:L|MD)[0-9][0-9]{4,5}$`).
  - Khóa biển khi đạt ngưỡng phiếu bầu (`lock_min_votes`), độ tin cậy trung bình và tỉ số vượt trội `lock_margin_ratio`.

---

## 4. Đầu ra: Hiển thị, Dữ liệu & CLI

### 4.1. Giao diện dòng lệnh (`cli.py`)

```bash
# 1. Chế độ Giao thông Cascade mặc định (YOLO11n + PP-OCRv5)
edge-alpr --mode traffic --source samples/demo_day1.mp4 \
          --view-mode rear --max-plate-batch 8 \
          --output report/pipeline/traffic_cascade.mp4 --json-out report/pipeline/traffic_cascade.jsonl

# 2. Chế độ Giao thông Quét Biển Trực tiếp Full-Frame (chuyên trị kẹt xe đông xe máy)
edge-alpr --mode traffic_fullframe --source samples/demo_crowded.mp4 \
          --view-mode rear --max-plate-batch 12 \
          --output report/pipeline/traffic_fullframe.mp4 --json-out report/pipeline/traffic_fullframe.jsonl

# 3. Chế độ Giao thông so sánh mô hình (D-FINE-N + LPRNet)
edge-alpr --mode traffic --source samples/demo_day1.mp4 \
          --m1-model weights/vehicle_dfine_n.onnx \
          --m3-model weights/plate_rec_lprnet.onnx \
          --output report/pipeline/traffic_dfine_lprnet.mp4 --json-out report/pipeline/traffic_dfine_lprnet.jsonl

```

---

## 5. Đánh giá, Benchmark & Kiểm thử

### 5.1. Đánh giá & So sánh phục vụ Báo cáo (`scripts/`)

- **`scripts/eval/eval_models.py`:** Đánh giá từng mô hình ONNX độc lập (M1 `YOLO11n`/`D-FINE-N`, M2; M3 `PP-OCRv5`/`LPRNet`), báo cáo cả kết quả raw và sau `ocr_confusion_correction`.
- **`scripts/eval/eval_e2e_video.py`:** Đánh giá mức track trên video theo **2 chiều thực nghiệm**:
  1. **So sánh kiến trúc mô hình:** `YOLO11n+PP-OCRv5` vs `D-FINE-N+PP-OCRv5` vs `YOLO11n+LPRNet` vs `D-FINE-N+LPRNet`.
  2. **So sánh kiến trúc luồng phát hiện biển:** `traffic` (Cascade `M1 -> M2`) vs `traffic_fullframe` (Tiled `Full-Frame M2 + M3`) trên cả nhóm video **giao thông thông thoáng** lẫn **giao thông ùn tắc/góc cao**, đo `plate_lock_accuracy`, `motorcycle_lock_recall`, `false_lock_rate`, `time_to_lock` (p50/p95).
- **`scripts/eval/benchmark_pipeline.py`:** Đo độ trễ p50/p95/p99 từng giai đoạn, FPS thực tế, Peak RSS RAM, so sánh trực tiếp pipeline trên CPU và GPU.
- **`scripts/report/generate_report_figures.py`:** Tạo biểu đồ và bảng từ metric/benchmark đã lưu; không tự đổi số liệu validation thành test.

Đầu ra đánh giá tập trung trong `report/`: `metrics/` lưu phép đo từng mô hình, `pipeline/` lưu kết quả theo video, `benchmarks/` lưu phép đo thời gian, `figures/` lưu hình và `project/` chứa báo cáo LaTeX/PDF. Cấu trúc script được nhóm theo `scripts/{data,train,export,eval,report}/`; lệnh chính nằm trong `README.md` ở gốc repo.

### 5.2. Kiểm thử tự động (`pytest`)

Giữ nguyên quy tắc cách ly thư viện training qua AST (`src/edge_alpr/` không import `torch`, `ultralytics`, `paddle`, `onnx`, `matplotlib`). Bổ sung unit test cho `traffic_fullframe` (tiling, global NMS, ghép theo vận tốc, làm mượt box biển và chặn hộp ma, `FullFramePlateTracker`) và hiệu chỉnh OCR theo vị trí biển VN.
