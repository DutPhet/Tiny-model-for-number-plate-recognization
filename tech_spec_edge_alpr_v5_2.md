# VN-EdgeAlpr v5.2 — Đặc tả kỹ thuật hệ thống nhận dạng biển số xe Việt Nam

| Mục | Giá trị |
| :--- | :--- |
| Phiên bản | **5.2 (BTL Edition — Nền tảng v5.1 + Chế độ Quét Biển Trực tiếp Full-Frame Tiled M2 & Sửa lỗi Nhầm Ký tự OCR theo Vị trí)** |
| Chế độ vận hành | Hai chế độ chạy độc lập từ chung một nền tảng ONNX Runtime:<br>- **`traffic` (Giao thông Cascade — tiêu chuẩn):** **M1** phát hiện & phân loại 4 loại xe $\rightarrow$ cắt ROI theo xe $\rightarrow$ **M2** định vị biển số theo lô ROI $\rightarrow$ **M3** đọc ký tự biển số VN.<br>- **`traffic_fullframe` (Giao thông Quét Biển Trực tiếp — chuyên trị ùn tắc/góc cao):** Chia vùng giao thông thành lưới ô chồng lấn $\rightarrow$ **M2** phát hiện biển sau khi letterbox từng ô về 384 × 384 $\rightarrow$ **M3** đọc & hiệu chỉnh ký tự theo vị trí. |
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
  │     2. Hậu xử lý: lọc điểm và NMS theo kiến trúc -> lọc ignore_polygons -> lọc hình học
  │     3. Tracker (Kalman 8D + ByteTrack 2 vòng + BIoU + phạt lớp) + ClassStabilizer
  │     4. BatchDispatcher (gom lô ROI từ khung gốc cho hàng đợi Biển số):
  │          • Lọc xe kỳ vọng biển (bỏ motorcycle ở góc front), bỏ xe đã khóa biển & cooldown,
  │            gom tối đa max_plate_batch (YOLO tự chọn 8 GPU / 4 CPU, D-FINE mặc định 4, tối đa 16)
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
  │        cắt từ khung gốc rồi letterbox riêng từng ô cho M2 (384x384)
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

- **Tối ưu tốc độ thời gian thực (`scan_interval`):** Cấu hình vận hành hiện tại đặt `fullframe.scan_interval = 3`, tức lịch quét M2 định kỳ mỗi ba frame (ngoài frame đầu). Khi benchmark gọi `process_frame(..., sync=True)`, `FullFrameTrafficPipeline` chủ động quét mọi frame để tạo phép đo tải tối đa; đây là chế độ đo, không phải mặc định vận hành.
- **Tương thích đầu ra:** Trả về cùng đối tượng `FrameResult` và danh sách `TrackResult` (có đủ `track_id`, `vehicle_class`, `vehicle_box_xyxy`, `plate_box_xyxy`, `plate_display`, `is_locked`, `votes`) để dùng chung hoàn toàn bộ hiển thị `visualize.py`, ghi JSONL, Web Demo và bộ công cụ đánh giá `eval_e2e_video.py`.

- Web Demo ghép JPEG với kết quả theo phiên, nguồn và số khung hình. Chỉ vẽ khung biển mảnh trên khung đã quan sát. Ảnh chụp của cùng biển chuẩn hóa được gộp trong cửa sổ 8 giây và thay bằng ảnh có điểm cao hơn rõ rệt.

#### Voting biển và vòng đời Capture History

- Trong `traffic`, mỗi track giữ tối đa 8 ứng viên. Mỗi ứng viên lưu hai dãy `deque(maxlen=8)` cho trung bình trượt `avg_conf_mean`, `avg_conf_min`. Tổng trọng số và số phiếu tích lũy riêng. Phiếu độc lập cách phiếu gần nhất của track ít nhất 0,10 s. Cổng chất lượng yêu cầu độ nét từ 35, độ tin cậy trung bình từ 0,50 và ít nhất 6 ký tự trước khi xét mẫu biển.
- Ba nhánh khóa của `PlateVoteAggregator` dùng các giá trị mặc định dưới đây. Ngưỡng được đọc từ `configs/config.yaml` được phân biệt với điều kiện hằng được viết trực tiếp trong `voting.py`:
  1. `standard_ready`: `lock_min_votes = 3`, `lock_avg_mean_thresh = 0.85`, `lock_avg_min_thresh = 0.70`, `lock_margin_ratio = 1.5`.
  2. `strong_moto_ready`: với `motorcycle`, `motorcycle_lock_min_votes = 2`; mỗi phiếu mạnh phải là chuỗi đọc nguyên bản, có `conf_mean >= 0.90` và `conf_min >= 0.80`. Hai ngưỡng chất lượng phiếu `0.90`/`0.80` là điều kiện cố định trong `voting.py`, không có khóa tương ứng trong YAML; biên ứng viên dùng `lock_margin_ratio = 1.5`.
  3. `consensus_ready`: `consensus_min_votes = 8`, `consensus_avg_mean_thresh = 0.78`, `consensus_avg_min_thresh = 0.55`, `consensus_margin_ratio = 1.8`.
- `VoteStatus.provisional_ready` là trạng thái lưu ảnh dự phòng, không phải nhánh khóa. Khi chưa khóa, ứng viên đầu cần ít nhất 1 phiếu, `provisional_conf_mean_thresh = 0.88`, `provisional_conf_min_thresh = 0.75`, `provisional_sharpness_thresh = 50`, biên `lock_margin_ratio = 1.5` và chưa bị track khác khóa. `provisional_score` được tính trong `voting.py`, không phải tham số YAML: `0.40×avg_conf_mean + 0.30×avg_conf_min + 0.30×min(best_sharpness/100, 1)`.
- Trong Web Demo `traffic`, `CaptureHistory._pending_by_track` giữ crop tốt nhất của track đang có ứng viên dự phòng. Khi track rời danh sách đang hiển thị ít nhất `exit_grace_sec = 0.6 s`, `_enqueue_pending_capture` lưu bản ghi/crop nếu biển chưa được lưu bởi track khác. Lịch sử khử trùng lặp chuỗi biển trong 8 giây. Khi khởi tạo, `CaptureHistory` dọn JPEG mồ côi có tên theo mẫu capture ID của phiên cũ trong `runs/demo_captures/`; không xóa tệp khác mẫu.
- Các bộ đếm khóa và flush trên clip không có nhãn track là **operational telemetry**; không được diễn giải thành precision/recall ALPR.

| Hợp đồng dữ liệu | Trường liên quan |
| :--- | :--- |
| `VoteStatus` | `plate_text`, `is_locked`, `just_locked`, `votes`, `vote_score`, `plate_layout`, `accepted`, `rejected_reason`, `raw_text`, `provisional_ready`, `provisional_score` |
| `TrackResult` | `track_id`, `in_zone`, `vehicle_box_xyxy`, `is_coasting`, `time_since_update_sec`, `vehicle_class`, `class_conf`, `plate_expected`, `plate_text`, `plate_display`, `is_locked`, `votes`, `vote_score`, `plate_layout`, `plate_box_xyxy`, `plate_box_is_estimated`, `raw_text`, `observed_plate_box_xyxy`, `snapshot_score`, `provisional_ready`, `provisional_score` |
| `DemoVehicleRecord` | `track_id`, `vehicle_class`, `class_conf`, `plate_expected`, `plate_text`, `raw_text`, `plate_display`, `plate_layout`, `is_locked`, `votes`, `vote_score`, `vehicle_box_xyxy`, `plate_box_xyxy`, `observed_plate_box_xyxy`, `snapshot_score`, `provisional_ready`, `provisional_score`, `vehicle_crop_bgr`, `plate_crop_bgr` |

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
| `m3_ocr` | `ppocr` | `plate_rec_ppocrv5.onnx` | `(B, 3, 48, 224)` | Có | `(B, 28, 32)` — 31 ký tự + blank, yêu cầu T ≥ 21 | `traffic`, `traffic_fullframe` |

**Bảng B — 2 Mô hình Mở rộng So sánh:**

| Module | `arch` | Tệp mặc định | Đầu vào `(N, C, H, W)` | Batch động | Đầu ra | Chế độ nạp |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `m1_vehicle` | `dfine` | `vehicle_dfine_n.onnx` | `(1, 3, 640, 640)` | Không | `logits: (1, 300, 4)` & `boxes: (1, 300, 4)` | `traffic` |
| `m3_ocr` | `lprnet` | `plate_rec_lprnet.onnx` | `(B, 3, 24, 94)` | Có | `(B, 18, 32)` — 31 ký tự + blank, yêu cầu T ≥ 18 | `traffic`, `traffic_fullframe` |

- Bộ nạp (`backend.py`) kiểm tra `module`, `arch`, `input_hw`, `class_names`/`charset` và hình dạng tensor; bắt buộc `m1_vehicle` có đúng 4 lớp `["car", "motorcycle", "truck", "bus"]`.

---

## 3. Chi tiết Kỹ thuật từng Module

### 3.1. Module 1 — Phát hiện & Phân loại Phương tiện (4 lớp)

- **4 lớp xe:** `0: car`, `1: motorcycle`, `2: truck`, `3: bus`.
- **YOLO11n** dùng `vehicle_yolo11n.onnx`. Huấn luyện ở 640 × 640, suy luận với letterbox 384 × 640 (H × W), RGB chia 255. Video dùng sàn 0,08, ngưỡng mở track 0,35, NMS theo lớp 0,50 và `max_det = 60`.
- **D-FINE-N v1** dùng `vehicle_dfine_n.onnx` từ `runs/train/m1_vehicle_dfine_n/weights/best/` (epoch 19). Ảnh RGB đệm 114, chia 255. Graph opset 17 nhận `images` FP32 (1, 3, 640, 640), xuất `logits` và `boxes` chuẩn hóa `(cx, cy, w, h)` đã kẹp về [0, 1]. Mỗi truy vấn chọn lớp có sigmoid cao nhất. Graph không chứa NMS. Trong `traffic`, ứng dụng dùng NMS không phân biệt lớp 0,65, `max_det = 40`. Sàn duy trì theo lớp là 0,22 cho xe con và xe máy, 0,50 cho xe tải và xe buýt. Ngưỡng mở mặc định tương ứng là 0,38 / 0,35 / 0,70 / 0,70. `eval_models` ở sàn 0,001 đo detector độc lập, không áp chính sách tracker.
- **Hậu xử lý & Ổn định:** Chiếu tọa độ về khung gốc $\rightarrow$ lọc `ignore_polygons` $\rightarrow$ lọc hình học ($w \ge 0.022W$, $h \ge 0.045H$, diện tích $\le 0.80WH$, tỉ lệ $h/w$) $\rightarrow$ `ClassStabilizer` ($\lambda = 0.8$, ngưỡng đổi lớp $1.3\times$).

### 3.2. Tracking & Gom lô (cho chế độ `traffic` Cascade)

- **Theo dõi xe** dùng Kalman 8D, ghép hai vòng theo ByteTrack, BIoU, hướng chuyển động và phạt khác lớp. YAML đặt `high_thresh = 0.22`, `low_thresh = 0.08`. Khi chạy video, ngưỡng cao lấy tối đa giữa sàn mở M1 và cấu hình tracker, sau đó áp các ngưỡng riêng nếu có. `min_hits = 2`, `max_lost_sec = 1.0`, `max_coast_sec = 0.85`.
- **BatchDispatcher:** Lọc xe trong `capture_polygon`, chưa khóa biển, `plate_expected` theo `view_mode`, chọn tối đa `max_plate_batch` xe có $S_{\text{prio}} = 0.60(y_2/H) + 0.40\sqrt{wh/(WH)}$ cao nhất, cắt ROI đệm `pad_ratio = 0.12`. Khi không tìm được biển trong 10 lượt liên tiếp, bộ điều phối tạm dừng 1 giây. Một lần tìm thấy biển có thể đặt lại bộ đếm dù OCR chưa đủ điều kiện bỏ phiếu.

### 3.3. Module 2 — Định vị Biển số (2 lớp: `plate_1line`, `plate_2line`)

- **Đầu vào:** Batch `(B, 3, 384, 384)` (letterbox đệm 114, RGB, chia 255.0).
- **Chế độ `traffic`** dùng `score_thresh = 0.40`, `nms_iou = 0.50`, `top_k = 3` trên mỗi vùng xe. Chọn một biển điểm cao nhất có tâm trong khung xe đã kẹp biên. Giữa các xe cùng thời điểm, ưu tiên phát hiện điểm cao hơn khi IoU biển từ 0,50.
- **Ở chế độ `traffic_fullframe`:** Mỗi ROI là 1 ô lưới của khung hình (`top_k = 5`, `score >= 0.35`), chiếu tọa độ về khung gốc, khử trùng lặp giữa các ô lưới chồng lấn bằng Global NMS (`IoU >= 0.40`) rồi gửi các crop biển đủ nét đến M3.
- **Cắt biển & Độ nét:** Cắt từ ảnh gốc với đệm `0.08` mỗi cạnh ($h \ge 8, w \ge 16$), tính độ nét Laplacian chuẩn hóa chiều cao 48px.

### 3.4. Module 3 — Đọc Ký tự (CTC), Hiệu chỉnh Vị trí OCR & Bỏ phiếu

- **Bộ ký tự thống nhất:** 31 ký tự `"0123456789ABCDEFGHKLMNPRSTUVXYZ"` (`blank = 0`).
- **Tiền xử lý** trong `unwrap.py` dùng BGR, chuẩn hóa về [−1, 1]. Biển một dòng được làm tròn chiều rộng theo tỷ lệ và đệm phải bằng 0 sau chuẩn hóa ở PP-OCRv5. LPRNet co giãn trực tiếp. Biển hai dòng được chỉnh nghiêng nếu phù hợp, tách theo cực tiểu năng lượng Sobel-X trong khoảng 40–62% chiều cao, mở rộng mỗi phía 2 px rồi ghép ngang. PP-OCRv5 dùng 48 × 224 với dải xám 114 rộng 10 px. LPRNet dùng 24 × 94 không khe.
- **Hiệu chỉnh nhầm lẫn ký tự OCR theo vị trí biển Việt Nam (`rules.py`):**
  - Trước bước khớp regex `T1`/`T2`, nếu chuỗi chuẩn hóa chưa khớp mẫu hợp lệ (ví dụ M3 đọc chữ `S` thành số `5` trong `505189780` hoặc số `0` thành `D`), thực hiện hiệu chỉnh có kiểm soát theo vị trí cấu trúc biển VN (độ dài 7–9 ký tự):
    - **2 ký tự đầu (mã tỉnh):** ép ký tự dễ nhầm sang chữ số (`S -> 5`, `B -> 8`, `D/O -> 0`, `Z -> 2`, `I/L -> 1`, `G -> 6`).
    - **Ký tự thứ 3 (sê-ri chữ cái):** ép chữ số dễ nhầm sang chữ cái hợp lệ (`5 -> S`, `0 -> D`, `8 -> B`, `2 -> Z`, `6 -> G`, `1 -> L`).
    - **4–5 ký tự cuối (số thứ tự):** ép chữ cái dễ nhầm sang chữ số.
  - Nếu chuỗi sau hiệu chỉnh khớp regex `T1`/`T2` và mã tỉnh hợp lệ, chấp nhận ứng viên và nhân trọng số phiếu với `ocr_confusion_correction.mult = 0.75` (để chuỗi đọc đúng nguyên bản không qua hiệu chỉnh luôn được ưu tiên cao hơn).
- **Luật biển số VN & Bỏ phiếu (`rules.py`, `voting.py`):**
  - Chặn biển ngoại giao/nước ngoài (`NG`, `NN`, `CV`, `QT` $\rightarrow$ `unsupported_format`).
  - Khớp mẫu `T1` (`^[1-9][0-9]L{1,2}[0-9]{4,5}$`) và `T2` (`^[1-9][0-9](?:L|MD)[0-9][0-9]{4,5}$`).
  - Bỏ phiếu trên cửa sổ tin cậy trượt 8 phần tử, với ba nhánh `standard_ready`, `strong_moto_ready`, `consensus_ready` và các ngưỡng mặc định chi tiết ở mục 1.2. Track chỉ khóa nếu chuỗi biển chưa thuộc track đã khóa khác.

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

- **Đánh giá từng mô hình với `scripts/eval/eval_models.py`.** Với YOLO, `--profile coco --conf 0.001` dùng NMS theo lớp 0,70, tối đa 300 hộp, bỏ lọc hình học và gộp khung. Bộ đo tính AP nội suy 101 điểm của dự án. P và R tính gộp ở chính sàn điểm đã chọn. `--profile runtime` dùng bộ giải mã triển khai với sàn `--conf` do người đo đặt, gồm NMS 0,50 và giới hạn 60 hộp M1 hoặc 3 hộp M2. Khi bỏ qua `--profile`, YOLO dùng cấu hình đo AP ở sàn ≤ 0,001 và cấu hình vận hành ở sàn cao hơn. D-FINE dùng bộ giải mã riêng. Các cờ đánh giá không thay đổi Web Demo.
- **Bố cục OCR.** Nhãn bố cục trong manifest được ưu tiên. Nếu thiếu nhãn, `--layout-fallback aspect` suy hai dòng khi rộng/cao < 2,2, còn `--layout-fallback single` giả định một dòng. Cả hai đều ghi kết quả trước và sau luật. Hai danh sách đánh giá hiện có chỉ chứa ảnh 48 × 224 nên không thể khôi phục bố cục ban đầu bằng tỷ lệ này.
- **`scripts/eval/eval_e2e_video.py`:** Đánh giá mức track trên video theo **2 chiều thực nghiệm**:
  1. **So sánh kiến trúc mô hình:** `YOLO11n+PP-OCRv5` vs `D-FINE-N+PP-OCRv5` vs `YOLO11n+LPRNet` vs `D-FINE-N+LPRNet`.
  2. **So sánh kiến trúc luồng phát hiện biển:** `traffic` (Cascade `M1 -> M2`) vs `traffic_fullframe` (Tiled `Full-Frame M2 + M3`) trên cả nhóm video **giao thông thông thoáng** lẫn **giao thông ùn tắc/góc cao**, đo `plate_lock_accuracy`, `motorcycle_lock_recall`, `false_lock_rate`, `time_to_lock` (p50/p95).
- **`scripts/eval/benchmark_pipeline.py`:** Benchmark pipeline đơn clip, thống kê latency và stage.
- **`scripts/eval/benchmark_multiclip.py`:** Benchmark CUDA đa clip cho bốn cấu hình `traffic` và hai cấu hình `traffic_fullframe`; lưu JSON ở `report/benchmarks/` và bảng CSV ở `report/tables/`. Mặc định dùng 10 frame warmup và 150 frame đo/ca, kiểm tra GPU RTX 4060 và không chấp nhận CPU fallback. Phân loại mật độ clip là nhận xét định tính, không phải nhãn ground truth.
- **`scripts/report/generate_report_figures.py`:** Tạo biểu đồ và bảng từ metric/benchmark đã lưu; không tự đổi số liệu validation thành test.

Đầu ra đánh giá tập trung trong `report/`: `metrics/` lưu phép đo từng mô hình, `pipeline/` lưu kết quả theo video, `benchmarks/` lưu phép đo thời gian/telemetry, `tables/` lưu CSV, `figures/` lưu hình và `project/` chứa báo cáo LaTeX/PDF. Cài đặt inference/Web Demo dùng `requirements.txt`; huấn luyện và export dùng môi trường tách riêng theo `requirements-train.txt` (các backend CUDA của PyTorch và Paddle có thể cần môi trường độc lập). Cấu trúc script được nhóm theo `scripts/{data,train,export,eval,report}/`; lệnh chính nằm trong `README.md` ở gốc repo.

### 5.2. Kiểm thử tự động (`pytest`)

Giữ nguyên quy tắc cách ly thư viện training qua AST (`src/edge_alpr/` không import `torch`, `ultralytics`, `paddle`, `onnx`, `matplotlib`). Bổ sung unit test cho `traffic_fullframe` (tiling, global NMS, ghép theo vận tốc, làm mượt box biển và chặn hộp ma, `FullFramePlateTracker`) và hiệu chỉnh OCR theo vị trí biển VN.
