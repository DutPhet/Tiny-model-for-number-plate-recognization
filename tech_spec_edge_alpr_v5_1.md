# Đặc tả Kỹ thuật: Hệ thống Nhận diện Giao thông ANPR & Phát hiện/Đối chiếu Khuôn mặt ở Biên (BTL Edition)

| Mục | Giá trị |
| :--- | :--- |
| Phiên bản | **5.1 (BTL Edition — Nền tảng v5.0 + Mở rộng So sánh D-FINE & LPRNet, M1 4 lớp, bỏ M5, M4 chụp & đối chiếu mặt)** |
| Chế độ vận hành | Hai chế độ chạy độc lập từ chung một nền tảng ONNX Runtime:<br>- **`traffic` (Camera giao thông trên cao):** **M1** phát hiện & phân loại 4 loại xe (`car`, `motorcycle`, `truck`, `bus`); **M2** định vị biển số theo lô ROI; **M3** đọc ký tự biển số VN.<br>- **`security` (Camera an ninh):** **M4** phát hiện & theo dõi khuôn mặt độc lập trên toàn khung/vùng giám sát để **chụp cắt ảnh mặt** và **tùy chọn đối chiếu** với thư mục ảnh mẫu. |
| Kiến trúc chạy | Đường ống bất đồng bộ đa lô (batched) dùng **ONNX Runtime** (tự động nhận GPU CUDA nếu có, không thì chạy CPU), không phụ thuộc `torch`/`paddle`/`ultralytics` lúc suy luận. |
| Mô hình mặc định & So sánh | **Mặc định (v5.0):** `YOLO11n` (M1, M2, M4), `PP-OCRv5` (M3).<br>**Mở rộng so sánh (hoán đổi qua `.meta.json` & config/CLI):** `D-FINE-N` cho M1 (so sánh Transformer/DETR vs CNN) và `LPRNet` cho M3 (so sánh CNN siêu nhẹ vs PP-OCRv5).<br>**Riêng nhánh Khuôn mặt (không cần tự train):** M4 dùng thẳng `YOLO11n-face` pretrained trên WIDER FACE; nhánh đối chiếu tùy chọn dùng `MobileFaceNet` (`w600k_mbf.onnx`) pretrained của InsightFace. |
| Phạm vi | Dự án Bài tập lớn (BTL): tối ưu độ chính xác, xử lý đồng thời nhiều xe trong làn đông, kiến trúc mô-đun sạch, có bộ công cụ đánh giá & so sánh thực nghiệm đầy đủ. **Không** xử lý vi phạm giao thông. |

### Quy ước hệ tọa độ & ký hiệu

* **Hệ tọa độ:** pixel ảnh gốc, gốc ở góc trên-trái, `x` sang phải, `y` xuống dưới; box `xyxy` kiểu `float`. Kích thước ảnh luôn ghi theo thứ tự **(H, W)**.
* **4 Module ONNX chính + 1 Module đối chiếu tùy chọn:** M1 (xe — `YOLO11n` mặc định | `D-FINE-N` so sánh), M2 (biển số — `YOLO11n`), M3 (OCR — `PP-OCRv5` mặc định | `LPRNet` so sánh), M4 (phát hiện khuôn mặt — `YOLO11n-face` pretrained, chỉ nạp ở chế độ `security`), và tùy chọn `MobileFaceNet` (`w600k_mbf.onnx` pretrained) để đối chiếu khuôn mặt với ảnh mẫu.

---

## 1. Kiến trúc Hệ thống & Hai Chế độ Thực thi

### 1.1. Chế độ Giao thông (`--mode traffic`)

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
              -> Batch M3 (mặc định PP-OCRv5: B_p x 3 x 48 x 224 | so sánh LPRNet: B_p x 3 x 24 x 94) -> Luật VN
```

- **Hai độ phân giải:** M1 chạy trên ảnh thu nhỏ theo cấu hình mô hình; toàn bộ ROI cho M2 luôn cắt từ khung gốc để giữ trọn độ nét biển số và gắn biển chính xác 1-1 với `track_id` của từng xe.
- **Hàng đợi Worker (Latest-Wins):**
  - Nếu cùng `track_id` đã có job chờ trong hàng đợi: ghi đè dữ liệu khung mới nhất.
  - Không áp trần cứng `K=2`. Khi làn đông vượt quá `max_plate_batch`, chỉ giữ `max_plate_batch` xe có điểm ưu tiên $S_{\text{prio}}$ cao nhất (ưu tiên xe gần mép thoát vùng bắt để không lỡ biển).
- **Dấu thời gian $t$:** Video tệp lấy `frame_idx / fps`; camera/RTSP lấy đồng hồ đơn điệu (`time.monotonic()`). Bước $\Delta t$ cho Kalman kẹp trong $[0.001,\ 0.5]\text{ s}$.
- **Chế độ ảnh đơn:** Chạy đồng bộ không dùng thread nền với `min_hits = 1`, `lock_min_votes = 1` (chỉ hiển thị trạng thái đang đọc/màu hổ phách).

### 1.2. Chế độ An ninh Khuôn mặt (`--mode security`)

```text
Khung gốc (H, W)
  └─► [Security Pipeline — chạy trực tiếp mọi khung, không nạp M1/M2/M3]
        1. M4 (YOLO11n-face pretrained, letterbox 640x384, batch=1): phát hiện khuôn mặt toàn khung
        2. Lọc vùng giám sát (security.monitor_polygon / ignore_polygons nếu cấu hình)
        3. Bộ bám & làm mượt mặt ngắn hạn (IoU matching + TTL=0.25s chống nhấp nháy)
        4. Cắt ảnh khuôn mặt từ khung gốc (phục vụ hiển thị / chụp lưu trên Demo)
        5. [Tùy chọn đối chiếu] Trích xuất embedding 512D (MobileFaceNet ONNX) -> So khớp cosine với ảnh mẫu
        6. Vẽ khung/nhãn (Face ID hoặc tên khớp) + HUD + Ghi JSONL
```

- Hoạt động hoàn toàn độc lập với giao thông: phát hiện cả người đi bộ, người ra vào cổng, người trên phương tiện mà không cần bám theo box xe.
- Không áp dụng làm mờ khuôn mặt; ưu tiên giữ nguyên ảnh cắt khuôn mặt sắc nét để quan sát, chụp lưu hoặc đối chiếu.

### 1.3. Cơ chế Hoán đổi Mô hình So sánh (Metadata-Driven, Tương thích ngược)

- Toàn bộ pipeline phía sau M1 (`zones`, `tracker`, `stabilizer`, `dispatcher`) và phía sau M3 (`rules`, `voting`, `visualize`) **không phụ thuộc kiến trúc mô hình**.
- Việc chuyển đổi giữa `YOLO11n` $\leftrightarrow$ `D-FINE-N` (ở M1) và `PP-OCRv5` $\leftrightarrow$ `LPRNet` (ở M3) được quyết định hoàn toàn bằng đường dẫn trọng số trong `config.yaml` (hoặc cờ CLI `--m1-model`, `--m3-model`) kết hợp metadata trong tệp `.meta.json` đi kèm.
- Giữ nguyên 4 tổ hợp chạy thực nghiệm từ cùng một mã nguồn runtime:
  1. `YOLO11n + PP-OCRv5` *(mặc định v5.0)*
  2. `D-FINE-N + PP-OCRv5` *(so sánh Detector M1)*
  3. `YOLO11n + LPRNet` *(so sánh OCR M3)*
  4. `D-FINE-N + LPRNet` *(tổ hợp thay thế đầy đủ)*

---

## 2. Cấu hình & Hợp đồng Mô hình

### 2.1. Tệp cấu hình (2 tệp YAML)

- `configs/config.yaml`: Chứa `app.mode` (`traffic` | `security`), `camera.view_mode` (`front` | `rear`), `camera.capture_polygon`, `camera.ignore_polygons`, `security.monitor_polygon`, `privacy.blur_plates`, tham số M1–M4 (hỗ trợ trường tùy chọn `arch: auto | yolo | dfine` cho M1 và `arch: auto | ppocr | lprnet` cho M3 — mặc định `auto` đọc từ `.meta.json`), `tracker`, `dispatcher.max_plate_batch`, `voting`, `display`.
- `configs/plate_rules.yaml`: Biểu thức luật biển số VN, danh sách mã tỉnh và quy tắc định dạng hiển thị.

### 2.2. Hợp đồng Mô hình ONNX (`.onnx` + `.meta.json`)

Mỗi tệp `.onnx` đi kèm 1 tệp sidecar `.meta.json` và metadata nhúng trong graph ONNX:

**Bảng A — 4 Module Mặc định (M1 4 lớp, bỏ M5):**

| Module | `arch` | Tệp mặc định | Đầu vào `(N, C, H, W)` | Batch động | Đầu ra | Chế độ nạp |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `m1_vehicle` | `yolo` | `vehicle_yolo11n.onnx` | `(1, 3, 384, 640)` | Không | `(1, 8, 5040)` — 4 lớp xe | `traffic` |
| `m2_plate` | `yolo` | `plate_yolo11n.onnx` | `(B, 3, 384, 384)` | Có | `(B, 6, 3024)` — 2 lớp biển | `traffic` |
| `m3_ocr` | `ppocr` | `plate_rec_ppocrv5.onnx` | `(B, 3, 48, 224)` | Có | `(B, T>=21, 32)` — 31 ký tự + blank | `traffic` |
| `m4_face` | `yolo` | `face_yolo11n.onnx` | `(1, 3, 384, 640)` | Không | `(1, 5, 5040)` — 1 lớp face | `security` |

**Bảng B — 2 Mô hình Mở rộng So sánh & 1 Mô hình Đối chiếu Mặt Tùy chọn:**

| Module | `arch` | Tệp mặc định | Đầu vào `(N, C, H, W)` | Batch động | Đầu ra | Chế độ nạp |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `m1_vehicle` | `dfine` | `vehicle_dfine_n.onnx` | `(1, 3, 640, 640)` | Không | `logits: (1, 300, 4)` & `boxes: (1, 300, 4)` (`cxcywh` chuẩn hóa `[0, 1]`) | `traffic` |
| `m3_ocr` | `lprnet` | `plate_rec_lprnet.onnx` | `(B, 3, 24, 94)` | Có | `(B, T>=18, 32)` — 31 ký tự + blank (đã chuyển vị từ `(B, 32, T)`) | `traffic` |
| `face_embed` *(tùy chọn)* | `mobilefacenet` | `w600k_mbf.onnx` | `(B, 3, 112, 112)` | Có / 1 | `(B, 512)` — vector đặc trưng khuôn mặt | `security` *(khi bật đối chiếu)* |

- **Tương thích ngược `.meta.json`:** Nếu tệp `.meta.json` cũ (v5.0) chưa khai báo trường `arch`, `preprocess` hoặc `postprocess`, `backend.py` tự động suy diễn giá trị mặc định (`m1/m2/m4` $\rightarrow$ `yolo`, `m3` $\rightarrow$ `ppocr`; `blank_idx = 0`; `min_timesteps = 21` cho `ppocr` và `18` cho `lprnet`). Tuy nhiên, đối với `m1_vehicle`, bộ nạp **bắt buộc** kiểm tra danh sách `class_names` phải khớp đúng 4 lớp `["car", "motorcycle", "truck", "bus"]` (từ chối model 6 lớp cũ).
- Bộ nạp (`backend.py`) kiểm tra `module`, `arch`, `input_hw`, `class_names`/`charset` và hình dạng tensor (chấp nhận trục ký hiệu động khi xuất Ultralytics/Paddle2ONNX/PyTorch, vẫn chặn chặt kích thước tensor thực ở hàm `run()`).

---

## 3. Chi tiết Kỹ thuật từng Module

### 3.1. Module 1 — Phát hiện & Phân loại Phương tiện (4 lớp)

- **4 lớp xe (thứ tự cố định cho cả `YOLO11n` và `D-FINE-N`):** `0: car`, `1: motorcycle`, `2: truck`, `3: bus` (loại bỏ hoàn toàn `bicycle`, `van_pickup`, `three_wheeler` và rơ-moóc).
  - `motorcycle` bao gồm cả người lái (và người ngồi sau nếu có).

#### 3.1.1. Kiến trúc mặc định: `YOLO11n` (`arch: yolo`)
- **Đầu vào:** Letterbox `(384, 640)`, đệm 114, RGB, chia 255.0. Batch $= 1$.
- **Giải mã:** Lọc điểm `score >= 0.25`, NMS không phân biệt lớp (`iou = 0.60`, `max_det = 60`) tránh một xe sinh hai hộp khác nhãn (ví dụ `car`/`truck` hoặc `truck`/`bus`).

#### 3.1.2. Kiến trúc so sánh: `D-FINE-N` (`arch: dfine`)
- **Mô hình:** `D-FINE-N` (pretrained COCO, fine-tune 4 lớp VN), dự đoán tập hợp kiểu DETR với 300 object queries.
- **Đầu vào:** Letterbox `(640, 640)` (giữ nguyên tỉ lệ ảnh theo độ phân giải native của trọng số pretrained), đệm 114, RGB, chia 255.0 (hoặc theo trường `preprocess` trong `.meta.json`). Batch $= 1$.
- **Đầu ra ONNX (xuất trực tiếp 2 tensor chuẩn hóa, 1 đầu vào duy nhất):**
  - `logits`: `(1, 300, 4)` — áp $\sigma(\text{logits})$ ở FP32 để lấy xác suất từng lớp; chọn lớp có điểm cao nhất cho mỗi query.
  - `boxes`: `(1, 300, 4)` — định dạng $(c_x, c_y, w, h)$ chuẩn hóa $[0, 1]$ trên không gian ảnh letterbox `(640, 640)`, quy đổi sang `xyxy` pixel của ảnh letterbox.
- **Giải mã (NMS-free):** Lọc `score >= 0.25`, chọn tối đa `max_det = 60` query điểm cao nhất (**không chạy NMS** mặc định, giữ đúng đặc trưng của họ DETR; có thể bật NMS phụ bảo vệ qua cờ `use_nms` trong `.meta.json` nếu cần).

#### 3.1.3. Hậu xử lý & Ổn định chung (áp dụng giống hệt cho cả `YOLO11n` và `D-FINE-N`)
1. Chiếu tọa độ `xyxy` từ không gian letterbox về khung gốc, kẹp trong `[0, W]`, `[0, H]`.
2. **Vùng loại trừ (`ignore_polygons`):** Loại phát hiện có tâm box nằm trong đa giác loại trừ.
3. **Bộ lọc hình học:** Loại nếu $w < 0.022W$, $h < 0.045H$, diện tích $> 0.80WH$, hoặc tỉ lệ $h/w$ vượt ngưỡng (`motorcycle`: 2.6, các lớp ô tô `car`/`truck`/`bus`: 1.6).
4. **Ổn định loại xe (`ClassStabilizer`):** Mỗi track giữ vector $\mathbf{q} \in \mathbb{R}^4$. Với mỗi phát hiện mới (fresh):

$$\mathbf{q} \leftarrow 0.8\,\mathbf{q} + 0.2 \cdot \text{score} \cdot \sqrt{A_{\text{rel}}} \cdot \mathbf{e}_{\text{cls}}$$

Chỉ đổi nhãn hiển thị khi $\max_c q_c \ge 1.3 \cdot q_{\text{hiện tại}}$.

### 3.2. Tracking Đa đối tượng & Bộ Gom lô (`BatchDispatcher`)

- **Kalman 8 chiều (float64):** $\mathbf{x} = [c_x, c_y, w, h, v_x, v_y, v_w, v_h]^T$ tính theo giây $\Delta t$ (`dt_ref = 1/30s`, `sigma_pos = 1/20`, `sigma_vel = 1/160`). Khử rung xe dừng đèn đỏ: nếu $|v_x|, |v_y| < 0.00625W$ thì gán bằng 0.

**ByteTrack 2 vòng + BIoU + Phạt lớp:**

- **Lọc đầu vào:** bỏ box diện tích $< 0.0020\,WH$.
- **Nhóm cao** (`score >= 0.50`) ghép với mọi track bằng thuật toán Hungary:

$$S_1 = \max\big(\text{BIoU}_{\text{KF}}(0.18),\ 0.88\,\text{BIoU}_{\text{obs}}(0.207)\big) + 0.15\cos\theta_{\text{OCM}} + P_{\text{geom}} + P_{\text{cls}}$$

Chấp nhận khi $\text{base} \ge 0.15$ và $S_1 \ge 0.25$.

- **Phạt lớp** $P_{\text{cls}}$ (cho 4 lớp):
  - `0.00`: cùng lớp.
  - `-0.05`: `truck` $\leftrightarrow$ `bus`.
  - `-0.10`: `car` $\leftrightarrow$ `truck`, `car` $\leftrightarrow$ `bus`.
  - `-0.60`: mọi cặp giữa `motorcycle` và nhóm ô tô (`car`, `truck`, `bus`) để chống xe máy cướp ID ô tô, xe tải, xe buýt.
- **Vòng 2:** track đã xác nhận chưa khớp ghép với nhóm thấp (`0.25 <= score < 0.50`) theo $S_2 = \text{BIoU}_{\text{KF}}(0.144) + P_{\text{geom}} + P_{\text{cls}} \ge 0.25$.
- **Vòng đời:** Xác nhận khi `hits >= 3` (track chưa xác nhận mất khớp 1 khung hủy ngay). Track đã xác nhận hủy khi mất dấu $> 1.0\text{ s}$; ngừng vẽ khi coast $> 0.85\text{ s}$.

**Bộ gom lô thông minh (`dispatcher.py` — thay thế Top-K=2):**

- **Điều kiện chung:** Track đã xác nhận + điểm giữa cạnh đáy nằm trong `capture_polygon` + fresh ở khung hiện tại + không đang được worker thực thi.
- **Chính sách kỳ vọng biển số (`plate_expected`):**
  - `car`, `truck`, `bus`: luôn bật tác vụ plate ở cả hai góc nhìn `front` và `rear`.
  - `motorcycle`: tắt tác vụ plate khi `camera.view_mode == "front"` (vì xe máy Việt Nam chỉ gắn biển sau); bật khi `view_mode == "rear"`.
- **Lô Biển số (plate):** Lọc các xe có `plate_expected == True`, chưa khóa biển (`is_locked == False`), không trong thời gian nghỉ (`cooldown = 1.0s` sau 10 lần lỡ). Điểm ưu tiên $S_{\text{prio}} = 0.60(y_2/H) + 0.40\sqrt{wh/(WH)}$. Chọn tối đa `max_plate_batch` xe (mặc định 8 trên CUDA, 4 trên CPU; cấu hình được 1..16).
- **Cắt ROI:** Mở rộng box xe thêm `pad_ratio = 0.08` mỗi cạnh, kẹp trong khung, cắt từ `frame_full`.

### 3.3. Module 2 — Định vị Biển số theo Lô ROI (YOLO11n, 2 lớp)

- **2 lớp:** `plate_1line`, `plate_2line`.
- **Quyết định thiết kế (không dùng 4-point warp):** Sử dụng phát hiện bounding box 2 lớp chuẩn thay cho 4-point keypoint warp để tương thích 100% với tập dữ liệu YOLO bbox chuẩn, tránh lỗi đảo thứ tự đỉnh khi gán nhãn và tận dụng khả năng chống nghiêng sẵn có của bộ OCR kết hợp bầu chọn đa khung.
- **Đầu vào:** Gom toàn bộ B ảnh ROI xe của lô vào 1 tensor duy nhất `(B, 3, 384, 384)` (letterbox đệm 114, RGB, chia 255.0), suy luận 1 lần trên M2.
- **Giải mã & gắn 1-1 vào xe:** `score >= 0.40`, NMS 0.50, giữ `top_k = 1` biển cao điểm nhất cho từng ROI $i$ $\rightarrow$ gắn trực tiếp vào `track_id[i]`. Tâm biển PHẢI nằm trong `vehicle_box_xyxy` của job tương ứng.
- **Chiếu tọa độ (`plate_box_rel`):** Lưu tọa độ biển tương đối theo `vehicle_box_xyxy` tại `ts` (không clamp `[0, 1]`), chiếu lên box xe hiện tại khi áp về vòng chính rồi mới kẹp trong khung. Nếu hai track khác nhau có box biển đo trực tiếp trùng $\text{IoU} \ge 0.50$, giữ box có điểm phát hiện cao hơn.
- **Cắt biển & Độ nét:** Cắt từ ROI gốc với đệm 0.04 mỗi cạnh (tối thiểu $h \ge 8, w \ge 16$). Chuẩn hóa chiều cao 48px, tính $\text{sharpness} = \operatorname{Var}(\nabla^2 I_{\text{gray},48})$.

### 3.4. Module 3 — Đọc Ký tự theo Lô (CTC) & Bỏ phiếu Khóa sớm

- **Bộ ký tự thống nhất (cho cả `PP-OCRv5` và `LPRNet`):** 31 ký tự `"0123456789ABCDEFGHKLMNPRSTUVXYZ"` (`blank = 0`, loại I, J, O, Q, W; chuẩn hóa Đ $\rightarrow$ D; tổng 32 lớp đầu ra CTC).
- **Tiền xử lý theo layout (`unwrap.py`, tham số hóa `target_hw = (H_t, W_t)`):**
  - `plate_1line`:
    - Với `PP-OCRv5` (`target_hw = (48, 224)`): Resize giữ tỉ lệ về chiều cao 48, rộng $\le 224$, đệm phải bằng 0 sau chuẩn hóa.
    - Với `LPRNet` (`target_hw = (24, 94)`): Resize về `(24, 94)` (`INTER_CUBIC` / `INTER_AREA`, cấu hình trong `.meta.json`: giữ tỉ lệ + pad hoặc resize trực tiếp đồng nhất train–serve).
  - `plate_2line`: Tìm hàng $y_{\text{split}} \in [0.40h, 0.62h]$ có trung bình đạo hàm ngang Sobel-X nhỏ nhất; cắt nửa trên `[0 : y_split+2]` và nửa dưới `[y_split-2 : h]`, resize mỗi nửa về `(H_t, W_t // 2)` (`INTER_CUBIC`) rồi ghép ngang thành `(H_t, W_t)` — tức `(48, 112) + (48, 112) -> (48, 224)` cho `PP-OCRv5`, và `(24, 47) + (24, 47) -> (24, 94)` cho `LPRNet`.

#### 3.4.1. Kiến trúc mặc định: `PP-OCRv5` (`arch: ppocr`)
- **Mô hình:** `latin_PP-OCRv5_mobile_rec` fine-tune trên dữ liệu biển số VN, nhánh CTC.
- **Đầu vào:** `(B_p, 3, 48, 224)`, chuẩn hóa theo `PP-OCRv5` (`(x / 255.0 - 0.5) / 0.5`).
- **Đầu ra:** `(B_p, T>=21, 32)`.

#### 3.4.2. Kiến trúc so sánh: `LPRNet` (`arch: lprnet`)
- **Mô hình:** `LPRNet` (CNN nhẹ dùng khối `small_basic_block` + ngữ cảnh toàn cục), nạp trọng số pretrained có sẵn (giữ nguyên backbone, thay lớp phân loại cuối về `num_classes = 32` với `blank = 0`) và fine-tune trên đúng tập ảnh biển số VN đã qua `unwrap.py`.
- **Đầu vào:** `(B_p, 3, 24, 94)`, chuẩn hóa `(x - 127.5) * 0.0078125` (ghi rõ `color_order`, `mean`, `std` trong `.meta.json` để đảm bảo đồng nhất train–serve).
- **Đầu ra ONNX:** Tensor gốc của LPRNet có dạng `(B_p, 32, T)` ($T = 18$ tại chiều rộng 94) được chuyển vị sẵn trong bước export sang **`(B_p, T, 32)`** để dùng chung 100% hàm giải mã CTC với `PP-OCRv5`.

#### 3.4.3. Giải mã CTC, Luật Biển số VN & Bỏ phiếu (dùng chung cho cả `PP-OCRv5` và `LPRNet`)
- **Giải mã CTC:** Tự nhận diện xác suất vs logits, greedy decode (FP32, đọc `blank_idx` từ `.meta.json`, mặc định `0`), tính `ocr_conf_mean` và `ocr_conf_min`.
- **Luật biển số Việt Nam (`rules.py`):**
  - Đặt $L = \texttt{[ABCDEFGHKLMNPRSTUVXYZ]}$.
  - **Bước 1 — Chặn biển ngoại giao/nước ngoài:** Khớp `^[1-9][0-9](?:[0-9]{3}(?:NG|NN|CV|QT)[0-9]{2}|(?:NG|NN|CV|QT)[0-9]{5})$` $\rightarrow$ gắn `unsupported_format`, bỏ qua.
  - **Bước 2 — Khớp mẫu hợp lệ:**
    - `T1`: `^[1-9][0-9]L{1,2}[0-9]{4,5}$` (ô tô, xe máy cấp mới 2 chữ).
    - `T2`: `^[1-9][0-9](?:L|MD)[0-9][0-9]{4,5}$` (xe máy cũ, xe máy điện MD).
  - **Bước 3 — Tiên nghiệm loại xe (mềm):** Nếu biển không khớp dạng ưu tiên của loại xe ổn định, nhân trọng số phiếu với 0.5 thay vì loại bỏ.
  - **Định dạng hiển thị (`format_plate_display`):** Chuỗi 8 ký tự `^\d{2}L\d{5}$` hiển thị theo `motorcycle` (`29-B1 1234`) hoặc ô tô (`30K-123.45`). Biển MD loại trừ khỏi dạng 2 chữ ô tô và hiển thị `29-MD1 1234`.
- **Bỏ phiếu & Khóa sớm (`voting.py`):**
  - **Cổng chất lượng:** `len >= 6`, `sharpness >= 35.0`, `ocr_conf_mean >= 0.50`, hợp lệ luật VN.
  - Phiếu độc lập cách phiếu trước của cùng track $\ge 0.10\text{ s}$; trọng số $w = \text{ocr\_conf\_mean} \times \min(\text{sharpness}/100,\ 2.5) \times \text{prior\_mult}$.
  - **Khóa biển** khi top-1 thỏa đồng thời: `votes >= 3`, trung bình `ocr_conf_mean >= 0.85`, trung bình `ocr_conf_min >= 0.70`, và $W(\text{top-1}) \ge 1.5 \cdot W(\text{top-2})$. Sau khi khóa ngừng hoàn toàn tác vụ plate cho track đó.

### 3.5. Module 4 — Phát hiện, Chụp cắt & Đối chiếu Khuôn mặt Độc lập (Chế độ `security`)

M4 hoạt động độc lập cho kịch bản camera an ninh/cổng ra vào, không gắn với track xe và **không áp dụng làm mờ khuôn mặt**.

- **Phát hiện khuôn mặt (`face_yolo11n.onnx`, không cần tự train):**
  - Dùng trọng số `YOLO11n-face` pretrained trên bộ WIDER FACE (chọn bản detect thuần `nc = 1`, không kèm 5 điểm landmark) xuất sang ONNX.
  - Đầu vào toàn khung letterbox `(384, 640)`, đệm 114, RGB, chia 255.0, batch $= 1$; đầu ra `(1, 5, 5040)`.
  - Giải mã: `score >= 0.45`, NMS 0.50, `max_det = 50`. Nếu cấu hình `security.monitor_polygon` (và/hoặc `ignore_polygons`), chỉ giữ mặt có tâm nằm trong vùng giám sát và ngoài vùng loại trừ.
- **Theo dõi mượt hộp mặt (`SecurityFaceTracker`):**
  - Duy trì bộ theo dõi IoU + EMA nhẹ (ghép Hungary `iou >= 0.30`, không cần gắn với xe).
  - Giữ hộp mặt thêm `m4.face_ttl_sec = 0.25s` khi mặt tạm bị che 1–2 khung hình để chống nhấp nháy ID.
- **Chụp cắt ảnh mặt (Face Capture — phục vụ Demo/Log):**
  - Cắt ảnh khuôn mặt trực tiếp từ khung gốc `frame_full` theo `face_box_xyxy` (mở rộng đệm nhẹ `0.10` mỗi cạnh, kẹp trong `[0, W]`, `[0, H]`) để hiển thị trực tiếp trên thẻ kết quả của Web Demo và cho phép tải ảnh chụp về máy.
- **Đối chiếu khuôn mặt (Tùy chọn — không cần tự train):**
  - Khi người dùng nạp ảnh mẫu (gallery) và có tệp `weights/w600k_mbf.onnx` (`MobileFaceNet` pretrained của InsightFace), ảnh cắt khuôn mặt được resize về `(112, 112)` (RGB, chuẩn hóa `(x - 127.5) / 127.5`), chạy qua ONNX Runtime để trích xuất vector đặc trưng 512 chiều chuẩn hóa L2.
  - Tính độ tương đồng cosine giữa vector khuôn mặt phát hiện được với các ảnh mẫu; nếu đạt ngưỡng (mặc định `>= 0.45`) thì trả về tên đối tượng khớp (`match_name`) và điểm tương đồng (`match_score`), ngược lại gắn `unknown`.

---

## 4. Đầu ra: Hiển thị, Dữ liệu & CLI

### 4.1. Cấu trúc dữ liệu (`types.py`)

- **Chế độ `traffic`:** `TrackResult` gồm `track_id`, `vehicle_box_xyxy`, `is_coasting`, `vehicle_class`, `class_conf`, `plate_expected: bool`, `plate_text`, `plate_display`, `is_locked`, `votes`, `vote_score`, `plate_layout`, `plate_box_xyxy`.
- **Chế độ `security`:** `SecurityFaceBox` gồm `face_id`, `face_box_xyxy`, `conf`, `is_estimated` (trên Web Demo bổ sung `face_crop_bgr` và tùy chọn `match_name`, `match_score` khi bật đối chiếu).
- **`FrameResult`:** `mode` (`"traffic"` | `"security"`), `frame_idx`, `timestamp_sec`, `tracks`, `security_faces`, `fps`, `blur_plates_active`, `timing_ms`. Xuất JSON Lines qua `--json-out`.

### 4.2. Hiển thị & Phím tắt Demo (`visualize.py`)

- **Thứ tự vẽ bắt buộc:** Làm mờ Gaussian biển số (chỉ khi `blur_plates` bật ở chế độ `traffic`) trước khi vẽ vùng giám sát, khung và nhãn. Chế độ `security` **không** làm mờ khuôn mặt.
- **Nhãn xe (traffic):** `"{loại xe} {biển hiển thị} [OK]"` (xe không kỳ vọng biển như `motorcycle` ở góc `front` chỉ hiện `"{loại xe}"`).
- **Nhãn mặt (security):** `"Face #{face_id} {conf:.2f}"` (hoặc `"{match_name} ({match_score:.2f})"` khi bật đối chiếu và khớp).
- **Màu khung (BGR):** Xanh lá `(40, 200, 40)` đã khóa biển; Hổ phách `(0, 200, 255)` đang gom phiếu; Xám `(180, 180, 180)` chưa có biển hoặc không kỳ vọng biển; Xanh dương `(255, 140, 0)` khung biển; Tím `(255, 0, 255)` khung mặt (security); Vàng nhạt `(200, 200, 0)` vùng bắt/giám sát.
- **Chống đè nhãn:** Kiểm tra giao cắt tối đa 8 vòng, kẹp trong khung hình.
- **Phím tắt khi `--show`:** `p` bật/tắt làm mờ biển (traffic); `q`/`ESC` thoát.

### 4.3. Giao diện dòng lệnh (`cli.py`)

```bash
# Chế độ Giao thông mặc định (YOLO11n + PP-OCRv5)
edge-alpr --mode traffic --source samples/traffic.mp4 \
          --view-mode rear --max-plate-batch 8 \
          --output reports/traffic.mp4 --json-out reports/traffic.jsonl

# Chế độ Giao thông so sánh (ghi đè trọng số M1/M3 không cần sửa config.yaml)
edge-alpr --mode traffic --source samples/traffic.mp4 \
          --m1-model weights/vehicle_dfine_n.onnx \
          --m3-model weights/plate_rec_lprnet.onnx \
          --view-mode rear --max-plate-batch 8 \
          --output reports/traffic_dfine_lprnet.mp4 --json-out reports/traffic_dfine_lprnet.jsonl

# Chế độ An ninh Khuôn mặt (M4 độc lập — phát hiện & theo dõi, không làm mờ)
edge-alpr --mode security --source samples/gate.mp4 \
          --output reports/gate_faces.mp4 --json-out reports/gate.jsonl
```

---

## 5. Quy trình Dữ liệu, Huấn luyện (Fine-tune Pretrained), Đánh giá & Kiểm thử

### 5.1. Dữ liệu & Chiến lược Fine-tune Pretrained (`scripts/`)

- **Chống rò rỉ dữ liệu & Công bằng so sánh:** Chia train / val / test theo `video_id` (70 / 15 / 15), **cố định cùng một bản chia** cho các mô hình cùng tác vụ (`YOLO11n` và `D-FINE-N` dùng chung 100% tập ảnh/nhãn M1; `PP-OCRv5` và `LPRNet` dùng chung 100% tập ảnh/nhãn M3). Không chia ngẫu nhiên theo khung hình.
- **Chiến lược Fine-tune từ Pretrained & Đồng nhất train–serve:**
  - **M1 — `YOLO11n` (mặc định):** Fine-tune từ `yolo11n.pt` (pretrained COCO), `imgsz=(384, 640)`, `rect=True`, 4 lớp (`car`, `motorcycle`, `truck`, `bus`), không có `bicycle`, `van_pickup`, `three_wheeler`.
  - **M1 — `D-FINE-N` (so sánh):** Fine-tune từ trọng số `dfine_n_obj2coco.pth` / `dfine_n_coco.pth` (pretrained COCO/Objects365), thay classification head sang 4 lớp VN, `imgsz=(640, 640)`, xuất ONNX 1 đầu vào + 2 đầu ra `(logits, boxes)` kèm kiểm tra sai số PyTorch vs ONNX.
  - **M2 — `YOLO11n`:** Fine-tune từ `yolo11n.pt`, crop ROI từ box xe (`pad_ratio = 0.08`), `imgsz=384`, 2 lớp biển.
  - **M3 — `PP-OCRv5` (mặc định):** Fine-tune từ `latin_PP-OCRv5_mobile_rec` (pretrained PaddleOCR), ảnh biển đi qua đúng hàm `unwrap.py` với `target_hw=(48, 224)`, bộ 31 ký tự + `blank=0`, chuẩn hóa & kiểm tra luật VN trước khi tạo manifest.
  - **M3 — `LPRNet` (so sánh):** Fine-tune từ trọng số pretrained LPRNet có sẵn (giữ nguyên các tầng trích xuất đặc trưng, khởi tạo lại lớp phân loại cuối cho 32 lớp VN với `blank=0`), ảnh biển đi qua đúng hàm `unwrap.py` với `target_hw=(24, 94)`, huấn luyện với `CTCLoss(blank=0, zero_infinity=True)`, xuất ONNX đã chuyển vị đầu ra sang `(B, T, 32)`.
  - **M4 — `YOLO11n-face` & Đối chiếu `MobileFaceNet` (không cần tự train):** Dùng trực tiếp trọng số `YOLO11n-face` pretrained WIDER FACE (1 lớp detect thuần) export sang `weights/face_yolo11n.onnx`, và tùy chọn `weights/w600k_mbf.onnx` pretrained cho đối chiếu khuôn mặt.

### 5.2. Đánh giá & So sánh phục vụ Báo cáo (chạy trực tiếp trên ONNX)

- `scripts/eval_models.py`:
  - **`eval-detect` (m1 `yolo11n` & `dfine_n`, m2, m4):** AP@0.5, AP@0.5:0.95 từng lớp, mAP@0.5, mAP@0.5:0.95, Precision/Recall/F1, Confusion Matrix $(C+1)\times(C+1)$, riêng M4 bổ sung `recall_iou30`, `recall_iou50`, `fnr_iou50` (tỷ lệ lọt mặt).
  - **`eval-ocr` (m3 `ppocrv5` & `lprnet`):** Exact Match, CER, tách riêng `plate_1line` vs `plate_2line`, top 15 cặp ký tự nhầm lẫn (Levenshtein backtrace), xuất `errors.csv`.
- `scripts/eval_e2e_video.py`: Đánh giá mức track trên video giao thông cho từng tổ hợp mô hình (`YOLO11n+PP-OCRv5`, `D-FINE-N+PP-OCRv5`, `YOLO11n+LPRNet`, `D-FINE-N+LPRNet`): `plate_lock_accuracy`, `false_lock_rate`, `unlock_rate`, `time_to_lock` (p50/p95), Ablation Single-frame vs Multi-frame Voting, `vehicle_class_accuracy`, `class_flip_rate`, và kiểm tra tỷ lệ bỏ qua biển đúng chính sách góc nhìn (ví dụ `motorcycle` ở chế độ `front`).
- `scripts/benchmark_pipeline.py`: Đo độ trễ p50/p95/p99/mean theo từng giai đoạn (`m1`, `tracker`, `dispatcher_worker`, `render`, `total`), FPS (mean/p50/p5), Peak RSS RAM (MB), dung lượng file ONNX (MB), so sánh batch `B=1, 4, 8`, so sánh trực tiếp **`YOLO11n` vs `D-FINE-N`** (M1), **`PP-OCRv5` vs `LPRNet`** (M3) trên cả CPU và GPU, và chế độ `traffic` vs `security`.
- `scripts/generate_report_artifacts.py`: Tự động xuất `summary_tables.md` (gồm bảng so sánh mô hình M1, bảng so sánh mô hình M3, bảng E2E đa tổ hợp), các file `.csv` và biểu đồ PNG (Confusion Matrix, Ablation Voting, Latency Breakdown, Trade-off Accuracy vs Latency).

### 5.3. Kiểm thử tự động (`pytest`)

Tách biệt hoàn toàn runtime và training (kiểm tra bằng AST: cấm `torch`, `ultralytics`, `paddle`, `onnx`, `matplotlib` trong `src/edge_alpr/`). Toàn bộ unit test chạy bằng stub/tensor giả dưới 3s, bao phủ cả nhánh mặc định (`yolo`, `ppocr`) lẫn nhánh so sánh (`dfine`, `lprnet`), từ chối model M1 6 lớp cũ, và đảm bảo tính tương thích ngược `.meta.json` v5.0 cho các trường tùy chọn.

---

## 6. Cấu trúc Thư mục Dự án

```text
edge-alpr-btl/
├── tech_spec_edge_alpr_v5_1.md      # Đặc tả kỹ thuật v5.1 (4 module M1..M4, M1 4 lớp)
├── pyproject.toml
├── configs/
│   ├── config.yaml                  # app.mode (traffic|security), zones, M1..M4, dispatcher
│   └── plate_rules.yaml             # Luật biển số VN & mã tỉnh
├── weights/                         # 4 file mặc định + 2 file so sánh + 1 file đối chiếu mặt tùy chọn
│   ├── vehicle_yolo11n.onnx         # M1 mặc định (4 lớp)
│   ├── vehicle_dfine_n.onnx         # M1 so sánh (D-FINE-N, 4 lớp)
│   ├── plate_yolo11n.onnx           # M2
│   ├── plate_rec_ppocrv5.onnx       # M3 mặc định
│   ├── plate_rec_lprnet.onnx        # M3 so sánh (LPRNet)
│   ├── face_yolo11n.onnx            # M4 (YOLO11n-face pretrained WIDER FACE)
│   └── w600k_mbf.onnx               # Tùy chọn: MobileFaceNet pretrained đối chiếu khuôn mặt
├── scripts/
│   ├── draw_zone.py                 # Vẽ capture_polygon / monitor_polygon / ignore_polygons
│   ├── prepare_datasets.py          # Kiểm tra & chuẩn bị dữ liệu M1..M3 (chung split cho so sánh)
│   ├── train_yolo.py                # Fine-tune pretrained M1, M2 (Ultralytics)
│   ├── train_dfine.py               # Fine-tune pretrained D-FINE-N cho M1 (4 lớp VN)
│   ├── train_ppocr.py               # Fine-tune pretrained PP-OCRv5 cho M3 (31 ký tự VN)
│   ├── train_lprnet.py              # Fine-tune pretrained LPRNet cho M3 (31 ký tự VN)
│   ├── export_onnx.py               # Xuất ONNX YOLO (M1, M2, M4 pretrained) + gắn metadata & .meta.json
│   ├── export_dfine_onnx.py         # Xuất ONNX D-FINE-N (1 input, 2 outputs) + .meta.json
│   ├── export_ppocr_onnx.py         # Xuất ONNX PP-OCRv5 (Paddle2ONNX) + .meta.json
│   ├── export_lprnet_onnx.py        # Xuất ONNX LPRNet (chuyển vị B,T,32) + .meta.json
│   ├── verify_onnx_contracts.py     # Kiểm tra hợp đồng tensor & đo latency các model ONNX
│   ├── eval_models.py               # Đánh giá chi tiết M1–M4 ONNX (hỗ trợ YOLO/D-FINE & PP-OCR/LPRNet)
│   ├── eval_e2e_video.py            # Đánh giá End-to-End mức track & Ablation Voting đa tổ hợp
│   ├── benchmark_pipeline.py        # Benchmark FPS, latency p50/p95/p99, RAM, so sánh kiến trúc
│   └── generate_report_artifacts.py # Xuất bảng Markdown so sánh, CSV & biểu đồ báo cáo
├── src/edge_alpr/
│   ├── config.py                    # Đọc & validate config.yaml (hỗ trợ arch: auto|yolo|dfine|ppocr|lprnet)
│   ├── types.py                     # Dataclasses cho cả traffic & security
│   ├── backend.py                   # OnnxBackend (CUDA/CPU) + letterbox + .meta.json tương thích ngược
│   ├── zones.py                     # Đa giác vùng bắt/giám sát/loại trừ + lọc hình học
│   ├── detect/                      # vehicle.py (M1: YOLO + D-FINE), plate.py (M2), face.py (M4)
│   ├── plate/                       # unwrap.py (tham số hóa target_hw), ocr.py (M3: PP-OCRv5 + LPRNet), rules.py, voting.py
│   ├── tracking/                    # kalman.py, tracker.py, stabilizer.py, dispatcher.py, security_face.py
│   ├── pipeline.py                  # TrafficPipeline + SecurityFacePipeline + Batched AsyncWorker
│   ├── visualize.py                 # Vẽ khung, làm mờ biển (traffic), chống đè nhãn, HUD
│   └── cli.py                       # CLI --mode traffic|security, --m1-model, --m3-model & phím tắt demo
└── tests/                           # Unit tests (pytest) cho cả baseline v5.0 & nhánh so sánh v5.1
```