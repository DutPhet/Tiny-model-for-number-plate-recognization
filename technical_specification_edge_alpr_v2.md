# Đặc tả Kỹ thuật: Hệ thống Nhận diện & Phân loại Phương tiện, Đọc Biển số Thời gian thực ở Biên (Edge Dashcam ALPR) — YOLO11n + PP-OCRv5

| Mục | Giá trị |
| :--- | :--- |
| Phiên bản | **3.0** |
| Ngày | 29/11/2026 |
| Tóm tắt | M1 phát hiện + **phân loại 6 loại xe** và M2 định vị biển số dùng **YOLO11n fine-tune** trên dữ liệu xe/biển Việt Nam; M3 đọc ký tự dùng **PP-OCRv5 (Latin, mobile) fine-tune**; đường ống thiết kế cho **thiết bị biên, thời gian thực** |
| Trạng thái | Bản thiết kế hoàn chỉnh. Mọi tham số do tác giả quyết định, nghiệm thu bằng §7. Dự án phục vụ nghiên cứu học thuật |
| Phạm vi áp dụng | `src/edge_alpr/`, `configs/`, `scripts/`, `tests/`, `cli.py` |

Tài liệu này là **bản thiết kế gốc (Ground Truth)** của dự án `Tiny-model-for-number-plate-recognization`. Toàn bộ mã nguồn, cấu hình, kịch bản huấn luyện/xuất mô hình/đánh giá, bộ kiểm thử và giao diện dòng lệnh phải tuân thủ các hợp đồng dữ liệu, ràng buộc toán học và quy trình hậu xử lý dưới đây.

### Quy ước đọc tài liệu

* **PHẢI / NÊN / CÓ THỂ**: bắt buộc / khuyến nghị / tùy chọn.
* **`[ĐO]`**: ngân sách thiết kế hoặc mục tiêu nghiệm thu. Đây là quyết định của tài liệu, nhưng **PHẢI được xác nhận bằng phép đo** trên thiết bị đích hoặc tập `val`/`test` theo §7 và §8.5 trước khi chốt kết quả. Nếu số đo khác xa, việc đổi giá trị PHẢI ghi vào `CHANGELOG.md` kèm lý do.
* Giá trị số không gắn thẻ là **quyết định thiết kế**, thuộc một trong hai nhóm: (a) **siêu tham số vận hành** (giá trị có thể cần hiệu chỉnh theo thiết bị, Tier hoặc dữ liệu) PHẢI có khóa cấu hình ở Phụ lục A; (b) **hằng số cài đặt cố định** (màu và nét vẽ, độ lệch nhãn theo pixel, cờ nội suy, quy ước số học, định nghĩa quy cách biển) không có khóa và được liệt kê ở Phụ lục A.1. Một giá trị nhóm (a) thiếu khóa, hoặc một hằng số không nằm trong Phụ lục A/A.1, là lỗi của đặc tả.
* **Hệ tọa độ:** pixel ảnh gốc, gốc ở góc trên-trái, `x` sang phải, `y` xuống dưới; box `xyxy`, kiểu `float`. Kích thước ảnh và `img_size` luôn theo thứ tự **(H, W)**.
* **Định danh module:** M1 = phát hiện + phân loại phương tiện; M2 = định vị biển số; M3 = đọc ký tự.

---

## 0. Phạm vi, Giả định Đầu vào & Thuật ngữ

### 0.1. Hồ sơ đầu vào tham chiếu

| Thuộc tính | Giá trị | Ghi chú |
| :--- | :--- | :--- |
| Độ phân giải nguồn | $1280 \times 720$ tối thiểu; $1920 \times 1080$ khuyến nghị | M1 chạy trên bản thu nhỏ; ROI cho M2/M3 luôn **cắt từ khung nguồn gốc** nên độ phân giải nguồn cao giúp biển nhỏ |
| Tốc độ khung | $15$--$30$ FPS | Mọi ngưỡng thời gian tính bằng **giây** |
| Camera | Dashcam gắn kính lái hoặc webcam di động | Tỉ lệ $16{:}9$ mặc định; $4{:}3$ qua letterbox (§3.1) |
| Ngưỡng kích thước | Tỉ lệ theo $W$, $H$ của nguồn | Không dùng px tuyệt đối |

### 0.2. Phạm vi biển số hỗ trợ

Pipeline **không dùng màu nền biển để đọc**; phạm vi được quyết định bởi lớp `layout` của M2, bộ ký tự và luật ở §3.4D. Quy cách biển tham chiếu Thông tư 79/2024/TT-BCA (hiệu lực từ $01/01/2025$) và Thông tư 51/2025/TT-BCA (ký hiệu biển số theo $34$ tỉnh/thành từ $01/07/2025$; biển và mã cũ vẫn lưu hành).

| Loại biển | Trạng thái v3.0 | Ghi chú |
| :--- | :--- | :--- |
| Ô tô (1 dòng hoặc 2 dòng) | **Hỗ trợ** | Mẫu `T1` |
| Xe máy cấp mới (2 chữ cái series, từ 15/8/2023) | **Hỗ trợ** | Khớp `T1` (2 chữ + 4--5 số) |
| Xe máy cũ (1 chữ + 1 số) | **Hỗ trợ** | Mẫu `T2` |
| Xe máy điện (`MĐ`) | **Hỗ trợ** | Nhãn chuẩn hóa `Đ → D` |
| Rơ-moóc / sơ-mi rơ-moóc (series `R`) | **Hỗ trợ** | `R` trong bộ ký tự |
| Biển ngoại giao/tổ chức quốc tế (`NG`, `NN`, `CV`; `QT` xem §3.4D) | **Phát hiện, không đọc** | M2/M3 chạy nhưng kết quả bị gắn `unsupported_format` (mẫu `T3` tắt); cấu trúc biển và thứ tự đọc: §3.4D |
| Biển quân đội và các loại đặc thù khác | **Phát hiện, không đọc** | Mẫu `T4` tắt |
| Biển tạm, biển nước ngoài | Ngoài phạm vi | Bị luật từ chối |
| Biển **phía trước** xe máy | Không tồn tại | Xe máy chỉ gắn biển sau; hệ thống không kỳ vọng đọc |

### 0.3. Ngoài phạm vi (Non-goals)

* Nhận dạng hãng/mẫu xe (chỉ phân loại $6$ loại xe, §3.1), đo tốc độ, phát hiện vi phạm.
* Định danh chủ phương tiện.
* Siêu phân giải, ghép đa khung, nắn phối cảnh (Phụ lục B).

### 0.4. Thuật ngữ

| Thuật ngữ | Định nghĩa |
| :--- | :--- |
| **Mỏ neo (Silent Anchor)** | Khung phương tiện + `track_id` + loại xe, theo dõi ngầm; chỉ hiển thị khi qua cổng hiển thị (§4.1) |
| **ROI thân dưới** | Vùng cắt từ box xe, bỏ phần nóc/kính, dùng để tìm biển (§3.2D); khác nhau theo loại xe |
| **Fresh detection** | Track có phát hiện khớp **ở khung hiện tại** (`time_since_update_sec == 0`, cờ logic "được ghép ở khung này", không so sánh số thực) |
| **Coast** | Track không có phát hiện khớp ở khung hiện tại, vị trí lấy từ Kalman |
| **Phiếu độc lập** | Phiếu OCR được tính vào `votes`, cách phiếu độc lập trước của cùng track $\ge$ `vote_min_gap_sec` |
| **Khóa (lock)** | Track đã chốt chuỗi biển; không chạy M2/M3 nữa (trừ audit tùy chọn) |
| **Plate worker** | Luồng suy luận bất đồng bộ chạy M2 + M3 trên ROI (§1.5) |
| **Tier** | Hạng thiết bị biên (A/B/C, §1.4) |

---

## 1. Mục tiêu, Kiến trúc & Ràng buộc Thời gian thực ở Biên

### 1.1. Bối cảnh vận hành

Hệ thống chạy **trên thiết bị gắn xe** (không đẩy video lên đám mây), xử lý luồng dashcam/webcam theo thời gian thực để: (1) phát hiện và **phân loại** phương tiện phía trước/hai bên; (2) đọc biển số của các phương tiện đủ gần để đọc được. Thách thức đặc thù:

* Rung lắc camera liên tục; mờ nhòe chuyển động ở từng khung.
* Biển số nhỏ: chiều rộng khung biển $20$--$60\text{ px}$ ở $1280 \times 720$.
* Nhiễu tĩnh ở đáy khung: nắp capo, cần gạt nước, phản chiếu taplo, watermark/thời gian.
* Mật độ xe máy cao, chồng lấp nhiều; ban đêm, mưa, ngược sáng.
* Giới hạn nhiệt, điện và bộ nhớ của thiết bị biên; yêu cầu chạy liên tục hàng giờ.

**Giới hạn cam kết về kích thước biển.** Cổng ưu tiên (§3.2D) chỉ cho phép thử đọc xe có $w/W \ge 0.08$. Ở $1280 \times 720$, xe rộng $\approx 102\text{ px}$ ứng với biển ô tô rộng $\approx 30\text{ px}$. Biển $\ge 30\text{ px}$ thuộc vùng cam kết độ chính xác; biển $20$--$30\text{ px}$ **không cam kết** (xe chỉ được theo dõi và phân loại).

### 1.2. Triết lý kiến trúc: "Mỏ neo Không gian Chạy ngầm" hai tầng

$$\text{Frame} \xrightarrow[\text{NMS + Guardrail}]{\text{M1: YOLO11n Vehicle (6 lớp)}} \text{Tracker (ByteTrack 2 vòng + Kalman/BIoU + CMC)} \xrightarrow[\text{Top-}K\text{ ROI}]{\text{chưa khóa}} \text{M2: YOLO11n Plate (2 lớp layout)} \xrightarrow[\text{Unwrap}]{} \text{M3: PP-OCRv5 rec} \xrightarrow{\text{Luật VN}} \text{PlateVoteAggregator} \xrightarrow{\text{Silent Anchor}} \text{Hiển thị}$$

* **Tầng 1 (M1 + Tracker) chạy mọi khung, chi phí cố định.** M1 vừa phát hiện vừa **phân loại** 6 loại xe trong một lượt suy luận, không cần bộ phân loại riêng. Loại xe được ổn định theo thời gian (§3.1D) và dùng để: (a) hiển thị, (b) ràng buộc ghép cặp tracker, (c) chọn ROI theo loại xe, (d) làm tiên nghiệm cho luật biển số.
* **Tầng 2 (M2 + M3) chạy bất đồng bộ trên $\le K$ ROI, chi phí biến thiên.** Chạy trên luồng riêng (§1.5) để chi phí đọc biển không bao giờ làm chậm theo dõi.
* **Hiển thị sạch:** chỉ vẽ xe qua cổng hiển thị (§4.1). Nhiễu nền bị loại ở mức tối đa có thể; phần dương tính giả còn sót được đo bằng FPR (§7.1).
* **Hệ quả:** xe không đọc được biển (xe máy đối diện, xe quá xa) **không hiện** ở giao diện mặc định. Cờ `--debug-draw-all` bật hiển thị mọi track.

### 1.3. Quyết định kiến trúc (ADR)

| # | Quyết định | Lý do (tóm tắt) |
| :-: | :--- | :--- |
| 1 | **M1/M2 = YOLO11n fine-tune từ trọng số COCO**. Cấu hình COCO có khoảng $2.6$M tham số, $\approx 6.4$ GFLOPs ở $640 \times 640$. Theo benchmark công khai, TensorRT FP16 trên Jetson Orin Nano cho khoảng $4.4$--$4.9\text{ ms}$ ở $640 \times 640$ (chỉ GPU compute) `[ĐO]` | Nhẹ, xuất tốt sang ONNX/TensorRT/RKNN, hệ sinh thái huấn luyện trưởng thành |
| 2 | **Phân loại xe nhúng trong M1** (6 lớp phát hiện) | Một lượt suy luận, không thêm độ trễ; lớp "xe máy" tách khỏi "ô tô" ngay từ phát hiện giúp tracker và luật biển số |
| 3 | **Hai tầng ROI** (M1 trên khung thu nhỏ, M2 trên ROI cắt từ khung gốc) | Biển $20$--$60\text{ px}$ sẽ chỉ còn $10$--$30\text{ px}$ nếu phát hiện trên khung $640$; ROI giữ trọn độ phân giải nguồn |
| 4 | **M2 có 2 lớp layout** (`plate_1line`, `plate_2line`) | Phát hiện trực tiếp dạng biển, không phụ thuộc ngưỡng tỉ lệ khung hình (biển ô tô 2 dòng cấp mới có tỉ lệ $\approx 2.0$; hộp lỏng dễ làm sai ngưỡng) |
| 5 | **M3 = PP-OCRv5 bản Latin mobile (`latin_PP-OCRv5_mobile_rec`) fine-tune** với từ điển 31 ký tự. Theo bảng công khai của PaddleX: bản này $\approx 14\text{ MB}$. Backbone PP-HGNetV2, huấn luyện với nhánh phụ GTC-NRTR, **suy luận chỉ dùng nhánh CTC** | Mô hình nhận dạng dòng chữ nhỏ, đã tiền huấn luyện trên chữ Latin và số; từ điển nhỏ giảm đầu ra |
| 6 | **Plate worker bất đồng bộ** (§1.5) | Tách chi phí biến thiên khỏi vòng theo dõi để độ trễ khung ổn định |
| 7 | **FP16 mặc định; INT8 có cổng** (§8.3) | INT8 mang lại tốc độ nhưng có báo cáo mất mAP lớn khi hiệu chuẩn kém |

**Lựa chọn M3:** PP-OCRv5 (`latin_PP-OCRv5_mobile_rec`) là mô hình duy nhất cho M3. Nếu trên Tier đích M3 không đạt ngân sách độ trễ (§1.4), xử lý bằng INT8 qua cổng §8.3 hoặc giảm $K$, không đổi mô hình.

### 1.4. Hạng thiết bị (Tier) và Chỉ tiêu Hiệu năng (SLA) `[ĐO]`

| Tier | Thiết bị tham chiếu | Runtime | Độ chính xác |
| :--- | :--- | :--- | :--- |
| **A (tham chiếu, cam kết SLA)** | NVIDIA Jetson Orin Nano 8GB, chế độ công suất tối đa, JetPack 6.x | TensorRT | FP16 (INT8 có cổng) |
| **B (cam kết SLA thấp hơn)** | Rockchip RK3588 (NPU $6$ TOPS) | RKNN | INT8 |
| **C (nỗ lực tối đa, không cam kết)** | CPU ARM tầm Raspberry Pi 5 | ONNX Runtime hoặc NCNN | INT8/FP32 |

Điều kiện đo: hồ sơ đầu vào $1280 \times 720$ @ $30$ FPS, cảnh có $\ge 10$ xe, sau warm-up, ở nhiệt độ ổn định.

| Chỉ tiêu | Tier A | Tier B | Tier C |
| :--- | :--- | :--- | :--- |
| FPS đầu ra duy trì (không bỏ khung) | $\ge 30$ | $\ge 20$ | $\ge 10$ (không cam kết) |
| Tần số chạy M1 (`m1_stride`) | mỗi khung (1) | $\ge 10$ Hz (`m1_stride = 2`) | $\ge 3$ Hz (`m1_stride = 3`) |
| Độ trễ vòng chính $p_{95}$ (nhận khung $\rightarrow$ kết quả) | $\le 24\text{ ms}$; $p_{99} \le 30\text{ ms}$ | $\le 60\text{ ms}$ | không cam kết |
| Độ trễ plate worker $p_{95}$ (lấy lô khỏi hàng đợi $\rightarrow$ phát phiếu; $=$ `worker_total`, §5.1; `queue_wait` báo cáo riêng) | $\le 20\text{ ms}$ | $\le 50\text{ ms}$ | không cam kết |
| $K$ (số xe thử đọc mỗi khung) | $2$ | $2$ | $1$ |
| Bộ nhớ đỉnh toàn tiến trình | $\le 1.5\text{ GB}$ | $\le 1.2\text{ GB}$ | $\le 1.0\text{ GB}$ |
| Dung lượng 3 mô hình đã xuất (ONNX) | $\le 40\text{ MB}$ | cùng | cùng |
| Soak 60 phút | FPS $p_5 \ge 90\%$ danh định; RSS tăng $\le 5\%/\text{giờ}$ | cùng | cùng |

**Ngân sách Tier A cho vòng chính** (tổng danh định $\approx 16\text{ ms}$): tiền xử lý $\le 3$, M1 (kể cả giải mã + NMS) $\le 6$, tracker + CMC $\le 4$, hiển thị + voting $\le 3$.
**Ngân sách plate worker Tier A:** M2 ($\le 2$ ROI) $\le 5$, M3 ($\le 2$ crop) $\le 6$, tiền xử lý ROI/unwrap $\le 4$, dự phòng $\le 5$.

**Cơ sở ngân sách (tham khảo công khai, PHẢI đo lại):** suy luận GPU của YOLO11n ở $640 \times 384$ nhỏ hơn mức $\approx 4.4$--$4.9\text{ ms}$ của $640 \times 640$; chi phí lớn nhất trong thực tế đến từ tiền/hậu xử lý bằng Python kém hiệu quả (có báo cáo $3$--$16\text{ ms}$ mỗi khung). Vì vậy tiền xử lý và giải mã đầu ra **PHẢI** chạy trên GPU/C++ hoặc được vector hóa (§8.4); cài đặt vượt ngân sách $4\text{ ms}$ cho cả hai bước gộp lại không được phép phát hành.

### 1.5. Mô hình Thực thi & Thời gian

```text
[Luồng thu khung] ──frame_full + ts──▶ [Vòng chính]  tiền xử lý → M1 → NMS/guard → tracker/CMC → hiển thị
                                           │  ▲
                              RoiJob (≤K, latest-wins)  │ PlateObservation (kèm ts khung)
                                           ▼  │
                                    [Plate worker]  M2 → unwrap → M3 → luật VN → phiếu
```

* **Luồng thu khung:** đọc nguồn, gắn dấu thời gian. Nguồn trực tiếp (webcam, RTSP, camera CSI/V4L2): hàng đợi `queue_size = 1`, **bỏ khung cũ nhất** khi vòng chính chậm và tăng `dropped_frames`. Nguồn tệp: xử lý mọi khung.
* **Hai độ phân giải:** vòng chính giữ `frame_full` (độ phân giải nguồn) và tạo `frame_det` (letterbox $640 \times 384$) cho M1. ROI luôn cắt từ `frame_full`. Tier A ưu tiên thu khung bằng bộ tăng tốc phần cứng (GStreamer `nvv4l2decoder`/`nvvidconv`) để giảm tải CPU.
* **Plate worker:** nhận `RoiJob(track_id, ts, s_prio, roi_bgr, roi_origin, vehicle_box_xyxy, vehicle_y2_raw, vehicle_class)` qua hàng đợi sâu $K$ (`runtime.plate_queue_depth`) theo **Chính sách hàng đợi** ở bullet kế tiếp. Trả `PlateObservation` kèm `ts` của khung gốc và `plate_box_rel` (tính trong worker theo box tham chiếu $B_{\text{ref}}$ của xe **tại đúng `ts`**, từ `vehicle_box_xyxy` và `vehicle_y2_raw` của job, §3.3); vòng chính áp dụng vào voter khi nhận. Hai luồng dùng engine và CUDA stream **riêng**; không chia sẻ tensor.
* **Chính sách hàng đợi plate worker** (PHẢI; hàng đợi và tập `running_ids` được bảo vệ bởi cùng một khóa). Khi vòng chính đẩy `RoiJob` $J$ (mang `s_prio` của track tại khung gửi, §3.2D), xét theo thứ tự:
  1. **Đã có job của cùng `track_id` đang nằm chờ:** thay nội dung job đó bằng $J$, **giữ nguyên vị trí** trong hàng đợi (*mới nhất thắng*); `queue_wait` của job mới tính từ lúc thay. Đây là hành vi bình thường, **không** phải quá tải: tăng `same_track_replacements`, không tăng `worker_overruns`.
  2. **Chưa đầy:** thêm $J$ vào cuối hàng đợi.
  3. **Đầy bởi các `track_id` khác:** trong tập (các job đang chờ $\cup \{J\}$) loại job có `s_prio` **thấp nhất**; hòa thì loại job vào hàng đợi **sớm hơn** ($J$ coi là muộn nhất). Nếu job bị loại là $J$ thì $J$ bị **từ chối** (`queue_rejections` $+\!= 1$); ngược lại job cũ bị **đuổi** (`queue_evictions` $+\!= 1$) và $J$ được thêm vào cuối.

  Job bị đuổi hoặc bị từ chối **không** tính vào `miss_streak` (M2 chưa chạy) và track vẫn đủ điều kiện gửi lại ở khung fresh kế tiếp. `worker_overruns` $=$ `queue_evictions` $+$ `queue_rejections`, tức số cơ hội đọc biển bị mất vì nghẽn giữa các track khác nhau; `same_track_replacements` được báo cáo riêng.
* **Dấu thời gian $t$:** video tệp lấy `frame_idx / fps_nguồn`; nguồn trực tiếp lấy đồng hồ đơn điệu tại lúc thu khung. Bước $\Delta t$ cho Kalman kẹp trong $[0.001,\ 0.5]\text{ s}$.
* **Warm-up:** `warmup_frames = 10` khung giả cho mỗi engine trước khi nhận luồng thật và trước khi đo hiệu năng. Engine TensorRT được dựng trước (§8.2), không dựng khi chạy.
* **Ảnh đơn:** không có tracker; dùng chế độ riêng ở §4.3.

---

## 2. Kiến trúc Cấu hình & Hợp đồng Mô hình (Artifact Contract)

### 2.1. Các tệp cấu hình (`AlprConfig`)

| Tệp | Phạm vi | Khóa cốt lõi |
| :--- | :--- | :--- |
| `configs/model_contracts.json` | Hợp đồng mô hình triển khai | `schema_version`, `modules.{m1_vehicle, m2_plate, m3_ocr}` (`onnx`, `num_classes`/`charset`, `input_hw`, `class_names`, `output_layout`) |
| `configs/inference.json` | Siêu tham số vận hành | `runtime`, `m1`, `guard`, `class_stabilizer`, `roi`, `priority`, `tracker`, `cmc`, `m2`, `m3`, `ocr_voting`, `display`, `eval` |
| `configs/plate_rules.json` | Luật biển số VN | `enabled_templates`, `province_check`, `province_codes`, `class_template_prior`, `unsupported_series`, `moto_old_display_classes` |
| `configs/tiers/{A,B,C}.json` | Ghi đè theo hạng thiết bị | `priority.k`, `m1.m1_stride`, `runtime.precision`, `cmc.mode`, `runtime.backend` |
| `configs/profiles/<device_id>.json` | Ghi đè theo thiết bị/vị trí gắn camera | `m1.hood_cutoff_ratio`, `ocr_voting.min_sharpness`, `roi.per_class` |
| `configs/training/` | Cấu hình huấn luyện (Ultralytics `*.yaml`, PaddleOCR `*.yml`) | Xem §6. **Không chứa** tham số suy luận |

**Quy tắc nạp cấu hình:**

1. **Thứ tự ghi đè (thấp $\rightarrow$ cao):** `inference.json` $\rightarrow$ `tiers/<tier>.json` $\rightarrow$ `profiles/<device_id>.json` $\rightarrow$ cờ CLI.
2. **Lược đồ & phiên bản.** Mỗi tệp có `schema_version` và được kiểm tra bằng JSON Schema (`configs/schemas/`). Khóa lạ hoặc sai kiểu/khoảng giá trị là `ConfigError`.
3. **Không dự phòng im lặng cho tham số hợp đồng** (`input_hw`, `class_names`, `charset`, chuẩn hóa/letterbox). Thiếu là lỗi.
4. **ROI chỉ có một nguồn sự thật:** `roi.per_class` trong `inference.json`/profile. Kịch bản sinh dữ liệu huấn luyện M2 PHẢI đọc từ đó (§6.3).
5. **Truy vết:** mọi báo cáo ghi `config_sha256` (băm các tệp đã chuẩn hóa sau khi gộp) và checksum mô hình.

### 2.2. Hợp đồng mô hình triển khai

Mỗi mô hình triển khai gồm `<name>.onnx` và tệp phụ `<name>.meta.json` (sidecar) sinh ra bởi kịch bản xuất (§8.1). Bộ nạp đối chiếu sidecar với `model_contracts.json` và với hình dạng tensor thực của ONNX; sai khác là `ContractMismatchError`.

| Khóa sidecar | Kiểu | Bắt buộc | Nội dung |
| :--- | :--- | :--- | :--- |
| `schema_version` | `int` | tất cả | `3` |
| `module` | `str` | tất cả | `"m1_vehicle"` \| `"m2_plate"` \| `"m3_ocr"` |
| `framework` | `{name, version}` | tất cả | Ví dụ Ultralytics/PaddleOCR và phiên bản đã dùng |
| `base_weights` | `str` | tất cả | `yolo11n.pt` hoặc `latin_PP-OCRv5_mobile_rec` |
| `class_names` | `list[str]` có thứ tự | M1, M2 | M1: 6 loại xe (§3.1A); M2: `["plate_1line", "plate_2line"]` |
| `charset` | `str` | M3 | 31 ký tự có thứ tự, blank là chỉ số `0` |
| `input` | `dict` | tất cả | `{name, shape [N,C,H,W], dtype, resize, pad_value, color_order, scale, mean, std}` |
| `output` | `dict` | tất cả | `{name, shape, layout, score_activation}`; `layout = "yolo_cxcywh_cls"` (M1, M2) hoặc `"ctc_logits_TNC"`/`"ctc_probs_NTC"` (M3). `score_activation` $\in$ {`"sigmoid"` (M1, M2, đã áp trong đồ thị), `"softmax"` (M3 với `ctc_probs_NTC`, đã áp trong đồ thị), `"none"` (M3 với `ctc_logits_TNC`, chưa áp)}; bộ nạp kiểm tra `layout` $\leftrightarrow$ `score_activation` nhất quán, lệch là `ContractMismatchError` |
| `ocr` | `dict` | M3 | `{rec_image_shape, ctc_steps, max_text_length, decode}` |
| `train_meta` | `dict` | tất cả | `{git_commit, config_sha256, dataset_manifest_sha256, epochs, created_utc}` |
| `metrics` | `dict` | khuyến nghị | Chỉ số `val` tại thời điểm xuất |
| `onnx_sha256` | `str` | tất cả | Băm của tệp ONNX |

**Quy tắc:**

* Tham số tiền xử lý (letterbox, `pad_value`, chuẩn hóa, thứ tự kênh) **lấy từ sidecar**, không hard-code trong mã. Với M3, giá trị này PHẢI được trích từ cấu hình suy luận của mô hình PaddleOCR đã xuất, đảm bảo khớp huấn luyện.
* **Engine theo thiết bị.** Engine TensorRT/RKNN **không di động**: sinh từ ONNX bằng `scripts/build_engine.py` và lưu tại `weights/engines/<device_id>/<module>.<precision>.engine` kèm `.engine.json` (`onnx_sha256`, phiên bản TensorRT/RKNN, compute capability, thời gian build). Bộ nạp dựng lại engine khi `onnx_sha256` hoặc phiên bản thay đổi.
* **Chuỗi cung ứng:** tệp mô hình PHẢI khớp `weights/MANIFEST.sha256` (§9.2).
* Đầu vào mô hình có **batch động** cho M2 và M3 (từ $1$ đến $K$); M1 batch $= 1$.

---

## 3. Hợp đồng Chi tiết từng Module

### 3.1. Module 1 — Phát hiện & Phân loại Phương tiện (YOLO11n)

#### A. Lớp phương tiện (6 lớp)

| ID | `class_names` | Tiếng Việt | Bao gồm |
| :-: | :--- | :--- | :--- |
| 0 | `motorcycle` | Xe máy | Xe máy, xe gắn máy, xe máy điện; **hộp bao cả người lái** |
| 1 | `car` | Ô tô con | Sedan, hatchback, SUV, MPV, taxi, xe $\le 9$ chỗ |
| 2 | `van_pickup` | Xe bán tải / xe van | Bán tải, minivan/van chở hàng-khách cỡ nhỏ, xe tải nhẹ dạng van |
| 3 | `truck` | Xe tải | Xe tải, xe đầu kéo, container, xe chuyên dùng |
| 4 | `bus` | Xe buýt / xe khách | Xe buýt, xe khách $\ge 10$ chỗ |
| 5 | `three_wheeler` | Xe ba bánh có động cơ | Xe ba gác, xe lam, xe ba bánh chở hàng |

Không thuộc lớp: người đi bộ, xe đạp/xe thô sơ, xe đẩy. Quy tắc gán nhãn chi tiết ở §6.2. Phân loại **không** nhắm tới hãng/mẫu xe.

#### B. Hợp đồng vào/ra

* **Kiến trúc:** `yolo11n` (một đầu phát hiện, `nc = 6`), khởi tạo từ trọng số COCO rồi fine-tune (§6.4). Số lượng phép tính ở $640 \times 384$ $\approx 3.8$ GFLOPs.
* **Đầu vào:** `frame_det` là kết quả letterbox của `frame_full` về $(H_1, W_1) = (384, 640)$, giữ tỉ lệ: $s = \min(W_1/W,\ H_1/H)$, đệm giá trị `pad_value = 114` căn giữa, `INTER_LINEAR`. Với $16{:}9$ ($1280 \times 720$) ảnh được co về $640 \times 360$ và đệm $12\text{ px}$ trên/dưới; với $4{:}3$ đệm hai bên. Sau đó chuyển RGB, chia $255.0$ (không trừ mean/std), tensor $(1, 3, 384, 640)$ `float16` hoặc `float32` theo engine.
* **Đầu ra thô:** tensor $(1,\ 4 + 6,\ N_a)$ với $N_a = 80 \cdot 48 + 40 \cdot 24 + 20 \cdot 12 = 5040$. Hàng $0$--$3$ là $(c_x, c_y, w, h)$ theo pixel của ảnh đầu vào; hàng $4$--$9$ là điểm của $6$ lớp (**đã qua sigmoid**, không có điểm "objectness" riêng). Hình dạng thực tế PHẢI được kiểm tra với sidecar khi nạp.
* **Giải mã:** với mỗi neo, `score = max_c(score_c)`, `cls = argmax_c`; giữ nếu `score >= score_floor`. Chiếu ngược về khung gốc: $x = (x' - p_x)/s,\ y = (y' - p_y)/s$ với $p_x, p_y$ là đệm letterbox.

#### C. Hậu xử lý & Lớp bảo vệ (`postprocess.py`)

Thứ tự **bắt buộc**:

| Bước | Thao tác |
| :---: | :--- |
| 1 | Giữ neo có `score >= score_floor` (mặc định $0.25$) |
| 2 | **NMS không phân biệt lớp** (class-agnostic) `iou = 0.60`, `max_det = 60`. Ngưỡng cao hơn mặc định phổ biến vì xe máy đứng sát và chồng lấp thường xuyên; không phân biệt lớp để một xe không bị sinh hai hộp khác nhãn (`car`/`van_pickup`). Lớp của hộp giữ lại là lớp có điểm cao nhất của nó |
| 3 | Chiếu về ảnh gốc |
| 4 | **Ghi nhận đáy:** $y_{\text{hood}} = \text{hood\_cutoff\_ratio} \cdot H$ (mặc định $0.79$, ghi đè theo profile thiết bị); `touched_bottom = (y2 >= y_hood)`; **lưu `y2_raw`** |
| 5 | **Kẹp đáy:** $y_2 \leftarrow \min(y_2, y_{\text{hood}})$ |
| 6 | **Đường chân trời** (`horizon_y_ratio`, mặc định $0$ = tắt): loại nếu $y_2 < \text{horizon\_y\_ratio} \cdot H$ |
| 7 | **Bộ lọc hình học** trên box đã kẹp: |

* Kích thước tối thiểu: $w < 0.028W$ hoặc $h < 0.05H$ (tương đương $36\text{ px}$ ở $1280 \times 720$).
* Tỉ lệ khung dọc tối đa theo lớp (`max_aspect_hw`): `motorcycle` $2.6$; `three_wheeler` $2.0$; các lớp còn lại $1.6$.
* Diện tích tối đa: $w \cdot h > 0.55 \cdot W \cdot H$.
* Cổng dính taplo: `touched_bottom` và $\text{score} < \text{bottom\_touch\_min\_score}$ (mặc định $0.40$, **thấp hơn** `high_thresh` có chủ đích để không loại các xe sát camera bị cắt đáy).

Đầu ra: `Detection(box_xyxy, y2_raw, score, cls_id, touched_bottom)`.

**Hiệu chuẩn đường cắt đáy.** `hood_cutoff_ratio` phụ thuộc vị trí gắn camera. `scripts/calibrate_hood.py` ước lượng bằng cách tính độ lệch chuẩn theo thời gian của từng hàng ảnh xám trên $\ge 300$ khung khi xe di chuyển; đường cắt là hàng cao nhất của dải đáy có độ lệch chuẩn dưới ngưỡng. Kết quả ghi vào `profiles/<device_id>.json`. Trước phát hành PHẢI báo cáo Recall của M1 và Plate Recall của M2 **tách riêng** cho nhóm `touched_bottom = True` và `False` (§7.1).

#### D. Ổn định loại xe theo track (`ClassStabilizer`)

Loại xe thô của từng khung có thể nhấp nháy (`car` $\leftrightarrow$ `van_pickup`, `truck` $\leftrightarrow$ `bus`). Mỗi track giữ vector điểm lớp $\mathbf{q} \in \mathbb{R}^6$:

* Với mỗi **fresh detection** gán cho track: $\mathbf{q} \leftarrow \lambda\,\mathbf{q} + (1-\lambda)\, \text{score} \cdot \sqrt{A_{\text{rel}}} \cdot \mathbf{e}_{\text{cls}}$, với $\lambda = 0.8$ (`class_stabilizer.lambda`), $A_{\text{rel}} = wh/(WH)$ (box lớn tin cậy hơn).
* Loại xe hiển thị là $\arg\max_c q_c$, **chỉ đổi** khi $\max_c q_c \ge 1.3 \cdot q_{\text{hiện tại}}$ (`switch_ratio`).
* `class_conf` $= q_{\text{best}} / \sum_c q_c$.
* Khởi tạo từ phát hiện đầu tiên của track.
* Loại xe ổn định được dùng ở: nhãn hiển thị (§4.1), phạt lớp khi ghép cặp (§3.2C), ROI theo lớp (§3.2D), tiên nghiệm luật biển số (§3.4D), chỉ số phân loại cấp track (§7.1).

---

### 3.2. Tầng Bám vết Đa đối tượng & Cầu nối ROI (`tracking/`)

#### A. Bù chuyển động camera (`cmc.py`)

* Thu nhỏ khung xám về bề rộng $\le 480\text{ px}$; tạo mặt nạ nền tĩnh: che toàn bộ vùng $y \ge \text{hood\_cutoff\_ratio} \cdot H$ (**cùng tham số với M1**) và che các khung xe hiện tại mở rộng biên $8\%$; trích tối đa $80$ góc đặc trưng (`goodFeaturesToTrack`) trên nền; tính dòng quang học Lucas–Kanade.
* **Chế độ `cmc.mode`:**
  * `translation` (**mặc định Tier A/B**): ước lượng độ dịch toàn cục bằng trung vị các vector dòng sau khi loại ngoại lai ($|\mathbf{f} - \text{median}| > 3\,\text{MAD} + 0.5\text{ px}$); chấp nhận khi $\ge 12$ điểm còn lại và $|t| \le 0.15\,W$.
  * `similarity`: RANSAC `estimateAffinePartial2D` với $\ge 6$ inliers, hệ số $s \in [0.88, 1.12]$, $|t_x|, |t_y| \le 0.25\,(W, H)$.
  * `off` (**mặc định Tier C**): không bù.
  Chọn `translation` làm mặc định vì khi xe tiến thẳng, luồng quang học của nền giãn nở không đồng nhất; một hệ số thu phóng duy nhất áp lên xe phía trước có thể gây sai. Ba chế độ PHẢI được ablation (§7.3).
* **Khi không chấp nhận:** dùng ma trận đơn vị cho khung đó (không tái dùng biến đổi cũ), tăng `cmc_fail_count`.
* Biến đổi được áp lên trạng thái Kalman, hiệp phương sai $P$, `last_obs` và `obs_history` trước bước dự đoán.
* Chi phí CMC là một dòng riêng trong ngân sách (§1.4); khi `m1_stride > 1`, CMC vẫn chạy mỗi khung (rẻ) để giữ dự đoán chính xác.

#### B. Bộ lọc Kalman 8 chiều (`kalman.py`)

* Trạng thái $\mathbf{x} = [c_x, c_y, w, h, v_x, v_y, v_w, v_h]^T$; **`float64`**, dùng `np.linalg.solve`.
* **Đơn vị.** Các biến vận tốc $v_x, v_y, v_w, v_h$ tính bằng px/giây (cùng đơn vị với `vel_deadzone_w_per_sec`), $\Delta t$ bằng giây. Vector kích thước $\mathbf{s} = [w, h, w, h]$ lấy từ trạng thái hiện tại (khi khởi tạo: từ phát hiện đầu tiên).
* **Hệ số cơ sở** tính cho **một bước tham chiếu** `tracker.kalman.dt_ref_sec` $= 1/30\text{ s}$ (hệ số gốc của ByteTrack vốn tính theo khung): `sigma_pos` $= 1/20$ nhân $\mathbf{s}$ là độ lệch chuẩn vị trí mỗi bước; `sigma_vel` $= 1/160$ nhân $\mathbf{s}$ là độ lệch chuẩn vận tốc mỗi bước **tính bằng px/bước**, nên quy sang px/giây phải chia cho $\text{dt\_ref\_sec}$ (ví dụ $1/160 \div 1/30 = 0.1875\,\mathbf{s}$ px/s).
* $Q(\Delta t) = \dfrac{\Delta t}{\text{dt\_ref\_sec}}\,\operatorname{diag}\!\big((\sigma_{pos}\mathbf{s})^2,\ (\sigma_{vel}\mathbf{s}/\text{dt\_ref\_sec})^2\big)$. Đây là **xấp xỉ thực dụng** (đường chéo, phương sai tăng tuyến tính theo $\Delta t$; không có các phần tử ngoài đường chéo của mô hình gia tốc nhiễu trắng). Nó trùng cấu hình tham chiếu khi $\Delta t = \text{dt\_ref\_sec}$ và chỉ **giảm** lệch hành vi giữa các FPS, không cam kết tương đương tuyệt đối; bất biến theo FPS ở §7.2 chỉ yêu cầu thời điểm hủy track theo giây.
* $R = \text{conf\_scale}\cdot\operatorname{diag}\!\big((\sigma_{pos}\mathbf{s})^2\big)$ cho 4 chiều đo $(c_x, c_y, w, h)$, dùng chung `sigma_pos`, không phụ thuộc $\Delta t$. $\text{conf\_scale} = 1 / \max(\text{score}, \text{conf\_floor})$ với `conf_floor` $= 0.15$, **nhân vào phương sai** (tuyến tính, tức độ lệch chuẩn nhân $\sqrt{\text{conf\_scale}}$). Dạng tuyến tính hay bình phương PHẢI được ablation (§7.3).
* **Khởi tạo** $P_0 = \operatorname{diag}\!\big((p_{pos}\,\sigma_{pos}\mathbf{s})^2,\ (p_{vel}\,\sigma_{vel}\mathbf{s}/\text{dt\_ref\_sec})^2\big)$ với `p0_pos_mult` $= 2$, `p0_vel_mult` $= 10$ (theo ByteTrack); vận tốc khởi tạo $= 0$.
* Khử rung vận tốc nhỏ: nếu $|v_x|, |v_y| < \epsilon_v$ thì đặt $0$, với $\epsilon_v = 0.00625 \cdot W$ mỗi giây (`tracker.kalman.vel_deadzone_w_per_sec`).
* $\Delta t$ lấy từ dấu thời gian (§1.5), không từ số khung.

#### C. Ghép cặp 2 vòng (`tracker.py`)

* **Lọc đầu vào:** loại phát hiện có $wh/(WH) < \text{min\_det\_area\_ratio}$ ($0.0025$).
* **Phễu kích thước** (nối tiếp, vai trò khác nhau): M1 guard ($w \ge 0.028W,\ h \ge 0.05H$, loại nhiễu vụn) $\rightarrow$ tracker ($\text{diện tích} \ge 0.0025\,WH$, không bám xe quá xa) $\rightarrow$ cổng ưu tiên ($w/W,\ h/H \ge 0.08$, **ngưỡng hiệu lực** cho việc thử đọc biển).
* **Phân tầng điểm:** nhóm cao $\text{score} \ge \text{high\_thresh} = 0.50$; nhóm thấp $0.25 \le \text{score} < 0.50$ (`low_thresh`).
* **Thành phần độ tương đồng:**
  * $\text{BIoU}(\beta)$: IoU giữa hai box sau khi mở rộng mỗi cạnh $(x_1 - \beta w,\ y_1 - \beta h,\ x_2 + \beta w,\ y_2 + \beta h)$, $\beta = 0.18$.
  * $\text{BIoU}_{\text{KF}}$: box dự đoán Kalman vs phát hiện; $\text{BIoU}_{\text{obs}}$: `last_obs` (đã bù CMC) vs phát hiện.
  * **OCM:** $p_{\text{old}}$ là tâm quan sát cách quan sát gần nhất $3$ quan sát (`ocm_delta_t`; nếu $< 2$ quan sát thì $\cos\theta = 0$). $\mathbf{v}_T = c_{\text{last}} - p_{\text{old}}$, $\mathbf{v}_D = c_{\text{det}} - c_{\text{last}}$. Nếu cả hai có độ dài $\ge 0.002\,W$ thì $\cos\theta = \frac{\mathbf{v}_T \cdot \mathbf{v}_D}{\|\mathbf{v}_T\|\|\mathbf{v}_D\|}$, ngược lại $0$.
  * **Phạt hình học $P_{\text{geom}}$:** $r_A = \max(A_t/A_d,\, A_d/A_t)$; $r_A > 4.0 \Rightarrow -5.0$; $2.5 < r_A \le 4.0 \Rightarrow -0.15\,r_A$; chênh tỉ lệ khung $|(w_t/h_t) - (w_d/h_d)| > 1.6 \Rightarrow -3.0$.
  * **Phạt lớp $P_{\text{cls}}$:** so loại xe ổn định của track với lớp thô của phát hiện, theo bảng (đối xứng):

    | Cặp lớp | $P_{\text{cls}}$ |
    | :--- | :-: |
    | Cùng lớp | $0$ |
    | `car` $\leftrightarrow$ `van_pickup`; `truck` $\leftrightarrow$ `bus` | $-0.05$ |
    | `van_pickup` $\leftrightarrow$ `truck` | $-0.10$ |
    | `motorcycle` $\leftrightarrow$ `three_wheeler` | $-0.15$ |
    | Các cặp còn lại (vd. `motorcycle` $\leftrightarrow$ `car`) | $-0.60$ |

    Nhờ phân loại trong M1, bài toán "xe máy cướp ID ô tô" được giải trực tiếp bằng nhãn lớp; phạt hình học chỉ còn là lớp dự phòng.
* **Vòng 1:** phát hiện nhóm cao ghép với **mọi track** (đã xác nhận và chưa xác nhận):
  $$\text{base} = \max\big(\text{BIoU}_{\text{KF}}(\beta),\ 0.88 \cdot \text{BIoU}_{\text{obs}}(1.15\beta)\big),\qquad S_1 = \text{base} + 0.15\cos\theta_{\text{OCM}} + P_{\text{geom}} + P_{\text{cls}}$$
  Cặp hợp lệ khi $\text{base} \ge \text{base\_min}$ ($0.15$) **và** $S_1 \ge \text{match\_thresh}$ ($0.25$). Giải bằng thuật toán Hungary trên chi phí $-S_1$; các cặp không hợp lệ bị bỏ **sau** khi giải.
* **Vòng 2:** track **đã xác nhận** chưa khớp ghép với nhóm thấp; $S_2 = \text{BIoU}_{\text{KF}}(0.8\beta) + P_{\text{geom}} + P_{\text{cls}}$, chấp nhận khi $S_2 \ge 0.25$ (không dùng OCM).
* **Vòng đời track** (theo **thời gian**):
  * Phát hiện nhóm cao chưa khớp khởi tạo track **chưa xác nhận**; xác nhận khi `hits >= min_hits = 3`. Track chưa xác nhận **bị hủy ngay khi mất khớp một khung**.
  * Track đã xác nhận bị hủy khi thời gian kể từ lần cập nhật bằng phát hiện $> \text{max\_lost\_sec} = 1.0\text{ s}$.
  * Chỉ xuất ra hiển thị khi thời gian coast $\le \text{max\_coast\_sec} = 0.85\text{ s}$.
* **Dọn bộ nhớ:** khi track bị hủy, tracker phát `on_track_removed(track_id)`; `PlateVoteAggregator`, `ClassStabilizer` và bộ nhớ trạng thái plate worker xóa dữ liệu của track.
* **`m1_stride > 1`:** ở các khung không chạy M1, tracker chỉ chạy dự đoán Kalman + CMC; track không bị tính là "mất khớp" ở các khung đó. `time_since_update_sec` vẫn tăng theo thời gian ở các khung này (track là **coast**, không phải *fresh detection*), nên cổng ưu tiên (§3.2D điều kiện 3) chỉ cho gửi job ở khung có chạy M1: nhịp thử đọc tối đa bằng nhịp M1 (`m1_stride`); `max_lost_sec` và `max_coast_sec` vẫn tính theo giây.

#### D. Bộ chọn Top-$K$ (`priority.py`) & Cắt ROI (`roi.py`)

* **Điều kiện vào hàng đợi ưu tiên** (PHẢI thỏa tất cả):
  1. Chưa khóa biển: `tid not in voter.locked_ids`.
  2. Đủ lớn để đọc: $w/W \ge 0.08$ và $h/H \ge 0.08$ (box đã kẹp).
  3. **Fresh detection** (`time_since_update_sec == 0`, cờ logic).
  4. Không trong thời gian nghỉ: mỗi track có `miss_streak` (số lần liên tiếp M2 chạy mà không có biển hợp lệ). Khi `miss_streak >= max_consecutive_misses`, track bị loại khỏi hàng đợi trong `retry_cooldown_sec = 1.0 s`, rồi `miss_streak` nhân `miss_streak_decay` ($0.5$, làm tròn xuống). Ngưỡng theo lớp: `motorcycle` $= 6$ (xe máy đối diện không có biển trước nên thất bại nhanh hơn), các lớp khác $= 10$.
  5. Không có `RoiJob` của cùng track **đang chạy** trong plate worker (đã rời hàng đợi, đang chạy M2/M3). Job của cùng track còn **nằm chờ trong hàng đợi** không chặn: job mới thay job cũ; khi hàng đợi đầy bởi các track khác thì áp chính sách ở §1.5. Hàng đợi và tập `running_ids` là hai trạng thái tách biệt.
* **Điểm ưu tiên** dùng $y_2$ gốc (`y2_raw`), không dùng $y_2$ đã kẹp:
  $$S_{\text{prio}} = 0.50\,\text{clip}\!\left(\tfrac{y_{2,\text{raw}}}{H},0,1\right) + 0.35\sqrt{\text{clip}\!\left(\tfrac{wh}{WH},0,1\right)} + 0.15\left(1 - \min\!\left(1, \tfrac{|c_x - 0.5W|}{0.5W}\right)\right)$$
  Sắp xếp giảm dần, lấy tối đa $K$ (theo Tier, §1.4). Giá trị $S_{\text{prio}}$ của track được ghi vào `RoiJob.s_prio` để plate worker dùng khi hàng đợi đầy (§1.5).
* **ROI theo loại xe.** Biển nằm ở vị trí khác nhau trong box tùy loại xe (xe máy: biển ở chắn bùn sau, thấp hơn thân người lái). `roi.per_class` có giá trị khởi điểm:

  | Lớp | `top_trim_ratio` | `pad_ratio` |
  | :--- | :-: | :-: |
  | `motorcycle` | $0.40$ | $0.10$ |
  | `car` | $0.30$ | $0.08$ |
  | `van_pickup` | $0.30$ | $0.08$ |
  | `truck` | $0.35$ | $0.08$ |
  | `bus` | $0.35$ | $0.08$ |
  | `three_wheeler` | $0.30$ | $0.10$ |

  **Các giá trị này PHẢI được thay bằng kết quả của `scripts/calibrate_roi.py`** trên các cặp (xe, biển) GT của tập `train`: `top_trim_ratio` $= \max(0,\ P_2(\text{plate\_top\_rel}) - 0.05)$ làm tròn $0.05$, và `pad_ratio` nhỏ nhất sao cho ROI (có jitter §6.3) chứa $\ge 98\%$ diện tích biển ở $\ge 98\%$ số cặp.
* **Cắt ROI (`extract_plate_search_roi`):** từ box xe đã kẹp, cắt trên `frame_full` (độ phân giải nguồn): bỏ `top_trim_ratio` phía trên, mở rộng `pad_ratio`, kẹp trong khung; **sao chép** crop vào `RoiJob` (độ phân giải nguồn, không phải khung đã thu nhỏ). Trả về `(roi_bgr, (rx1, ry1, rx2, ry2))`.

---

### 3.3. Module 2 — Định vị Biển số trên ROI (YOLO11n, hai lớp layout)

* **Kiến trúc:** `yolo11n`, `nc = 2`: `plate_1line` (biển dài/1 dòng) và `plate_2line` (biển vuông/2 dòng). Lớp layout do mô hình **phát hiện trực tiếp** nên không cần ngưỡng tỉ lệ khung $w/h$ (biển ô tô 2 dòng cấp mới có tỉ lệ $\approx 2.0$; hộp M2 lỏng dễ đẩy tỉ lệ qua ngưỡng).
* **Đầu vào:** `roi_bgr` (độ phân giải nguồn) $\rightarrow$ letterbox về $320 \times 320$ (giữ tỉ lệ, đệm $114$, `INTER_LINEAR`) $\rightarrow$ RGB, chia $255.0$. Batch động $1 \le B \le K$. Chi phí $\approx 1.6$ GFLOPs mỗi ROI.
* **Đầu ra thô:** $(B,\ 4 + 2,\ N_a)$ với $N_a = 40^2 + 20^2 + 10^2 = 2100$; cùng quy ước với M1 (§3.1B); kiểm tra bằng sidecar.
* **Giải mã:** giữ `score >= m2.score_thresh = 0.40`; NMS $\text{iou} = 0.50$; **chỉ giữ biển điểm cao nhất mỗi ROI** (`top_k = 1`).
* **Kiểm tra thuộc về xe:**
  * Tâm box biển (sau khi chiếu về khung gốc) PHẢI nằm trong `vehicle_box_xyxy` của job (box xe đã kẹp tại `ts`); nếu không, coi như M2 không thấy biển (tính vào `miss_streak`).
  * **Chống gán trùng** (thực hiện ở vòng chính khi áp `PlateObservation`, trên box biển đã chiếu về khung hiện tại):
    1. **Phạm vi so sánh:** (i) các quan sát cùng lô; (ii) `plate_box_xyxy` **đo trực tiếp** (`plate_box_is_estimated = False`, còn trong `plate_box_ttl_sec`) của các track khác, được chiếu lại sang khung hiện tại bằng cùng phép chiếu `plate_box_rel` $\rightarrow$ $B_{\text{ref}}'$ (§4.1) để hai box cùng hệ quy chiếu. Box **ước lượng** (đặc biệt của track đã khóa) **không** chặn quan sát mới, vì sai số chiếu lại có thể làm mất biển của xe kề bên.
    2. **Phân xử:** nếu IoU $\ge$ `dedupe_plate_iou` ($0.5$), giữ box có `plate_det_conf` cao hơn; hòa thì giữ box **đã có trước**.
    3. **Quan sát mới thua:** không tạo phiếu, `rejected_reason = "dup_plate_box"`, **tính vào `miss_streak`** của track thua (cùng cách với trường hợp tâm biển nằm ngoài box xe).
    4. **Quan sát mới thắng box đo trực tiếp của track $A$:** quan sát được nhận bình thường cho track của nó; với $A$, box đo trực tiếp bị **vô hiệu** (`plate_box_xyxy = None` cho tới lần đo kế tiếp) và $A$ bị tính một `miss_streak`. Các phiếu $A$ đã nhận trước đó **không bị thu hồi** (bộ gom phiếu chỉ lưu tổng trọng số theo ứng viên, không lưu từng phiếu kèm box); hệ quả ở mức chuỗi được chặn bởi luật *duy nhất chuỗi khóa* (§3.4E).
    5. **Giới hạn đã biết:** luật dựa trên độ tin cậy phát hiện biển, không dựa trên quan hệ hình học xe--biển, nên hai xe sát nhau vẫn có thể nhận nhầm biển của nhau; rủi ro này được đo bằng Wrong-Lock Rate và số lần `dup_locked_text` mỗi giờ (§7.1).
* **Chiếu ngược và lưu vị trí tương đối:** box biển $\rightarrow$ khung gốc `plate_box_xyxy`; đồng thời lưu `plate_box_rel` (toạ độ chuẩn hóa trong **box tham chiếu** $B_{\text{ref}} = (x_1, y_1, x_2, y_{2,\text{raw}})$ của xe **tại `ts` của job**, lấy từ `vehicle_box_xyxy` và `vehicle_y2_raw` trong `RoiJob`; không phải box xe ở khung nhận kết quả và **không phải box đã kẹp đáy**, vì khi `touched_bottom` box kẹp co lại trong khi biển vẫn lớn dần, chuẩn hóa theo nó sẽ kéo lệch khung biển) để chiếu lại ở các khung sau (§4.1). Plate worker trả kết quả sau $\approx 1$--$2$ khung; vòng chính áp `plate_box_rel` lên $B_{\text{ref}}'$ **hiện tại** của track nên khung biển không bị lệch bởi quãng xe đã dịch chuyển trong lúc chờ. $B_{\text{ref}}'$ lấy $y_{2,\text{raw}}$ của phát hiện fresh; khi coast lấy $y_2' + (y_{2,\text{raw}} - y_2)$ của lần fresh gần nhất; kết quả kẹp trong khung hình.
* **Cắt biển:** từ ROI gốc, cắt `plate_crop` với đệm `crop_pad_ratio = 0.04` mỗi cạnh để không cắt mất nét ký tự biên, kẹp trong ROI.
* **Độ nét (`compute_plate_sharpness`):** ảnh xám, yêu cầu $h \ge 8\text{ px},\ w \ge 16\text{ px}$ (sàn kỹ thuật, chưa phải ngưỡng đọc được); chuẩn hóa về chiều cao $48\text{ px}$ bằng `INTER_AREA` khi thu nhỏ và `INTER_LINEAR` khi phóng to; $\text{sharpness} = \operatorname{Var}(\nabla^2 I_{\text{gray},48})$. Ngưỡng dùng ở §3.4E. Phương sai Laplacian nhạy với nhiễu và độ tương phản, nên ngưỡng PHẢI được hiệu chuẩn theo thiết bị (§3.4E).

**Thuộc tính phụ: màu biển và loại hình sử dụng** (`m2.plate_color.enabled = true`). Thuộc tính này bổ sung cho phân loại xe, **không tham gia** khóa biển:

* Ước lượng màu nền: tách điểm ký tự bằng ngưỡng Otsu trên kênh V, lấy trung vị $(H, S, V)$ của cụm điểm chiếm đa số (nền). Phân loại: $S < 0.20$ và $V > 0.55 \Rightarrow$ `white`; $H \in [30°, 70°]$, $S \ge 0.35 \Rightarrow$ `yellow`; $H \in [200°, 250°]$, $S \ge 0.35 \Rightarrow$ `blue`; $H \in [345°, 360°) \cup [0°, 15°]$, $S \ge 0.45 \Rightarrow$ `red`; còn lại hoặc $\bar{V} < 0.25$ (ban đêm/hồng ngoại) $\Rightarrow$ `unknown`. Các ngưỡng là khóa `m2.plate_color.*` (Phụ lục A), ghi theo $H \in [0°, 360°)$, $S, V \in [0, 1]$; với OpenCV `COLOR_BGR2HSV` ($H \in [0, 179]$, $S, V \in [0, 255]$) PHẢI quy đổi $H/2$, $S \cdot 255$, $V \cdot 255$; vì $H_{\text{OpenCV}} \in [0, 179]$ không có giá trị $360°$, khoảng `red` là hai đoạn nối vòng quanh $0°$: $[172.5, 180) \cup [0, 7.5]$ sau khi chia $2$. Mọi ngưỡng PHẢI được hiệu chuẩn trên `val` theo thiết bị (độ chính xác màu ở §7.1).
* Ánh xạ loại hình sử dụng (`usage_category`): `white` $\rightarrow$ dân sự (`DS`); `yellow` $\rightarrow$ kinh doanh vận tải (`KD`); `blue` $\rightarrow$ cơ quan/tổ chức nhà nước (`CQ`); `red` $\rightarrow$ quân đội (`QD`). Ký hiệu `CQ` được chọn để không trùng sê-ri `NN` (nước ngoài) của §3.4D.
* Màu của track là đa số có trọng số theo $\text{sharpness}$ trên $\ge$ `min_samples` ($3$) mẫu `!= unknown`; ngược lại `unknown`. Ở chế độ ảnh đơn (§4.3) dùng `min_samples_single_shot` ($1$). Độ chính xác được báo cáo riêng cho ban ngày/ban đêm (§7.1).

---

### 3.4. Module 3 — Đọc Ký tự (PP-OCRv5) & Gom phiếu Nghiêm ngặt

#### A. Mô hình và bộ ký tự

* **Mô hình:** `latin_PP-OCRv5_mobile_rec` fine-tune với từ điển biển số; suy luận chỉ dùng nhánh CTC, xuất sang ONNX (§8.1). Phụ thuộc PaddlePaddle chỉ có ở môi trường huấn luyện; **môi trường chạy không import PaddlePaddle**.
* **Bộ ký tự ($32$ lớp):** blank $= 0$; $1..31$ = `"0123456789ABCDEFGHKLMNPRSTUVXYZ"` (loại `I, J, O, Q, W`). Tệp từ điển `configs/training/plate_dict.txt` có đúng $31$ dòng; `use_space_char = false`. Đầu phân loại cuối được **khởi tạo lại** (khác từ điển gốc); các tầng còn lại giữ trọng số tiền huấn luyện.
* **Chuẩn hóa nhãn:** chữ hoa; bỏ dấu phân cách (`-`, `.`, khoảng trắng); `Đ → D`.
* **Đầu vào:** `rec_image_shape = [3, 48, 224]`; kiểu chuẩn hóa/thứ tự kênh **lấy từ sidecar** (§2.2), khớp với cấu hình suy luận của mô hình PaddleOCR đã xuất. Với chuỗi tối đa $L_{\max} = 10$ ký tự, CTC cần $T \ge 2L_{\max} + 1 = 21$ bước; số bước thực $T$ (đọc từ sidecar) PHẢI $\ge 21$, nếu không tăng chiều rộng lên $256$ khi xuất. Chiều rộng $W_{rec}$ này (mặc định $224$, hoặc $256$ nếu phải tăng) đọc từ sidecar; mọi chỗ khác trong tài liệu ghi $224$ hoặc $112$ là giá trị mặc định ứng với $W_{rec}$ và $W_{rec}/2$.
#### B. Chuẩn bị ảnh theo layout của M2, unwrap & suy luận theo lô

* **Chuẩn bị ảnh theo layout của M2:**
  * `plate_1line`: resize giữ tỉ lệ về chiều cao $48$, chiều rộng $\min(W_{rec},\ \text{round}(48\,w/h))$, đệm phải bằng $0$ trong không gian đã chuẩn hóa (quy ước của PP-OCR).
  * `plate_2line` (**unwrap**, `ocr_preprocess.py`): tính năng lượng đạo hàm ngang Sobel-X trung bình theo từng hàng, tìm cực tiểu trong dải $y \in [0.40h,\ 0.62h]$:
    $$y_{\text{split}} = \arg\min_{y \in [0.40h,\, 0.62h]} \frac{1}{w}\sum_{x=0}^{w-1} \left|\frac{\partial I}{\partial x}(y, x)\right|$$
    Cắt nửa trên `[0 : min(h, y_split+2)]`, nửa dưới `[max(0, y_split-2) : h]`; resize **mỗi nửa** về $(48, W_{rec}/2)$ bằng `INTER_CUBIC` rồi ghép ngang thành $(48, W_{rec})$.
  * **Đồng nhất train–serve:** dữ liệu huấn luyện M3 được sinh bằng **cùng hàm** `ocr_preprocess` (ảnh $48 \times 224$ đã unwrap, §6.3); PaddleOCR chỉ thấy ảnh đã chuẩn bị.
* **Suy luận theo lô** $B \le K$ trên plate worker.

#### C. Giải mã CTC và độ tin cậy

* **Greedy (mặc định):** `argmax` theo bước, gom ký tự liên tiếp trùng, bỏ blank. Bước giải mã chạy FP32.
* **Nguồn xác suất:** $p_i$ lấy theo `output.layout` trong sidecar (§2.2). `ctc_probs_NTC` (đầu ra đã qua softmax, trường hợp của mô hình PaddleOCR CTC xuất ONNX) được dùng **trực tiếp**, **không** softmax lại; chỉ với `ctc_logits_TNC` mới chạy softmax (FP32) theo trục lớp. `score_activation` PHẢI nhất quán với `layout` (§2.2); layout khác bị từ chối (`ContractMismatchError`).
* Hai độ đo luôn được tính: `ocr_conf_mean` $= \frac1n\sum p_i$ và `ocr_conf_min` $= \min_i p_i$ ($p_i$ là xác suất ký tự thứ $i$ được chọn). Trung bình che được một ký tự yếu, nên **điều kiện khóa dùng cả hai** (§3.4E).
* **Beam + luật (tùy chọn, mặc định tắt):** `m3.decoder = "beam_regex"`, beam $= 5$, chọn ứng viên xác suất cao nhất khớp `is_valid_vn_plate`. Chỉ bật mặc định sau ablation (§7.3).

#### D. Luật biển số Việt Nam (`plate/rules.py`, `plate_rules.json`)

Chuỗi `clean = re.sub(r"[^A-Z0-9]", "", raw.upper())` PHẢI qua `is_valid_vn_plate(clean)`, **là hàm duy nhất**, được gọi cả ở `pipeline.py` lẫn `PlateVoteAggregator.update()`. Đặt $L = \texttt{[ABCDEFGHKLMNPRSTUVXYZ]}$:

| Mẫu | Biểu thức | Ý nghĩa | Trạng thái |
| :--- | :--- | :--- | :--- |
| `T1` | `^[1-9][0-9]L{1,2}[0-9]{4,5}$` | Ô tô; xe máy cấp mới (2 chữ series); biển có series 2 chữ (LD, DA, …) | **Bật** |
| `T2` | `^[1-9][0-9](?:L\|MD)[0-9][0-9]{4,5}$` | Xe máy cũ (chữ + số), xe máy điện `MD` + số | **Bật** |
| `T3` | (ngoại giao `NG/QT/NN/CV`) | Ngoài phạm vi v3.0 (không có dữ liệu mẫu) | **Tắt** |
| `T4` | (quân đội/đặc thù) | Ngoài phạm vi v3.0 (không có dữ liệu mẫu) | **Tắt** |

* **Biển nhận diện nhưng không đọc (ngoại giao/nước ngoài):** biển của cơ quan đại diện ngoại giao, tổ chức quốc tế và tổ chức/cá nhân nước ngoài (Thông tư 24/2023/TT-BCA, Phụ lục 04; Thông tư 79/2024/TT-BCA) gồm **bốn nhóm**: ký hiệu địa phương ($2$ chữ số, vd. `80`), ký hiệu tên nước/tổ chức ($3$ chữ số), sê-ri (`NG`, `NN`, `CV`, `QT`) và thứ tự đăng ký ($2$ chữ số, `01`--`99`); thứ tự pháp lý là `80-441-NG-02`. Thứ tự các nhóm **trên mặt biển** (một dòng hay hai dòng; sê-ri đứng sau mã nước hay đứng liền sau mã địa phương) **PHẢI được xác nhận trên ảnh biển thật và hình vẽ trong phụ lục thông tư** trước khi phát hành; khi chưa xác nhận, bộ nhận diện chấp nhận **cả hai** thứ tự đọc. Với `S` $=$ `plate_rules.unsupported_series` (mặc định `NG|NN|CV`; `QT` không đọc được vì M3 loại `Q`, §3.4A, được giữ cho đầy đủ), mẫu `FOREIGN` là `^[1-9][0-9](?:[0-9]{3}(?:S)[0-9]{2}|(?:S)[0-9]{5})$`, tức `80441NG02` (thứ tự pháp lý) hoặc `80NG44102` (sê-ri liền sau mã địa phương); cả hai dài $9$ ký tự. Kiểm tra `unsupported_format` chạy **trước** khi khớp `T1/T2`: nếu `clean` khớp `FOREIGN`, chuỗi bị đánh dấu `unsupported_format`, ghi log `rejected_reason = "unsupported_format"` và không thành ứng viên phiếu. Dạng `80NG44102` cũng khớp `T1` (hai chữ cái + $5$ số) nên **bắt buộc** bị chặn trước; dạng `80441NG02` không khớp `T1/T2`, nếu không nhận diện sẽ chỉ bị ghi `no_template`, nên ở đó kiểm tra chỉ để log chính xác. **Rủi ro đã biết:** nếu có sê-ri nội địa hai chữ cái trùng `S` thì dạng `80NG44102` chặn nhầm; **cổng phát hành:** quét toàn bộ biển GT hợp lệ của `train` và `val`, không biển nội địa nào được bị gắn `unsupported_format` (§7.1). Sau đó, khi `T3`/`T4` tắt, chuỗi không khớp `T1/T2` bị từ chối với `rejected_reason = "no_template"`. **Giới hạn đã biết:** bộ ký tự M3 loại `Q` (§3.4A) nên không nhận ra biển `QT`; chuỗi đọc ra từ biển `QT` (nếu có) được luật xử lý như chuỗi thường và thường bị từ chối `no_template`.
* **Phạm vi bảo vệ của luật không tuyệt đối.** Chuỗi toàn số (ngày/giờ), chuỗi kiểu `LM3105`, `VX12345` (không có mã tỉnh dạng số đứng đầu) và `29AB123456` (6 chữ số) bị từ chối. Chuỗi hợp hình thức nhưng sai nội dung (ví dụ mã tỉnh không tồn tại như `10A12345`) vẫn lọt luật và được hạn chế thêm bằng: (i) kiểm tra mã tỉnh, (ii) tiên nghiệm theo loại xe, (iii) cổng độ tin cậy.
* **Kiểm tra mã tỉnh:** `province_codes` được dựng bởi `scripts/build_province_codes.py` từ bảng ký hiệu biển số theo Thông tư 51/2025/TT-BCA **hợp** các mã đã từng cấp (biển cũ vẫn lưu hành). `province_check` $\in \{\texttt{off}, \texttt{warn}, \texttt{strict}\}$: mặc định `warn` (nhận kèm log `province_unknown`); chuyển `strict` khi kiểm tra trên toàn bộ biển GT của `train` và `val` không có biển hợp lệ nào bị loại.
* **Tiên nghiệm theo loại xe (mềm, không loại bỏ):** định nghĩa `SHAPE_ONE_LETTER = ^\d{2}L\d{4,5}$`, `SHAPE_TWO_LETTER = ^\d{2}L{2}\d{4,5}$`, `SHAPE_MOTO_OLD =` mẫu `T2`. Cấu hình `class_template_prior`: `motorcycle` $\rightarrow \{\text{TWO\_LETTER},\ \text{MOTO\_OLD}\}$; `three_wheeler` $\rightarrow \{\text{ONE\_LETTER},\ \text{TWO\_LETTER},\ \text{MOTO\_OLD}\}$ (xe ba bánh có thể mang biển kiểu ô tô hoặc kiểu xe máy nên không phạt dạng nào trong ba dạng); các lớp còn lại $\rightarrow \{\text{ONE\_LETTER},\ \text{TWO\_LETTER}\}$. Nếu `clean` không khớp hình dạng nào trong tập ưu tiên của lớp xe **ổn định** của track, trọng số phiếu nhân $0.5$ (khóa `ocr_voting.prior_mismatch_mult`). Phân loại sai không làm mất biển hợp lệ, chỉ làm giảm sức nặng.
* **Hiển thị biển (`format_plate_display`, chỉ để vẽ; log giữ `clean`):** ô tô/series 2 chữ: `30K-123.45`, `30LD-123.45` (4 số: `51F-1234`); xe máy cũ: `29-B1 123.45`, `29-MD1 123.45`; xe máy cấp mới 2 chữ cái (loại xe ổn định là `motorcycle` và `clean` khớp `SHAPE_TWO_LETTER`): `29-AB 123.45` (4 số: `29-AB 1234`). `plate_display` là hàm thuần của (`plate_text`, loại xe ổn định hiện tại) và được **tính lại mỗi khung vẽ**, không đóng băng lúc khóa; `plate_text` và log không đổi.
  * **Chuỗi nhập nhằng.** Chuỗi 8 ký tự dạng `^\d{2}L\d{5}$` khớp đồng thời `T1` (ô tô một chữ cái, vd. `30K-123.45`) và `T2` (xe máy cũ 4 số, vd. `29-B1 1234`); chính chuỗi không phân biệt được hai dạng này. `format_plate_display` quyết định bằng loại xe **ổn định hiện tại**: thuộc `plate_rules.moto_old_display_classes` (mặc định `["motorcycle"]`) $\rightarrow$ `29-B1 1234`; ngược lại, kể cả `three_wheeler`, $\rightarrow$ `30K-123.45`. Chuỗi 9 ký tự `^\d{2}L\d{6}$` chỉ khớp `T2` nên luôn hiển thị theo xe máy cũ. Sê-ri `MD` chỉ dùng cho xe máy điện (§0.2) nên chuỗi có sê-ri `MD` luôn hiển thị theo `T2` bất kể loại xe (`29MD11234` $\rightarrow$ `29-MD1 1234`), dù nó cũng khớp `T1` hai chữ cái. Hệ quả: nhãn hiển thị có thể đổi khi `ClassStabilizer` đổi lớp; `plate_text` và log không đổi.
* Mọi chuỗi bị từ chối PHẢI được ghi log (`rejected_raw`, `rejected_reason`) để theo dõi độ phủ ngoài thực địa.

#### E. Bỏ phiếu có trọng số & Khóa sớm (`plate/voting.py`)

* **Cổng chất lượng** (PHẢI thỏa tất cả để thành ứng viên): `len(clean) >= 6`; `sharpness >= ocr_voting.min_sharpness` (mặc định $35.0$); `ocr_conf_mean >= 0.50`; `is_valid_vn_plate(clean)`; không `unsupported_format`.
* **Hiệu chuẩn ngưỡng độ nét:** `scripts/calibrate_sharpness.py` đặt `min_sharpness` $= P_{20}$ của độ nét trên các crop đọc đúng ở `val`, **tách theo thiết bị/ngày-đêm**, ghi vào profile thiết bị.
* **Phiếu độc lập:** phiếu chỉ được tính khi cách phiếu đã tính gần nhất của cùng track $\ge \text{vote\_min\_gap\_sec} = 0.10\text{ s}$ (theo dấu thời gian khung gốc), vì các khung liền kề gần như trùng ảnh.
* **Trọng số mỗi phiếu:** $w_{\text{vote}} = \text{ocr\_conf\_mean} \times \min(\text{sharpness}/\text{sharp\_weight\_norm},\ \text{sharp\_weight\_cap}) \times \text{prior\_mult}$ (`sharp_weight_norm` $= 100$, `sharp_weight_cap` $= 2.5$). $W(c)$ là tổng $w_{\text{vote}}$ của ứng viên $c$; mỗi track giữ tối đa $8$ ứng viên có $W$ cao nhất.
* **Điều kiện khóa sớm** (PHẢI thỏa đồng thời): (1) `clean` có $W$ cao nhất; (2) `votes >= 3` (phiếu độc lập); (3) trung bình `ocr_conf_mean` của các phiếu của `clean` $\ge 0.85$; (4) trung bình `ocr_conf_min` của các phiếu của `clean` $\ge 0.70$; (5) **biên độ** $W(\text{top-1}) \ge 1.5 \cdot W(\text{top-2})$ (thỏa nếu chưa có ứng viên thứ hai); (6) không có track **khác** đang sống đã khóa đúng `clean` đó (luật *duy nhất chuỗi khóa* bên dưới).
* Sau khi khóa: `track_id` vào `locked_ids`, ngừng M2/M3 cho track; lưu `lock_evidence = {votes, avg_mean, avg_min, W_top1, W_top2, first_vote_ts, lock_ts}`; phát `PlateLockEvent`.
* **Duy nhất chuỗi khóa** (chống hai track cùng khóa một biển). Trong các track đang sống, mỗi `plate_text` được khóa bởi **tối đa một** track.
  * Ứng viên $c$ của track $B$ **không đủ điều kiện** (không khóa, không hiển thị) khi có track $A \ne B$ đang sống đã khóa `c`. Tại thời điểm $A$ khóa `c`, $W(c)$ đã tích lũy ở mọi track khác bị xóa; từ đó quan sát của track khác có `clean = c` bị loại với `rejected_reason = "dup_locked_text"`, không tạo phiếu và **tính vào `miss_streak`** của track đó.
  * Hai track cùng đủ điều kiện khóa `c` trong một lần áp quan sát: khóa track có $W(c)$ lớn hơn; hòa thì track có `first_vote_ts` sớm hơn.
  * Điều kiện là một **vị từ** trên tập track đang sống (không có cờ cấm riêng): khi $A$ bị hủy hoặc bị mở khóa (audit), `c` lại đủ điều kiện cho track khác.
  * Lý do: cùng một chuỗi biển trên hai track đang sống đồng thời hoặc là một xe bị tách track (re-ID ngoài phạm vi v3.0) hoặc là đọc nhầm; cả hai trường hợp đều không xứng đáng một khóa thứ hai. Giới hạn: nếu $A$ khóa nhầm biển của xe kề bên thì chủ thật bị chặn tới khi $A$ bị hủy hoặc mở khóa; rủi ro này được đo bằng Wrong-Lock Rate (§7.1).
* **Kiểm tra lại sau khóa (tùy chọn, mặc định tắt `audit_interval_sec = 0`):** khi bật, mỗi khoảng đó track đủ điều kiện được chạy thêm một lượt M2+M3; kết quả hợp lệ khác chuỗi khóa là *phiếu phản chứng*, trùng là *phiếu xác nhận*. Mở khóa khi $\ge$ `audit_unlock_min_votes` ($3$) phiếu phản chứng độc lập có tổng $W$ vượt $W$ của chuỗi khóa.
* **Hiển thị trước khi khóa:** chuỗi hiển thị là ứng viên $W$ cao nhất, chỉ đổi khi $W(\text{mới}) \ge 1.2 \cdot W(\text{đang hiển thị})$.
* **Vòng đời bộ nhớ:** `on_track_removed(tid)` xóa mọi phiếu và mục `locked_ids`.
* Nhận diện lại xe sau khi mất track (re-ID) không thuộc v3.0; chuỗi biển khóa trong log là khóa để hậu xử lý gom nhóm (Phụ lục B).

---

## 4. Tầng Hiển thị & Giao diện Dòng lệnh

### 4.1. Hợp đồng hiển thị (`visualize.py`)

* **Cổng hiển thị.** Một phương tiện được **vẽ** khi ở trạng thái *hiển thị*, bật khi khung hiện tại thỏa một trong hai: (a) có `plate_box_xyxy` với `plate_det_conf >= display_min_plate_conf` ($0.50$) và đã đạt `display_min_plate_hits` ($2$) lần M2 thấy biển trong đời track; (b) có `plate_text` hợp chuẩn.
  * **Hysteresis:** đã hiển thị thì tiếp tục vẽ thêm `display_hold_sec = 1.0 s` sau khung thỏa cuối, hoặc đến khi track bị hủy/quá `max_coast_sec`. Track đã khóa được vẽ suốt đời track.
  * Giá trị $0.50$ và $2$ cao hơn mức tối thiểu có chủ đích: một dương tính giả đơn lẻ của M2 không đủ để "bật" một xe giả.
* **Nhãn:** `"{loại xe} {chuỗi biển hiển thị}"`, thêm hậu tố `[OK]` khi đã khóa; khi chưa có chuỗi biển chỉ hiển thị loại xe. Loại xe lấy từ `ClassStabilizer` (§3.1D). Khi có màu biển: thêm ký hiệu loại hình sử dụng (`DS`, `KD`, `CQ`, `QD`) nhỏ cạnh nhãn.
* **Màu (BGR):**
  * **Xanh lá `(40, 200, 40)`:** đã khóa.
  * **Hổ phách `(0, 200, 255)`:** đang gom phiếu, đã có chuỗi hợp chuẩn.
  * **Xám `(180, 180, 180)`:** định vị được biển nhưng chuỗi OCR chưa qua cổng.
  * **Xanh dương `(255, 140, 0)`:** khung biển (nét $2\text{ px}$; $1\text{ px}$ nếu `plate_box_is_estimated`).
  * **Xám đậm `(110, 110, 110)`:** chỉ ở `--debug-draw-all`, nhãn `#<track_id> <loại xe>`.
* **Khung biển sau khóa:** M2 không còn chạy, nên `plate_box_xyxy` được **chiếu lại mỗi khung** từ `plate_box_rel` lên box tham chiếu hiện tại $B_{\text{ref}}'$ (§3.3) --- $y_{2,\text{raw}}$ của phát hiện fresh; khi coast lấy $y_2' + (y_{2,\text{raw}} - y_2)$ của lần fresh gần nhất; kết quả kẹp trong khung hình --- **không** dùng box xe đã kẹp đáy, rồi đặt `plate_box_is_estimated = True`. Với track chưa khóa, khung biển đo trực tiếp gần nhất cũng được chiếu lại mỗi khung theo cách đó trong `plate_box_ttl_sec = 0.5 s` (cờ vẫn `False` vì còn là phép đo trực tiếp); hết hạn mà M2 không cập nhật thì bỏ khung biển.
* **Chống đè nhãn:** giữ danh sách hình chữ nhật nhãn đã vẽ; đặt mặc định `label_y = max(y1 - 6, th + 6)`; **lặp** tối đa `max_label_iter = 8` lần: nếu giao cắt thì dịch xuống `ly2 + th + 8` rồi kiểm tra lại với **toàn bộ** nhãn; sau mỗi bước kẹp trong khung hình; nếu vẫn va chạm, đặt nhãn **bên trong** đỉnh box xe. Mọi biến PHẢI được khởi tạo trước vòng lặp.
* **HUD (góc trên-trái):** `FPS` (EMA $\alpha = 0.1$, tốc độ xử lý), `Frame`, `Tracks`, `Locked`, `Dropped` (nguồn trực tiếp), `Tier`.
* **Hiệu năng vẽ:** vẽ chạy trên khung đầu ra và PHẢI nằm trong ngân sách $3\text{ ms}$ cùng với voting (§1.4); khi `--no-video` hoặc không có `--show` thì bỏ qua hoàn toàn.

### 4.2. Giao diện dòng lệnh (`cli.py`, lệnh `edge-alpr`)

| Nhóm | Tùy chọn |
| :--- | :--- |
| Nguồn | `--source` (ảnh `.jpg/.png`; video `.mp4/.avi`; chỉ số webcam; URL `rtsp://`, `http(s)://`; chuỗi GStreamer) |
| Mô hình | `--models-dir` (mặc định `weights/`), `--backend {auto,trt,rknn,onnx}`, `--precision {fp16,int8,fp32}` |
| Cấu hình | `--config-dir` (mặc định `configs/`), `--tier {A,B,C}`, `--profile <device_id>` |
| Đầu ra | `--output-dir` (mặc định `reports/`), `--output-json PATH` (JSON Lines, mỗi dòng một `FrameAlprResult`), `--no-video` |
| Hiển thị/gỡ lỗi | `--show`, `--max-frames`, `--debug-draw-all`, `--log-level` |
| Hiệu năng | `--bench` (chạy tập khung cố định, báo cáo $p_{50}/p_{95}/p_{99}$ theo giai đoạn, FPS, bộ nhớ; xem §8.5) |
| Riêng tư | `--blur-plates`, `--no-plate-log` |

* `--backend auto` chọn theo thiết bị (TensorRT trên Jetson, RKNN trên Rockchip, ONNX Runtime còn lại); engine được nạp từ `weights/engines/<device_id>/` hoặc dựng lần đầu bằng `scripts/build_engine.py` (§8.2).
* **Mã thoát:** `0` thành công; `2` đối số sai; `3` lỗi cấu hình/hợp đồng/checksum; `4` không mở được nguồn; `5` lỗi suy luận khi chạy.

| Tình huống | Hành vi |
| :--- | :--- |
| Thiếu ONNX/engine hoặc dựng engine thất bại | Mã thoát `3`, nêu rõ module và đường dẫn |
| Sidecar lệch hợp đồng (`class_names`, `input_hw`, `charset`, hình dạng tensor) | `ContractMismatchError`, mã thoát `3` |
| Khung rỗng/giải mã lỗi | Bỏ khung, tăng `decode_errors`; thoát mã `4` nếu quá `max_decode_errors = 30` khung liên tiếp |
| Hết bộ nhớ khi chạy | Giải phóng cache, thử lại một lần; nếu vẫn lỗi, thoát mã `5`. Không tự đổi thiết bị giữa chừng |
| Plate worker ném lỗi ở một ROI | Bỏ ROI, ghi log, tiếp tục; vòng chính **không bao giờ** bị chặn bởi plate worker |
| Plate worker nghẽn (hàng đợi đầy bởi các track khác) | Áp chính sách §1.5: loại job có `s_prio` thấp nhất (đuổi job cũ hoặc từ chối job mới), tăng `queue_evictions` hoặc `queue_rejections` (và `worker_overruns`). Thay job cùng `track_id` là bình thường, chỉ tăng `same_track_replacements` |

### 4.3. Chế độ ảnh đơn (single-shot)

Với ảnh tĩnh, tracker không có lịch sử nên `min_hits = 3` và khóa $\ge 3$ phiếu không thể thỏa. Do đó:

* Bỏ tracker: sau M1 + guardrail, mỗi phát hiện là một pseudo-track (`track_id` = chỉ số). Loại xe lấy trực tiếp từ lớp thô.
* Chọn tối đa `single_image_max_k = 4` phát hiện theo $S_{\text{prio}}$ qua cùng cổng kích thước; chạy M2 $\rightarrow$ M3 **đồng bộ** (không dùng plate worker).
* Vẫn áp dụng cổng chất lượng và luật (§3.4E). Kết quả hợp lệ hiển thị màu **hổ phách**; **không bao giờ khóa**. JSON ghi `is_locked = false`, `single_shot = true`.
* Chống gán trùng (§3.3) áp dụng giữa các quan sát cùng ảnh; luật *duy nhất chuỗi khóa* (§3.4E) không áp dụng vì không có khóa.
* Màu biển (§3.3) lấy từ một mẫu duy nhất (`m2.plate_color.min_samples_single_shot = 1`) nên độ tin cậy thấp hơn chế độ video; ban đêm vẫn là `unknown` theo ngưỡng $\bar{V}$.
* Cổng hiển thị (§4.1, điều kiện a) dùng `display_min_plate_hits_single_shot` ($1$) thay cho `display_min_plate_hits`, vì ảnh đơn chỉ có một lần M2 thấy biển; `display_min_plate_conf` vẫn áp dụng. Biển định vị được nhưng chuỗi OCR chưa qua cổng được vẽ khung xám.

---

## 5. Hợp đồng Dữ liệu Trao đổi

### 5.1. Cấu trúc dữ liệu (`types.py`, xuất ra từ `pipeline.py`)

* **`TrackedPlateResult`:**
  * Định danh/hình học: `track_id`, `vehicle_box_xyxy` (đã kẹp), `vehicle_y2_raw`, `touched_bottom`, `is_coasting`, `time_since_update_sec`.
  * **Phân loại xe:** `vehicle_class` (`str`, một trong 6 lớp), `class_conf` (`float`), `class_raw` (lớp thô của khung hiện tại).
  * Biển số: `plate_text` (`clean`), `plate_display`, `is_locked`, `votes`, `lock_evidence`, `plate_layout` (`"plate_1line"`\|`"plate_2line"`\|`None`), `unsupported_format` (`bool`).
  * Khung biển: `plate_box_xyxy`, `plate_box_is_estimated`, `plate_det_conf`.
  * OCR: `ocr_conf_mean`, `ocr_conf_min`, `sharpness`.
  * **Thuộc tính phụ:** `plate_color` (`white`\|`yellow`\|`blue`\|`red`\|`unknown`), `usage_category`.
* **`FrameAlprResult`:** `frame_idx`, `timestamp_sec`, `vehicles: list[TrackedPlateResult]`, `priority_track_ids`, `events: list[PlateLockEvent]`, `single_shot`; các bộ đếm tích lũy từ đầu phiên `dropped_frames`, `cmc_fail_count`, `same_track_replacements`, `queue_evictions`, `queue_rejections`, `worker_overruns` ($=$ `queue_evictions` $+$ `queue_rejections`, §1.5); và `timing_ms`:
  * khóa vòng chính (luôn có giá trị): `capture`, `preprocess`, `m1`, `postprocess`, `cmc`, `tracker`, `vote_apply`, `render`, `total`;
  * khóa plate worker: `queue_wait`, `m2`, `unwrap`, `m3`, `worker_total`, kèm `plate_obs_count` (`int`, số `PlateObservation` được áp ở khung này);
  * **quy tắc gom** (PHẢI): `plate_obs_count == 0` $\Rightarrow$ năm khóa worker là `null` (**không** phải $0$, để các phân vị $p_{50}/p_{95}/p_{99}$ ở §8.5 chỉ tính trên khung có phiếu); `plate_obs_count >= 1` $\Rightarrow$ mỗi khóa là **max** của giá trị đó trên các `PlateObservation` được áp ở khung này (không cộng, vì các phiếu cùng lô dùng chung thời gian lô, xem định nghĩa ở `PlateObservation`). Các khóa worker mô tả phiếu **được nhận ở khung này** (trễ $\approx 1$--$2$ khung so với khung đã gửi job), không phải việc của khung đang xử lý.
* **`RoiJob`** (vòng chính $\rightarrow$ plate worker): `track_id`, `ts`, `s_prio` ($S_{\text{prio}}$ của track tại `ts`, §3.2D; dùng cho chính sách hàng đợi §1.5), `roi_bgr` (bản sao, độ phân giải nguồn), `roi_origin` $(r_{x1}, r_{y1})$, `vehicle_box_xyxy` (đã kẹp, tại `ts`), `vehicle_y2_raw`, `vehicle_class` (loại xe ổn định tại `ts`).
* **`PlateObservation`** (plate worker $\rightarrow$ vòng chính): `track_id`, `ts`, `plate_box_xyxy`, `plate_box_rel`, `plate_det_conf`, `plate_layout`, `raw_text`, `clean`, `ocr_conf_mean`, `ocr_conf_min`, `sharpness`, `plate_color`, `rejected_reason` và `timing_ms`.
  * **Khi M2 không thấy biển hợp lệ** (hoặc tâm biển nằm ngoài box xe, §3.3): mọi trường từ `plate_box_xyxy` đến `plate_color` (gồm cả `raw_text`, `clean`, `ocr_conf_mean`, `ocr_conf_min`, `sharpness`) là `None`; `rejected_reason` là `"no_plate"` hoặc `"center_outside_vehicle"`; `timing_ms` vẫn được điền; vòng chính tính vào `miss_streak`.
  * `rejected_reason` $\in$ {`None` (hợp lệ), `no_plate`, `center_outside_vehicle`, `unsupported_format`, `no_template`, `province_unknown` (chỉ khi `province_check = strict`), `quality_gate`} do plate worker gán; vòng chính gán thêm `dup_plate_box` (§3.3) và `dup_locked_text` (§3.4E) khi áp phiếu. Mọi giá trị khác `None` PHẢI được ghi log cùng `rejected_raw` (§3.4D).
  * `timing_ms` gồm `queue_wait`, `m2`, `unwrap`, `m3`, `worker_total` (đơn vị ms):
    * `queue_wait`: từ lúc job được đưa vào hàng đợi (job thay thế cùng `track_id` tính từ lúc thay) đến lúc worker lấy lô chứa job đó;
    * `m2`, `unwrap`, `m3`: thời gian **tường (wall-clock) của cả lô**, không chia cho $B$, nên mọi phiếu cùng lô mang cùng giá trị; `unwrap` gồm cả bước chuẩn bị ảnh của `plate_1line`;
    * `worker_total`: từ lúc worker lấy lô khỏi hàng đợi đến lúc phát `PlateObservation`; **bao gồm** tiền xử lý ROI/letterbox, giải mã M2, cắt biển, độ nét, màu biển, giải mã CTC và luật VN (§3.4D), nên luôn $\ge$ `m2 + unwrap + m3`. Vòng chính **không** tự cộng các thành phần để suy ra tổng.
* Bản JSON Lines chứa toàn bộ trường trên; chuỗi biển bị lược khi `--no-plate-log`.

### 5.2. Giao diện suy luận (`inference/backend.py`)

Mọi bộ phát hiện/nhận dạng chạy qua một giao diện trừu tượng để thay runtime (TensorRT, RKNN, ONNX Runtime) mà không đổi các module sau:

```python
class InferenceBackend(Protocol):
    def load(self, artifact_path: str, meta: ModelMeta) -> None: ...
    def warmup(self, n: int) -> None: ...
    def run(self, batch: np.ndarray) -> np.ndarray: ...   # đầu ra thô theo `meta.output`
    def close(self) -> None: ...

class Detector(Protocol):
    def preprocess(self, frame_full: np.ndarray) -> tuple[np.ndarray, LetterboxInfo]: ...
    def decode(self, raw: np.ndarray, lb: LetterboxInfo) -> list[Detection]: ...
```

Bộ giải mã đầu ra (`decode`) PHẢI đọc `output.layout` từ sidecar và từ chối layout không hỗ trợ.

---

## 6. Dữ liệu & Huấn luyện

### 6.1. Manifest và yêu cầu dữ liệu tối thiểu

Mỗi tập dữ liệu có manifest ghi: nguồn, `group_id`, thiết bị, điều kiện (ngày/đêm/mưa/ngược sáng), độ phân giải/FPS, số khung, phiên bản nhãn, SHA-256; được tham chiếu bởi `train_meta` của mô hình. Số liệu tối thiểu để nghiệm thu:

| Tập | Yêu cầu tối thiểu (`train`) |
| :--- | :--- |
| **M1 (xe)** | $\ge 25{,}000$ khung, $\ge 200{,}000$ hộp; mỗi lớp $\ge 4{,}000$ hộp (`three_wheeler` $\ge 2{,}000$); ban đêm $\ge 25\%$, mưa/ướt $\ge 10\%$, ngược sáng $\ge 10\%$; $\ge 3$ mẫu thiết bị; $\ge 3$ tỉnh/thành; có clip nền thuần túy không xe (hard negatives) $\ge 2$ giờ |
| **M2 (biển)** | $\ge 30{,}000$ hộp biển trên ROI; $\ge 40\%$ biển có chiều rộng nguồn $< 45\text{ px}$; cân bằng `plate_1line`/`plate_2line` theo thực tế ($\ge 25\%$ mỗi lớp) |
| **M3 (đọc)** | $\ge 80{,}000$ crop từ $\ge 25{,}000$ biển duy nhất (dữ liệu tổng hợp $\le 30\%$ của `train`, $0\%$ của `val`/`test`); mỗi ký tự $\ge 3{,}000$ lần xuất hiện; biển 2 dòng $\ge 50\%$ |
| **Đánh giá (`test`)** | M1 $\ge 3{,}000$ khung từ $\ge 40$ video; E2E $\ge 60$ clip, $\ge 800$ biển GT duy nhất |

### 6.2. Ontology & hướng dẫn gán nhãn

* **M1:** 6 lớp theo §3.1A. Hộp bao phần nhìn thấy của xe; xe máy bao cả người lái và hàng hóa cồng kềnh sát thân; xe bị cắt bởi biên ảnh gán phần nhìn thấy; vật thể nhỏ hơn $0.02W$ chiều rộng được đánh dấu *ignore* (không đưa vào loss). Xe che khuất $> 70\%$ đánh dấu *ignore*. Hai người gán nhãn độc lập trên $5\%$ mẫu, độ nhất quán lớp (Cohen's $\kappa$) $\ge 0.85$.
* **M2:** hộp sát biển; lớp `plate_1line`/`plate_2line` theo hình thức vật lý của biển; cờ `readable` do người gán nhãn đánh dấu (dùng cho định nghĩa GT plate, §7.1).
* **M3:** chuỗi biển theo chuẩn hóa nhãn (§3.4A); crop gốc được lưu cùng nhãn.

### 6.3. Tương thích train–serve (bắt buộc)

* **Dữ liệu M2** được **sinh trước dưới dạng ảnh ROI $320 \times 320$** bằng `scripts/make_m2_dataset.py`, dùng đúng hàm `extract_plate_search_roi` + letterbox của suy luận và `roi.per_class` (§2.1). Hộp xe đầu vào là hỗn hợp: (a) hộp GT có nhiễu (dịch tâm $\pm 10\%$, co giãn $\pm 15\%$), (b) hộp dự đoán của M1 trên `train`, (c) hộp bị kẹp đáy ở $y_{\text{hood}}$. Nhờ vậy M2 thấy đúng phân phối ROI lúc chạy (box tracker nhiễu, ROI nhỏ phóng to nhiều lần).
* **Dữ liệu M3** được sinh bằng `scripts/make_m3_dataset.py`, dùng đúng hàm `ocr_preprocess` (§3.4B): crop biển từ GT có nhiễu và từ dự đoán M2 $\rightarrow$ unwrap nếu `plate_2line` $\rightarrow$ ảnh $48 \times 224$. Tăng cường mức ảnh thô **trước** unwrap: motion blur ($k \in [3, 9]$), nén JPEG ($q \in [30, 90]$), nhiễu Gauss, thay đổi gamma, phối cảnh nhẹ.
* Quy tắc letterbox/chuẩn hóa ở huấn luyện và suy luận là một, lấy từ sidecar (§2.2).
* Hiệu chuẩn ngưỡng (độ nét, độ tin cậy) và chọn điểm dừng chỉ dùng `val`.

### 6.4. Công thức huấn luyện khởi điểm

Là cấu hình khởi điểm; mọi giá trị nằm trong `configs/training/` và được ghi vào `train_meta`. PHẢI cố định phiên bản thư viện huấn luyện trong `requirements-train.txt`.

| Tham số | M1 (xe, YOLO11n) | M2 (biển, YOLO11n) |
| :--- | :--- | :--- |
| Khởi tạo | `yolo11n.pt` (COCO) | `yolo11n.pt` (COCO) |
| `nc` / lớp | $6$ | $2$ |
| `imgsz` | $640$ (suy luận letterbox $640 \times 384$; kiểm định ở cùng điều kiện) | $320$ (ảnh ROI đã sinh sẵn) |
| `epochs` / `patience` | $150$ / $30$ | $120$ / $25$ |
| `batch` | $64$ | $128$ |
| Tối ưu | AdamW, `lr0 = 0.001`, `lrf = 0.01`, `cos_lr`, `warmup_epochs = 3`, `weight_decay = 5e-4` | giống M1 |
| `close_mosaic` | $15$ | $15$ |
| Tăng cường | `mosaic = 1.0`, `mixup = 0`, `hsv_h = 0.015`, `hsv_s = 0.6`, `hsv_v = 0.5`, `degrees = 3`, `translate = 0.1`, `scale = 0.5`, `fliplr = 0.5`, `flipud = 0` | `mosaic = 0.5`, `hsv_v = 0.5`, `degrees = 5`, `perspective = 8e-4`, `scale = 0.4`, `fliplr = 0` (giữ hình dạng ký tự), thêm motion blur/JPEG/nhiễu |
| Trọng số loss | `cls = 1.0` (tăng từ mặc định để giảm nhầm `car`/`van_pickup`, `truck`/`bus`), `box = 7.5`, `dfl = 1.5` | mặc định |
| Cân bằng lớp | lặp ảnh theo *repeat-factor* $r_c = \max(1, \sqrt{0.1 / f_c})$ ($f_c$ là tần suất ảnh chứa lớp $c$) | không |
| Tái lập | `seed = 0`, `deterministic = true`, `amp = true` | giống M1 |

**M3 (PaddleOCR, fine-tune `latin_PP-OCRv5_mobile_rec`):** `character_dict_path = configs/training/plate_dict.txt` ($31$ ký tự), `use_space_char = false`, `max_text_length = 10` ($= L_{\max}$, §3.4A), `rec_image_shape = [3, 48, 224]`, khởi tạo từ trọng số `latin_PP-OCRv5_mobile_rec` (khởi tạo lại đầu cuối), `epoch_num = 100`, tối ưu Adam `lr = 5e-4` lịch cosine có warmup $2$ epoch, `batch = 256`; tăng cường trực tuyến của PaddleOCR bật ở mức nhẹ vì dữ liệu đã được tăng cường ngoại tuyến. Chọn điểm dừng theo Exact Plate Accuracy trên `val`. Tên khóa theo cấu hình PaddleOCR 3.x; PHẢI đối chiếu phiên bản đã khóa trong `requirements-train.txt`.

### 6.5. Quy tắc chống rò rỉ dữ liệu

Khung dashcam liên tiếp tương quan rất cao, nên **cấm chia ngẫu nhiên theo khung**:

1. **Chia theo nhóm (`group_id`).** Mọi khung cùng `group_id` thuộc đúng một tập. Có metadata thì `group_id` $=$ `(route_id, recording_date, device_id)` để tránh rò rỉ qua bối cảnh; không có thì dùng `video_id`/`trip_id` và ghi rõ rủi ro còn lại trong báo cáo.
2. **Giao thức chia (`scripts/make_splits.py`):** tỉ lệ `train/val/test = 70/15/15`, `seed` cố định; **phân tầng** theo ngày/đêm, mưa/khô, ngược sáng, thiết bị (dùng bộ chia có nhóm và phân tầng); mỗi tầng ở `test` có $\ge 3$ video; kết quả đóng băng thành `data/splits/split_vN.json` kèm SHA-256 và được tham chiếu bởi `train_meta`. Tập `test` chỉ dùng cho báo cáo cuối.
3. **Cách ly chéo giữa 3 module:** ROI/crop huấn luyện M2/M3 chỉ sinh từ `train` của M1; `val`/`test` của M2/M3 sinh từ `val`/`test` của M1. Biển trong `test` của M3 đến từ `group_id` và phương tiện chưa từng xuất hiện ở `train` của cả 3 module.
4. **Kiểm tra trùng lặp (`scripts/check_leakage.py`, chạy trong CI):** SHA-256 chỉ bắt ảnh trùng từng byte nên PHẢI dùng thêm **perceptual hash** (pHash/dHash), khoảng cách Hamming $\le 6$ giữa các cặp ảnh khác tập là rò rỉ; chuẩn hóa chuỗi biển và coi mỗi chuỗi là một nhóm — chuỗi xuất hiện ở cả `train` và `val`/`test` thì chuyển cả nhóm về `train`. Trong `train`, lấy mẫu khung cách nhau $\ge 0.5\text{ s}$ hoặc loại trùng bằng pHash.
5. **Nhân quả:** tracker và voter chỉ dùng thông tin từ $t - k$ đến $t$; bộ đánh giá cấm làm mượt hai chiều khi báo cáo chỉ số.
6. **Dữ liệu tổng hợp** chỉ ở `train`.

---

## 7. Bộ Độ đo Đánh giá & Tiêu chuẩn Kiểm thử

### 7.1. Chỉ số đánh giá và ngưỡng nghiệm thu `[ĐO]`

Các ngưỡng là **mục tiêu thiết kế ban đầu**; nếu baseline thực tế lệch xa, việc đổi ngưỡng PHẢI ghi vào `CHANGELOG.md` kèm lý do. Mọi số liệu đo trên tập `test` theo §6.5.

| Tầng | Chỉ số | Ngưỡng nghiệm thu |
| :--- | :--- | :--- |
| **M1 — phát hiện** | $\text{mAP}@50$ / $\text{mAP}@50{:}95$ (đo ở letterbox $640 \times 384$) | $\ge 0.85$ / $\ge 0.60$ |
| | $\text{AP}@50$ từng lớp | $\ge 0.75$ (`three_wheeler` $\ge 0.65$) |
| | Recall trên xe ưu tiên ($w/W \ge 0.08$), **tách theo `touched_bottom`** | $\ge 0.92$ ở cả hai nhóm |
| **M1 — phân loại** | Nhầm lẫn `car` $\leftrightarrow$ `van_pickup` / `truck` $\leftrightarrow$ `bus` (tỉ lệ GT bị gán sang lớp kia) | $\le 12\%$ / $\le 10\%$ |
| | **Cấp track** (sau `ClassStabilizer`): accuracy / macro-F1 | $\ge 0.90$ / $\ge 0.85$ |
| **Tracking** | $\text{IDF1}$ trên xe ưu tiên; ID switches mỗi phút | $\ge 0.80$; $\le 2.0$ |
| **M2 — biển** | $\text{mAP}@50$ trên ROI sinh từ **box tracker thật** | $\ge 0.95$ |
| | Plate Recall trên `priority_tracks` (biển GT đọc được), **tách theo `touched_bottom`** | $\ge 0.90$ |
| | Độ chính xác `layout` (`plate_1line`/`plate_2line`) | $\ge 0.97$ |
| | Màu biển (ban ngày; ban đêm báo cáo riêng) | $\ge 0.90$ |
| **M3 — đọc** | Exact Plate Accuracy (biển cao $\ge 30\text{ px}$), tính **theo biển duy nhất** | $\ge 0.92$ |
| | $\text{CER}$; độ chính xác biển 2 dòng; ECE của độ tin cậy | $\le 1.5\%$; $\ge 0.90$; $\le 0.05$ |
| | Đường cong CER theo chiều cao biển (px) | Báo cáo (không có ngưỡng) |
| **E2E** | Lock Rate | $\ge 0.80$ |
| | Locked Plate Accuracy ($= 1 - $ Wrong-Lock Rate) | $\ge 0.98$ |
| | Time-to-Lock | trung vị $\le 1.2\text{ s}$; $p_{90} \le 3.0\text{ s}$ |
| | FPR nền tĩnh: hiển thị giả; khóa giả | $\le 1.0$/giờ; $\le 0.2$/giờ |
| | Số lần `dup_locked_text` mỗi giờ; số biển GT nội địa hợp lệ bị gắn `unsupported_format` | Báo cáo; $0$ |
| **Hiệu năng** | Theo bảng §1.4 cho từng Tier | Theo §1.4 |

**Định nghĩa E2E.** Đơn vị đếm là **biển GT đọc được**: biển của một xe thật, cao $\ge$ `gt_min_plate_h_px` ($24\text{ px}$ ở nguồn) và được đánh dấu `readable`.

* **Lock Rate** $=$ số biển GT được khóa đúng một track / số biển GT đủ điều kiện.
* **Locked Plate Accuracy** $=$ số khóa đúng chuỗi / số lần khóa. Hai chỉ số này PHẢI luôn báo cáo **cùng nhau** (chỉ báo độ chính xác sẽ đạt $100\%$ nếu không khóa gì).
* **Time-to-Lock:** từ khung đầu tiên biển GT đủ điều kiện đến sự kiện khóa; biển không bao giờ được khóa tính kiểm duyệt (censored), không bị loại.
* **FPR nền tĩnh:** số lần *hiển thị giả* (vẽ một xe/biển nhưng không có xe thật) và *khóa giả* (khóa trên không-biển) mỗi giờ video nền thuần túy hoặc đoạn không xe.

### 7.2. Kiểm thử tự động (`tests/`)

`pytest` chạy bằng dữ liệu tổng hợp; test đơn vị mặc định hoàn thành $< 2\text{ s}$ tổng; marker `slow` (chậm), `gpu`, `edge` (cần phần cứng đích).

* **Luật biển số:** bảng `tests/data/plates_positive.csv`/`plates_negative.csv`; dương tính cho ô tô, xe máy cũ, xe máy cấp mới (2 chữ), xe máy điện `MD`, rơ-moóc; âm tính gồm `LM310P8`, `0110410`, chuỗi toàn số, chuỗi chứa `I/O/Q/W`, `29AB123456`, mã tỉnh sai ở chế độ `strict`; biển ngoại giao/nước ngoài phải bị gắn `unsupported_format` (không thành phiếu, không khóa) ở cả hai thứ tự đọc: `80441NG02`/`80441NN02`/`80441CV02` và `80NG44102`/`80NN44102`/`80CV44102`. `pipeline.py` và `PlateVoteAggregator` dùng **cùng một hàm**. `format_plate_display` đúng cho từng dạng, gồm chuỗi nhập nhằng: `29B11234` $\rightarrow$ `29-B1 1234` khi loại xe ổn định là `motorcycle` và $\rightarrow$ `29B-112.34` khi là `car`/`three_wheeler`; `29MD11234` $\rightarrow$ `29-MD1 1234` ở mọi loại xe.
* **Voter:** khóa đúng khi đủ phiếu **độc lập**; không khóa trong khoảng `vote_min_gap_sec`; không khóa khi thiếu biên độ hoặc `avg_min` thấp; tiên nghiệm theo lớp xe chỉ giảm trọng số, không loại; `on_track_removed` xóa sạch; **duy nhất chuỗi khóa:** hai track không bao giờ cùng khóa một `plate_text`, track khóa sau bị loại ứng viên đó với `dup_locked_text`, và ứng viên trở lại đủ điều kiện khi track khóa bị hủy; **chống gán trùng:** quan sát thua tính `miss_streak` (`dup_plate_box`), quan sát thắng vô hiệu box đo trực tiếp của track kia.
* **Tiền xử lý M3:** `unwrap` cho ra $(48, 224, 3)$; $y_{\text{split}} \in [0.40h, 0.62h]$; biển 1 dòng đệm phải đúng; cùng hàm với bộ sinh dữ liệu huấn luyện.
* **M1/M2 hậu xử lý:** giải mã đúng với tensor tổng hợp $(1, 10, 5040)$ và $(B, 6, 2100)$; letterbox thuận/nghịch cho $16{:}9$ và $4{:}3$; thứ tự guardrail; `y2_raw` giữ nguyên sau kẹp; NMS không phân biệt lớp.
* **ClassStabilizer:** không nhấp nháy với chuỗi nhiễu; chỉ đổi khi vượt `switch_ratio`.
* **Tracker (quỹ đạo tổng hợp):** ID giữ qua rung lắc; hai vật thể cắt nhau không hoán ID; **phạt lớp** ngăn xe máy chiếm ID ô tô; `base_min` chặn cặp nhờ OCM; cùng quỹ đạo theo giây ở $10$/$15$/$30$ FPS hủy track cùng thời điểm ($\pm 1$ khung); track chưa xác nhận bị hủy ngay; `m1_stride > 1` không tính là mất khớp.
* **CMC:** thất bại $\rightarrow$ ma trận đơn vị + `cmc_fail_count`; ba chế độ chạy được; mặt nạ theo `hood_cutoff_ratio`.
* **Top-K:** dùng `y2_raw`; không chọn track coast; cooldown theo lớp; `RoiJob.s_prio` được ghi đúng.
* **Plate worker:** không bao giờ chặn vòng chính (kiểm tra độ trễ vòng chính khi worker bị làm chậm giả); phiếu mang đúng dấu thời gian. **Hàng đợi (§1.5):** job cùng `track_id` thay tại chỗ, giữ vị trí và chỉ tăng `same_track_replacements`; hàng đợi đầy bởi các track khác thì loại job `s_prio` thấp nhất (đuổi $\rightarrow$ `queue_evictions`, từ chối $\rightarrow$ `queue_rejections`), `worker_overruns` $=$ tổng hai bộ đếm này, job bị loại không tính `miss_streak`. **`timing_ms` (§5.1):** `plate_obs_count = 0` cho `null` (không phải $0$), $\ge 2$ phiếu cho max theo khóa, `worker_total >= m2 + unwrap + m3`.
* **Hợp đồng mô hình:** sidecar thiếu khóa $\Rightarrow$ lỗi; lệch hợp đồng $\Rightarrow$ `ContractMismatchError`; sai checksum $\Rightarrow$ lỗi; engine cũ (`onnx_sha256` lệch) $\Rightarrow$ dựng lại; khóa cấu hình lạ $\Rightarrow$ `ConfigError`.
* **Hiển thị:** ẩn track chưa qua cổng; hysteresis; chiếu lại khung biển theo box xe sau khóa; chống đè nhãn không giao nhau, không vượt biên, không lỗi biến chưa khởi tạo.
* **CLI:** smoke ảnh đơn (§4.3) và video ngắn tổng hợp; lược đồ JSON Lines; mã thoát theo §4.2.
* **`edge`:** `--bench` trên thiết bị thật; độ lệch FP16/INT8 so với ONNX FP32 (§8.3); soak (§8.5).

### 7.3. Ablation & hiệu chuẩn bắt buộc trước khi phát hành

Quyết định được chốt bằng số liệu trên `val`; kết quả đính kèm báo cáo phát hành.

| Chủ đề | So sánh |
| :--- | :--- |
| Phát hiện | `nms_iou` $\in \{0.50, 0.60, 0.70\}$; `score_floor`; `bottom_touch_min_score` $\in \{0.40, 0.60\}$; `hood_cutoff_ratio` |
| Tracker | CMC `off`/`translation`/`similarity`; có/không phạt lớp; có/không `base_min`; `conf_scale` tuyến tính vs bình phương trong $R$ |
| Bỏ phiếu | `vote_min_gap_sec`, `lock_margin_ratio`, `lock_min_votes`, ngưỡng `avg_min` (Lock Rate so với Wrong-Lock Rate) |
| OCR | `decoder` greedy vs beam+luật; `min_sharpness` theo ngày/đêm |
| Hiển thị | `display_min_plate_conf`, `display_min_plate_hits` (FPR nền tĩnh) |
| Triển khai | FP16 vs INT8 (§8.3); `m1_stride` $\in \{1, 2, 3\}$ ở Tier B/C |

---

## 8. Xuất Mô hình, Lượng tử hóa & Triển khai ở Biên

### 8.1. Xuất mô hình (`scripts/export_*.py`)

| Mô hình | Quy trình | Ràng buộc |
| :--- | :--- | :--- |
| **M1** | Ultralytics `export(format="onnx", imgsz=(384, 640), opset=17, simplify=True, dynamic=False, half=False)` | Đầu ra $(1, 10, 5040)$; batch $= 1$; ONNX FP32 (độ chính xác thấp hơn do engine quyết định) |
| **M2** | Như trên với `imgsz=320`; **trục batch động** ($1..K$) | Đầu ra $(B, 6, 2100)$ |
| **M3** | Mô hình suy luận PaddleOCR $\rightarrow$ ONNX bằng Paddle2ONNX; trục batch động ($1..K$) | Đầu vào $(B, 3, 48, 224)$; số bước CTC $T \ge 21$; đầu ra xác suất theo lớp (32 lớp), **đã softmax** (`ctc_probs_NTC`); khi xuất kiểm tra tổng xác suất theo lớp ở mỗi bước $= 1 \pm 10^{-3}$ |

Mỗi lần xuất sinh `<name>.onnx` và `<name>.meta.json` (§2.2), và chạy **kiểm tra tương đương** trên $\ge 200$ ảnh `val` so với mô hình gốc:

* M1/M2: IoU hộp trung bình $\ge 0.98$ và lệch điểm tối đa $\le 0.01$ (ONNX FP32).
* M3: chuỗi giải mã **trùng khớp** $\ge 99.5\%$ trên $\ge 2{,}000$ crop `val`.

### 8.2. Dựng engine theo thiết bị (`scripts/build_engine.py`)

* **Tier A (TensorRT):** dựng engine FP16 từ ONNX, lưu timing cache; engine **dựng trước khi triển khai**, không dựng khi chạy; mỗi mô hình một engine, M2/M3 có hồ sơ batch tối thiểu $1$, tối ưu $K$, tối đa $K$. Có thể thử đẩy M1 lên DLA nếu có (chỉ FP16/INT8) và chấp nhận nếu qua cổng §8.3 và ngân sách §1.4.
* **Tier B (RKNN):** biên dịch bằng bộ công cụ của hãng với INT8; M1 và M2 mặc định INT8; M3 chạy INT8 nếu qua cổng §8.3, nếu không chạy ở độ chính xác cao hơn mà NPU hỗ trợ hoặc trên CPU (số lượng crop nhỏ).
* **Tier C (ONNX Runtime/NCNN):** nạp ONNX (INT8 nếu qua cổng, ngược lại FP32), `cmc.mode = off`, $K = 1$, `m1_stride = 3`.
* Engine PHẢI khớp `onnx_sha256` và phiên bản runtime (§2.2).

### 8.3. Lượng tử hóa — cổng chấp nhận

FP16 là mặc định ở Tier A. INT8 chỉ được dùng khi **qua cổng**, vì có báo cáo cho thấy INT8 làm mất mAP đáng kể khi hiệu chuẩn kém:

| Mô hình | Cổng so với FP16/FP32 ONNX trên `val` |
| :--- | :--- |
| M1, M2 | $\Delta\text{mAP}@50 \le 1.0$ điểm; $\Delta\text{AP}@50$ từng lớp $\le 2.0$ điểm; Recall xe ưu tiên không giảm quá $1.0$ điểm |
| M3 | Exact Plate Accuracy giảm $\le 0.5$ điểm; **hiệu chuẩn lại** ngưỡng độ tin cậy (§3.4E) sau lượng tử hóa |
| E2E | Lock Rate giảm $\le 2$ điểm và Wrong-Lock Rate không tăng |

Tập hiệu chuẩn lấy **chỉ từ `train`**: $\ge 500$ khung (M1), $\ge 300$ ROI (M2), $\ge 1{,}000$ crop (M3), phân tầng ngày/đêm.

### 8.4. Yêu cầu cài đặt cho thời gian thực

* Tiền xử lý (letterbox, chuyển kênh, chuẩn hóa) và giải mã đầu ra YOLO PHẢI **chạy trên GPU/C++ hoặc được vector hóa**; cấm vòng lặp Python theo từng neo. Tiền xử lý + giải mã + NMS $\le 4\text{ ms}$ cho M1 ở Tier A (ngân sách §1.4).
* Lọc theo `score_floor` **trước** NMS để NMS chỉ chạy trên tập ứng viên nhỏ.
* Cấp phát trước (preallocate) mọi bộ đệm đầu vào/đầu ra; dùng bộ nhớ ghim/dùng chung khi runtime hỗ trợ; không cấp phát tensor mới trong vòng chính.
* Ghi log trong đường nóng ở mức `DEBUG` và PHẢI tắt mặc định; ghi JSON Lines dùng hàng đợi riêng.
* Đặt ưu tiên luồng: luồng vòng chính $>$ plate worker $>$ ghi đầu ra; gắn CPU affinity khi thiết bị nhiều lõi bất đối xứng.
* Môi trường chạy **không** import `torch`, `paddle`, `ultralytics` (chỉ `numpy`, `opencv`, runtime suy luận) để giảm dung lượng và bộ nhớ. Đây là yêu cầu về dấu chân (footprint).

### 8.5. Quy trình kiểm chứng trên thiết bị (`--bench`, marker `edge`)

* Thiết bị ở chế độ công suất tham chiếu của Tier; ghi lại trạng thái (chế độ công suất, xung nhịp, nhiệt độ, phiên bản runtime) vào báo cáo.
* Dùng bộ clip cố định `samples/bench_*.mp4` ($\ge 3$ clip: ban ngày đông xe, ban đêm, mưa). Warm-up $50$ khung, đo $3{,}000$ khung.
* Báo cáo FPS (trung bình, $p_5$), độ trễ $p_{50}/p_{95}/p_{99}$ **theo từng giai đoạn** (§5.1; các khóa worker chỉ tính trên khung có `plate_obs_count >= 1`, bỏ giá trị `null`), bộ nhớ đỉnh, `dropped_frames`, `same_track_replacements`, `queue_evictions`, `queue_rejections`, `worker_overruns`.
* **Soak 60 phút** liên tục: FPS $p_5 \ge 90\%$ FPS danh định (không tụt do giảm xung vì nhiệt), RSS tăng $\le 5\%/\text{giờ}$.
* **Hồi quy:** $p_{95}$ của vòng chính tăng $> 10\%$ so với báo cáo phát hành trước thì CI phần cứng thất bại.
* Cho đến khi có số đo trên thiết bị thật, các giá trị `[ĐO]` ở §1.4 là ngân sách thiết kế.

---

## 9. Bảo mật & Xử lý Dữ liệu

### 9.1. Xử lý dữ liệu

Biển số là thông tin định danh phương tiện, nên khi công bố kết quả nghiên cứu (ảnh minh họa, video demo, báo cáo) nên làm mờ biển. Hệ thống cung cấp: `--no-plate-log` (không ghi chuỗi biển), `--blur-plates` (làm mờ biển trong media lưu), xử lý **hoàn toàn trên thiết bị** (không gửi video ra ngoài mặc định). `reports/` KHÔNG đưa vào hệ quản lý phiên bản. Mọi tập dữ liệu có nguồn gốc ghi rõ trong manifest (§6.1).

### 9.2. Bảo mật & chuỗi cung ứng

* Mọi tệp mô hình triển khai PHẢI khớp `weights/MANIFEST.sha256`; không khớp là lỗi (mã thoát `3`).
* Chỉ nạp ONNX/engine từ thư mục mô hình đã cấu hình. Điểm kiểm tra huấn luyện (`.pt`, `.pdparams`) **không bao giờ** được triển khai hoặc nạp ở môi trường chạy.
* Engine sinh ra từ ONNX đã kiểm tra checksum (§2.2); không nạp engine không rõ nguồn.
* URL luồng RTSP có thông tin xác thực truyền qua biến môi trường; không đưa bí mật vào `configs/`.

---

## 10. Cấu trúc Thư mục Chuẩn hóa

```text
Tiny-model-for-number-plate-recognization/
├── technical_specification_edge_alpr.md      # Đặc tả kỹ thuật gốc (tài liệu này, v3.0)
├── CHANGELOG.md
├── pyproject.toml                            # Package `edge_alpr`, entrypoint `edge-alpr` (không phụ thuộc torch/paddle)
├── requirements-train.txt                    # Khóa phiên bản Ultralytics, PaddleOCR, Paddle2ONNX
├── configs/
│   ├── model_contracts.json  inference.json  plate_rules.json
│   ├── tiers/{A,B,C}.json    profiles/<device_id>.json
│   ├── schemas/              # JSON Schema cho từng tệp cấu hình
│   └── training/             # m1_vehicle.yaml, m2_plate.yaml, m3_rec.yml, plate_dict.txt
├── weights/
│   ├── vehicle_yolo11n.onnx (+ .meta.json)   # M1
│   ├── plate_yolo11n.onnx   (+ .meta.json)   # M2
│   ├── plate_rec_ppocrv5.onnx (+ .meta.json) # M3
│   ├── engines/<device_id>/                  # Engine TensorRT/RKNN theo thiết bị (không đưa vào Git)
│   └── MANIFEST.sha256                       # Checksum (nên lưu qua Git LFS hoặc bản phát hành)
├── data/                                     # (không đưa vào Git) manifests/, splits/
├── samples/                                  # Clip kiểm thử và bench_*.mp4
├── reports/                                  # Kết quả ảnh/video/JSONL (không đưa vào Git)
├── scripts/
│   ├── make_splits.py  check_leakage.py
│   ├── make_m2_dataset.py  make_m3_dataset.py          # Sinh dữ liệu train–serve đồng nhất (§6.3)
│   ├── train_m1.py  train_m2.py  train_m3.sh           # Huấn luyện (§6.4)
│   ├── calibrate_hood.py  calibrate_roi.py  calibrate_sharpness.py  build_province_codes.py
│   ├── export_yolo.py  export_ppocr.py  build_engine.py  calibrate_int8.py   # Xuất/engine/lượng tử (§8)
│   └── evaluate.py                                     # Chỉ số §7.1, ablation §7.3
├── src/edge_alpr/
│   ├── config.py  contracts.py  types.py
│   ├── inference/ {backend.py, trt.py, rknn.py, onnxrt.py}   # InferenceBackend (§5.2)
│   ├── detect/    {vehicle.py (M1 + guardrail), plate.py (M2)}
│   ├── plate/     {rules.py, ocr_preprocess.py, ocr.py (M3), voting.py, color.py}
│   ├── tracking/  {cmc.py, kalman.py, tracker.py, priority.py, class_stabilizer.py}
│   ├── roi.py  postprocess.py
│   ├── runtime/   {capture.py, plate_worker.py, pipeline.py}
│   ├── visualize.py  cli.py
│   └── eval/      # metrics.py (IDF1, Lock Rate, Time-to-Lock, ...)
└── tests/                                    # Bộ kiểm thử (§7.2) + tests/data/
```

---

## Phụ lục A. Bảng tham số cấu hình

Mặc định theo bản 3.0; mọi giá trị nằm trong `inference.json` (hoặc `plate_rules.json`) trừ khi nêu khác; Tier/profile có thể ghi đè.

| Khóa | Mặc định | Mục |
| :--- | :--- | :--- |
| `runtime.warmup_frames` / `queue_size` | $10$ / $1$ | §1.5 |
| `runtime.dt_min_sec` / `dt_max_sec` | $0.001$ / $0.5$ | §1.5 |
| `runtime.plate_queue_depth` | $= K$ (`priority.k`: $2$ (A, B), $1$ (C)) | §1.5 |
| `runtime.max_decode_errors` | $30$ | §4.2 |
| `runtime.backend` / `precision` | `auto` / `fp16` | §4.2, §8.2 |
| `m1.score_floor` | $0.25$ | §3.1C |
| `m1.nms_iou` / `max_det` | $0.60$ / $60$ (không phân biệt lớp) | §3.1C |
| `m1.hood_cutoff_ratio` | $0.79$ (profile ghi đè) | §3.1C |
| `m1.horizon_y_ratio` | $0$ (tắt) | §3.1C |
| `m1.m1_stride` | $1$ (A), $2$ (B), $3$ (C) | §1.4 |
| `guard.min_w_ratio` / `min_h_ratio` | $0.028$ / $0.05$ | §3.1C |
| `guard.max_aspect_hw` | `motorcycle` $2.6$; `three_wheeler` $2.0$; khác $1.6$ | §3.1C |
| `guard.max_area_ratio` | $0.55$ | §3.1C |
| `guard.bottom_touch_min_score` | $0.40$ | §3.1C |
| `class_stabilizer.lambda` / `switch_ratio` | $0.8$ / $1.3$ | §3.1D |
| `roi.per_class.<lớp>.top_trim_ratio / pad_ratio` | Bảng §3.2D (thay bằng `calibrate_roi.py`) | §3.2D |
| `priority.k` | $2$ (A, B), $1$ (C) | §1.4 |
| `priority.min_box_w_ratio` / `min_box_h_ratio` | $0.08$ / $0.08$ | §3.2D |
| `priority.require_fresh_detection` | `true` | §3.2D |
| `priority.max_consecutive_misses` | `motorcycle` $6$; khác $10$ | §3.2D |
| `priority.retry_cooldown_sec` / `miss_streak_decay` | $1.0$ / $0.5$ | §3.2D |
| `priority.single_image_max_k` | $4$ | §4.3 |
| `priority.weights` ($y_2$, diện tích, tâm) | $0.50$ / $0.35$ / $0.15$ | §3.2D |
| `tracker.min_det_area_ratio` | $0.0025$ | §3.2C |
| `tracker.high_thresh` / `low_thresh` | $0.50$ / $0.25$ | §3.2C |
| `tracker.match_thresh` / `base_min` / `stage2_match_thresh` | $0.25$ / $0.15$ / $0.25$ | §3.2C |
| `tracker.buffer_ratio` / `stage2_buffer_mult` | $0.18$ / $0.8$ | §3.2C |
| `tracker.biou_obs_weight` / `biou_obs_buffer_mult` | $0.88$ / $1.15$ | §3.2C |
| `tracker.ocm_weight` / `ocm_delta_t` / `ocm_min_motion_ratio` | $0.15$ / $3$ / $0.002$ | §3.2C |
| `tracker.area_ratio_hard` / `area_penalty_hard` | $4.0$ / $5.0$ | §3.2C |
| `tracker.area_ratio_soft` / `area_penalty_soft_coef` | $2.5$ / $0.15$ | §3.2C |
| `tracker.aspect_diff_max` / `aspect_penalty` | $1.6$ / $3.0$ | §3.2C |
| `tracker.class_penalty` | Bảng §3.2C ($0$, $-0.05$, $-0.10$, $-0.15$, $-0.60$) | §3.2C |
| `tracker.min_hits` / `max_lost_sec` / `max_coast_sec` | $3$ / $1.0$ / $0.85$ | §3.2C |
| `tracker.kalman.vel_deadzone_w_per_sec` / `conf_floor` | $0.00625$ / $0.15$ | §3.2B |
| `tracker.kalman.sigma_pos` / `sigma_vel` | $1/20$ / $1/160$ | §3.2B |
| `tracker.kalman.dt_ref_sec` | $1/30\text{ s}$ | §3.2B |
| `tracker.kalman.p0_pos_mult` / `p0_vel_mult` | $2$ / $10$ | §3.2B |
| `cmc.mode` | `translation` (A, B); `off` (C) | §3.2A |
| `cmc.max_width` / `max_corners` / `vehicle_mask_margin` | $480$ / $80$ / $0.08$ | §3.2A |
| `cmc.translation.min_inliers` / `max_shift_ratio` / `mad_k` / `mad_floor_px` | $12$ / $0.15$ / $3$ / $0.5$ | §3.2A |
| `cmc.similarity.min_inliers` / `scale` / `max_shift_ratio` | $6$ / $[0.88, 1.12]$ / $0.25$ | §3.2A |
| `m2.score_thresh` / `nms_iou` / `top_k` | $0.40$ / $0.50$ / $1$ | §3.3 |
| `m2.crop_pad_ratio` / `dedupe_plate_iou` | $0.04$ / $0.5$ | §3.3 |
| `m2.min_crop_h_px` / `min_crop_w_px` / `sharpness_norm_h` | $8$ / $16$ / $48$ | §3.3 |
| `m2.plate_color.enabled` | `true` | §3.3 |
| `m2.plate_color.white_s_max` / `white_v_min` | $0.20$ / $0.55$ | §3.3 |
| `m2.plate_color.yellow_h` / `yellow_s_min` | $[30°, 70°]$ / $0.35$ | §3.3 |
| `m2.plate_color.blue_h` / `blue_s_min` | $[200°, 250°]$ / $0.35$ | §3.3 |
| `m2.plate_color.red_h` / `red_s_min` | $[345°, 360°) \cup [0°, 15°]$ / $0.45$ | §3.3 |
| `m2.plate_color.dark_v_max` | $0.25$ | §3.3 |
| `m2.plate_color.min_samples` / `min_samples_single_shot` | $3$ / $1$ | §3.3, §4.3 |
| `m3.rec_image_shape` | $[3, 48, 224]$ ($W_{rec} = 256$ nếu $T < 21$); nửa unwrap $= (48, W_{rec}/2)$ suy ra từ đây | §3.4A–B |
| `m3.split_band` / `split_overlap_px` | $[0.40, 0.62]$ / $2$ | §3.4B |
| `m3.decoder` / `beam` | `greedy` / $5$ | §3.4C |
| `ocr_voting.min_len` / `min_ocr_conf_mean` | $6$ / $0.50$ | §3.4E |
| `ocr_voting.min_sharpness` | $35.0$ (profile ghi đè) | §3.4E |
| `ocr_voting.sharp_weight_norm` / `sharp_weight_cap` / `prior_mismatch_mult` | $100$ / $2.5$ / $0.5$ | §3.4E |
| `ocr_voting.vote_min_gap_sec` / `max_candidates_per_track` | $0.10$ / $8$ | §3.4E |
| `ocr_voting.lock_min_votes` / `lock_avg_mean_thresh` / `lock_avg_min_thresh` | $3$ / $0.85$ / $0.70$ | §3.4E |
| `ocr_voting.lock_margin_ratio` / `display_switch_ratio` | $1.5$ / $1.2$ | §3.4E |
| `ocr_voting.audit_interval_sec` / `audit_unlock_min_votes` | $0$ (tắt) / $3$ | §3.4E |
| `display.display_min_plate_conf` / `display_min_plate_hits` | $0.50$ / $2$ | §4.1 |
| `display.display_min_plate_hits_single_shot` | $1$ | §4.3 |
| `display.display_hold_sec` / `plate_box_ttl_sec` | $1.0$ / $0.5$ | §4.1 |
| `display.max_label_iter` / `fps_ema_alpha` | $8$ / $0.1$ | §4.1 |
| `plate_rules.enabled_templates` | `["T1", "T2"]` | §3.4D |
| `plate_rules.province_check` | `warn` | §3.4D |
| `plate_rules.province_codes` | `[]` (dựng bằng `build_province_codes.py`) | §3.4D |
| `plate_rules.class_template_prior` | Theo §3.4D | §3.4D |
| `plate_rules.unsupported_series` | `["NG", "NN", "CV"]` (dựng mẫu `FOREIGN`) | §3.4D |
| `plate_rules.moto_old_display_classes` | `["motorcycle"]` | §3.4D |
| `eval.gt_min_plate_h_px` | $24$ | §7.1 |

### Phụ lục A.1. Hằng số cài đặt cố định (không có khóa cấu hình)

Các giá trị dưới đây là hằng số cài đặt hoặc quy ước kỹ thuật, không phải siêu tham số cần hiệu chỉnh (xem Quy ước đọc tài liệu); đổi chúng là đổi hợp đồng, không phải đổi cấu hình.

| Nhóm | Hằng số | Mục |
| :--- | :--- | :--- |
| Hiển thị | Bảng màu BGR; nét khung biển $2\text{ px}$ ($1\text{ px}$ nếu ước lượng); độ lệch chống đè nhãn $y_1 - 6$, $th + 6$, $ly_2 + th + 8$ | §4.1 |
| Tiền xử lý | Nội suy `INTER_LINEAR` (letterbox), `INTER_AREA`/`INTER_LINEAR` (chuẩn hóa độ nét), `INTER_CUBIC` (unwrap); đệm phải của biển 1 dòng $= 0$ trong không gian đã chuẩn hóa | §3.1B, §3.3, §3.4B |
| Tham số tiền xử lý mô hình | `pad_value`, chuẩn hóa, thứ tự kênh: lấy từ sidecar, không hard-code | §2.2 |
| Bộ ký tự & CTC | $31$ ký tự + blank $0$; $L_{\max} = 10$ và $T \ge 2L_{\max} + 1 = 21$ | §3.4A |
| Luật biển số | Mẫu `T1`, `T2`, `SHAPE_*`, `FOREIGN` (dựng từ `plate_rules.unsupported_series`): là định nghĩa quy cách biển, không phải siêu tham số | §3.4D |
| Số học | Kalman `float64`; ma trận đơn vị khi CMC thất bại; $\sqrt{A_{\text{rel}}}$ trong `ClassStabilizer` | §3.1D, §3.2A--B |
| CLI | Mã thoát $0$/$2$/$3$/$4$/$5$ | §4.2 |

---

## Phụ lục B. Lộ trình mở rộng (ngoài phạm vi v3.0)

* **Thuộc tính hướng xe (trước/sau)** trong M1 để không lãng phí lượt M2 cho xe máy đối diện (hiện giải quyết gián tiếp bằng cooldown theo lớp).
* Nhận diện lại xe (re-ID) theo chuỗi biển đã khóa; bỏ phiếu mức ký tự; giải mã có ràng buộc theo vị trí.
* Nắn phối cảnh cho biển xiên; siêu phân giải/ghép đa khung cho biển nhỏ.
* Lượng tử hóa có huấn luyện (QAT) cho M3; đẩy M1 lên DLA (Jetson); cài đặt C++ cho toàn bộ đường nóng.
* Tự ước lượng `hood_cutoff_ratio` và `min_sharpness` theo thiết bị khi vận hành.
