# Phân hệ `src/edge_alpr/runtime/` — Thực thi Đa luồng, Plate Worker & Pipeline

Tuân thủ **§1.5**, **§3.3**, **§4.2–4.3** và **§5.1** của đặc tả kỹ thuật v3.0.

## Thành phần

| Tệp | Mục đặc tả | Vai trò |
| :--- | :--- | :--- |
| [`capture.py`](capture.py) | §1.5, §4.2 | Luồng thu khung hình: nguồn trực tiếp giữ `queue_size = 1` (bỏ khung cũ nhất, tăng `dropped_frames`); nguồn tệp xử lý mọi khung; gắn dấu thời gian đơn điệu hoặc `frame_idx / fps_nguồn`; đếm `decode_errors` |
| [`plate_worker.py`](plate_worker.py) | §1.5, §3.3, §5.1 | Luồng suy luận bất đồng bộ M2 → unwrap → M3 → luật VN. Cài đặt chính sách hàng đợi sâu $K$: thay thế tại chỗ cùng `track_id` (`same_track_replacements`), đuổi/từ chối theo `s_prio` thấp nhất (`queue_evictions`, `queue_rejections`, `worker_overruns`) |
| [`pipeline.py`](pipeline.py) | §1.5, §3.3, §4.3, §5.1 | Vòng chính điều phối M1 → Tracker → Top-$K$ → áp `PlateObservation` (chống gán trùng `dup_plate_box`, `dup_locked_text`, gom `timing_ms` theo quy tắc `null` khi `plate_obs_count == 0`, `max` khi `>= 1`), chế độ ảnh đơn (§4.3) và `--bench` (§8.5) |

## Ràng buộc Bắt buộc
- Plate worker **không bao giờ** được làm nghẽn vòng chính; lỗi trên một ROI được bỏ qua và ghi log (§4.2).
- `FrameAlprResult.timing_ms`: khi `plate_obs_count == 0`, 5 khóa worker là `null` (`None`); khi `>= 1`, lấy `max` theo từng khóa trên các phiếu nhận ở khung đó (§5.1).
- Chế độ ảnh đơn (§4.3): bỏ tracker, chạy đồng bộ tối đa `single_image_max_k = 4`, không bao giờ khóa (`is_locked = false`, `single_shot = true`).
