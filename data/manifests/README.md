# Thư mục `data/manifests/`

Chứa manifest dữ liệu cho M1, M2, M3 và tập đánh giá E2E (§6.1). Mỗi manifest ghi rõ:
- `source`, `group_id` (`(route_id, recording_date, device_id)` hoặc `video_id`/`trip_id`)
- `device_id`, `condition` (`day`/`night`/`rain`/`backlight`)
- `resolution_hw`, `fps`, `num_frames`, `label_version`, `sha256`

Giá trị `dataset_manifest_sha256` được ghi vào sidecar `.meta.json` khi huấn luyện và xuất mô hình (§2.2).
