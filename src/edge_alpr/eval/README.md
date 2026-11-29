# Phân hệ `src/edge_alpr/eval/` — Độ đo Đánh giá & Nghiệm thu

Tuân thủ **§7.1** của đặc tả kỹ thuật v3.0.

## Chỉ số Hỗ trợ trong [`metrics.py`](metrics.py)
- **M1 — phát hiện & phân loại:** $\text{mAP}@50$, $\text{mAP}@50{:}95$ (ở letterbox $640\times 384$), $\text{AP}@50$ từng lớp, Recall xe ưu tiên tách theo `touched_bottom`, ma trận nhầm lẫn `car` ↔ `van_pickup` và `truck` ↔ `bus`, accuracy / macro-F1 cấp track (sau `ClassStabilizer`).
- **Tracking:** $\text{IDF1}$ trên xe ưu tiên, số ID switches mỗi phút.
- **M2 — biển:** $\text{mAP}@50$ trên ROI từ box tracker thật, Plate Recall tách theo `touched_bottom`, độ chính xác `layout`, độ chính xác màu biển (ngày/đêm riêng).
- **M3 — đọc:** Exact Plate Accuracy (biển cao $\ge 30\text{ px}$, tính theo biển duy nhất), $\text{CER}$, độ chính xác biển 2 dòng, $\text{ECE}$ độ tin cậy, đường cong $\text{CER}$ theo chiều cao biển (px).
- **E2E (trên biển GT cao $\ge 24\text{ px}$ & `readable`):** `Lock Rate` báo cáo **cùng** `Locked Plate Accuracy`, `Time-to-Lock` (có xử lý censored), FPR nền tĩnh (hiển thị giả/giờ, khóa giả/giờ), số lần `dup_locked_text`/giờ, số biển GT nội địa bị gắn `unsupported_format` (yêu cầu $= 0$).
