#!/usr/bin/env bash
# Huấn luyện M3 (PaddleOCR 3.x fine-tune latin_PP-OCRv5_mobile_rec) (§3.4A, §6.4)
set -euo pipefail

CFG="${1:-configs/training/m3_rec.yml}"
echo "Khởi chạy PaddleOCR với cấu hình: ${CFG}"
echo "Đảm bảo đã chuẩn bị dữ liệu bằng scripts/make_m3_dataset.py và cài requirements-train.txt."
python -m paddleocr.tools.train -c "${CFG}"
