"""Compatibility entry point for exporting the fine-tuned PP-OCRv5 model."""

from __future__ import annotations

try:
    from scripts.export_ppocr import main
except ImportError:  # ``python scripts/export_ppocr_onnx.py``
    from export_ppocr import main


if __name__ == "__main__":
    raise SystemExit(main())
