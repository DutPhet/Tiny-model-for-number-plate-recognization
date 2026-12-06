"""Phân hệ đọc ký tự (M3), tiền xử lý unwrap, luật biển số VN và gom phiếu."""

from edge_alpr.plate.ocr import (
    PlateOcrRecognizer,
    decode_ctc_beam_regex,
    decode_ctc_greedy,
    prepare_ctc_probs,
)
from edge_alpr.plate.rules import (
    PlateValidationResult,
    build_foreign_plate_regex,
    clean_plate_text,
    compute_prior_mult,
    format_plate_display,
    is_unsupported_foreign_plate,
    is_valid_vn_plate,
    normalize_plate_text,
    validate_vn_plate,
)
from edge_alpr.plate.unwrap import (
    compute_plate_sharpness,
    prepare_ocr_image,
    unwrap_two_line_plate,
)
from edge_alpr.plate.voting import PlateVoteAggregator

__all__ = [
    "PlateOcrRecognizer",
    "PlateValidationResult",
    "PlateVoteAggregator",
    "build_foreign_plate_regex",
    "clean_plate_text",
    "compute_plate_sharpness",
    "compute_prior_mult",
    "decode_ctc_beam_regex",
    "decode_ctc_greedy",
    "format_plate_display",
    "is_unsupported_foreign_plate",
    "is_valid_vn_plate",
    "normalize_plate_text",
    "prepare_ocr_image",
    "prepare_ctc_probs",
    "unwrap_two_line_plate",
    "validate_vn_plate",
]
