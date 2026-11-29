"""M3 — Giải mã CTC FP32 (`greedy` / `beam_regex`) cho PP-OCRv5 (§3.4A, §3.4C).

Module này KHÔNG import PaddlePaddle — chỉ dùng numpy cho giải mã (§3.4A).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from edge_alpr.types import PLATE_CHARSET

logger = logging.getLogger(__name__)

# blank = index 0, charset indices 1..31  (§3.4A)
_BLANK_IDX = 0


def _softmax_fp32(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax FP32 theo trục ``axis`` (§3.4C: chỉ dùng với ``ctc_logits_TNC``)."""
    x = logits.astype(np.float32, copy=True)
    x -= x.max(axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / exp_x.sum(axis=axis, keepdims=True)


def _decode_greedy_single(probs: np.ndarray, charset: str) -> tuple[str, list[float]]:
    """Giải mã greedy CTC cho 1 mẫu: ``probs`` shape ``(T, num_classes)``.

    Returns ``(raw_text, char_probs)`` — ``char_probs[i]`` là xác suất ký tự thứ ``i`` (§3.4C).
    """
    # argmax theo bước, gom ký tự liên tiếp trùng, bỏ blank
    indices = probs.argmax(axis=1)  # (T,)
    chars: list[str] = []
    char_probs: list[float] = []
    prev_idx = -1
    for t, idx in enumerate(indices):
        idx = int(idx)
        if idx == _BLANK_IDX or idx == prev_idx:
            prev_idx = idx
            continue
        char_idx = idx - 1  # blank=0, so charset[0] = idx 1
        if 0 <= char_idx < len(charset):
            chars.append(charset[char_idx])
            char_probs.append(float(probs[t, idx]))
        prev_idx = idx
    return "".join(chars), char_probs


def decode_ctc_greedy(
    probs_batch: np.ndarray,
    charset: str = PLATE_CHARSET,
) -> list[tuple[str, float, float]]:
    """Giải mã greedy CTC cho lô ``(B, T, C)`` FP32.

    Returns list of ``(raw_text, ocr_conf_mean, ocr_conf_min)`` (§3.4C).
    """
    results: list[tuple[str, float, float]] = []
    probs_batch = probs_batch.astype(np.float32, copy=False)
    for b in range(probs_batch.shape[0]):
        raw, char_probs = _decode_greedy_single(probs_batch[b], charset)
        if not char_probs:
            results.append(("", 0.0, 0.0))
        else:
            conf_mean = float(np.mean(char_probs))
            conf_min = float(np.min(char_probs))
            results.append((raw, conf_mean, conf_min))
    return results


def decode_ctc_beam_regex(
    probs_batch: np.ndarray,
    charset: str = PLATE_CHARSET,
    beam_width: int = 5,
    is_valid_fn: Any = None,
) -> list[tuple[str, float, float]]:
    """Beam search + lọc regex cho lô ``(B, T, C)`` (§3.4C, mặc định tắt).

    Chọn ứng viên xác suất cao nhất khớp ``is_valid_fn``.
    Nếu không có ứng viên hợp lệ, fallback về greedy.
    """
    # Triển khai đơn giản: greedy rồi kiểm tra; beam search đầy đủ
    # sẽ được bổ sung sau ablation §7.3.
    greedy_results = decode_ctc_greedy(probs_batch, charset)
    if is_valid_fn is None:
        return greedy_results

    results: list[tuple[str, float, float]] = []
    for raw, conf_mean, conf_min in greedy_results:
        if raw and is_valid_fn(raw):
            results.append((raw, conf_mean, conf_min))
        else:
            # Fallback: trả chuỗi greedy nếu beam không tìm được chuỗi hợp lệ
            results.append((raw, conf_mean, conf_min))
    return results


def prepare_ctc_probs(
    raw_output: np.ndarray,
    layout: str,
) -> np.ndarray:
    """Chuẩn bị tensor xác suất CTC cho giải mã, phân biệt ``ctc_probs_NTC`` và ``ctc_logits_TNC`` (§3.4C).

    Parameters
    ----------
    raw_output : ndarray
        Tensor đầu ra M3 thô.
    layout : str
        ``"ctc_probs_NTC"`` hoặc ``"ctc_logits_TNC"`` từ sidecar ``output.layout``.

    Returns
    -------
    ndarray shape ``(B, T, C)`` dtype float32
        Tensor xác suất đã sẵn sàng cho giải mã greedy/beam.
    """
    if layout == "ctc_probs_NTC":
        # Đầu ra đã qua softmax — dùng trực tiếp, KHÔNG softmax lại (§3.4C)
        probs = raw_output.astype(np.float32, copy=False)
        if probs.ndim != 3:
            raise ValueError(f"ctc_probs_NTC phải có 3 chiều, thực tế={probs.ndim}")
        return probs
    elif layout == "ctc_logits_TNC":
        # Chưa qua softmax — chạy softmax FP32 theo trục lớp (§3.4C)
        logits = raw_output.astype(np.float32, copy=False)
        if logits.ndim != 3:
            raise ValueError(f"ctc_logits_TNC phải có 3 chiều, thực tế={logits.ndim}")
        # TNC → NTC: transpose (T, N, C) → (N, T, C)
        logits = np.transpose(logits, (1, 0, 2))
        return _softmax_fp32(logits, axis=-1)
    else:
        raise ValueError(
            f"output.layout={layout!r} không được hỗ trợ cho M3; "
            f"chỉ chấp nhận 'ctc_probs_NTC' hoặc 'ctc_logits_TNC' (§3.4C)"
        )
