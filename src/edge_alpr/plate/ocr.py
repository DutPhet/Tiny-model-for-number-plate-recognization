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
    probs = np.asarray(probs_batch, dtype=np.float32)
    if probs.ndim != 3:
        raise ValueError(f"beam_regex cần tensor (B,T,C), nhận shape={probs.shape}")
    if probs.shape[2] != len(charset) + 1:
        raise ValueError(f"số lớp CTC phải là len(charset)+1={len(charset) + 1}")
    if beam_width < 1:
        raise ValueError("beam_width phải >= 1")

    def prefix_beam_single(sample: np.ndarray) -> list[tuple[tuple[int, ...], float]]:
        # prefix -> (log P(prefix ending blank), log P(prefix ending nonblank))
        beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -np.inf)}
        log_probs = np.log(np.maximum(sample.astype(np.float64), np.finfo(np.float32).tiny))
        for timestep in log_probs:
            next_beams: dict[tuple[int, ...], list[float]] = {}

            def add(prefix: tuple[int, ...], blank_score: float | None = None,
                    nonblank_score: float | None = None) -> None:
                values = next_beams.setdefault(prefix, [-np.inf, -np.inf])
                if blank_score is not None:
                    values[0] = float(np.logaddexp(values[0], blank_score))
                if nonblank_score is not None:
                    values[1] = float(np.logaddexp(values[1], nonblank_score))

            for prefix, (p_blank, p_nonblank) in beams.items():
                total = float(np.logaddexp(p_blank, p_nonblank))
                for token, log_p in enumerate(timestep):
                    if token == _BLANK_IDX:
                        add(prefix, blank_score=total + float(log_p))
                    elif prefix and token == prefix[-1]:
                        # Repeating the last token without a blank leaves the
                        # collapsed prefix unchanged; only a blank-ending path
                        # can append another copy of that same token.
                        add(prefix, nonblank_score=p_nonblank + float(log_p))
                        add(prefix + (token,), nonblank_score=p_blank + float(log_p))
                    else:
                        add(prefix + (token,), nonblank_score=total + float(log_p))
            beams = {
                prefix: (values[0], values[1])
                for prefix, values in sorted(
                    next_beams.items(),
                    key=lambda item: float(np.logaddexp(item[1][0], item[1][1])),
                    reverse=True,
                )[:beam_width]
            }
        ranked = sorted(
            ((prefix, float(np.logaddexp(pb, pnb))) for prefix, (pb, pnb) in beams.items()),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked

    def best_alignment_char_probs(sample: np.ndarray, prefix: tuple[int, ...]) -> list[float]:
        if not prefix:
            return []
        extended = [_BLANK_IDX]
        for token in prefix:
            extended.extend((token, _BLANK_IDX))
        log_probs = np.log(np.maximum(sample.astype(np.float64), np.finfo(np.float32).tiny))
        steps, states = log_probs.shape[0], len(extended)
        dp = np.full((steps, states), -np.inf, dtype=np.float64)
        back = np.full((steps, states), -1, dtype=np.int32)
        dp[0, 0] = log_probs[0, _BLANK_IDX]
        if states > 1:
            dp[0, 1] = log_probs[0, extended[1]]
        for t in range(1, steps):
            for s, token in enumerate(extended):
                choices = [(dp[t - 1, s], s)]
                if s > 0:
                    choices.append((dp[t - 1, s - 1], s - 1))
                if s > 1 and token != _BLANK_IDX and token != extended[s - 2]:
                    choices.append((dp[t - 1, s - 2], s - 2))
                score, prev_state = max(choices, key=lambda value: value[0])
                dp[t, s] = score + log_probs[t, token]
                back[t, s] = prev_state
        final_states = [states - 1, states - 2]
        state = max(final_states, key=lambda s: dp[-1, s])
        path = [state]
        for t in range(steps - 1, 0, -1):
            state = int(back[t, state])
            if state < 0:
                return []
            path.append(state)
        path.reverse()
        char_probs: list[float] = []
        for char_idx in range(len(prefix)):
            state_idx = 2 * char_idx + 1
            selected = [t for t, aligned_state in enumerate(path) if aligned_state == state_idx]
            if selected:
                char_probs.append(float(np.mean([sample[t, prefix[char_idx]] for t in selected])))
        return char_probs

    greedy_results = decode_ctc_greedy(probs, charset)
    results: list[tuple[str, float, float]] = []
    for batch_idx, sample in enumerate(probs):
        ranked = prefix_beam_single(sample)
        selected: tuple[int, ...] | None = None
        for prefix, _ in ranked:
            text = "".join(charset[token - 1] for token in prefix)
            if is_valid_fn is None or is_valid_fn(text):
                selected = prefix
                break
        if selected is None:
            results.append(greedy_results[batch_idx])
            continue
        text = "".join(charset[token - 1] for token in selected)
        char_probs = best_alignment_char_probs(sample, selected)
        if not char_probs:
            results.append((text, 0.0, 0.0))
        else:
            results.append((text, float(np.mean(char_probs)), float(np.min(char_probs))))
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


class PlateOcrRecognizer:
    """Small inference wrapper for the two supported CTC layouts/decoders."""

    def __init__(
        self,
        charset: str = PLATE_CHARSET,
        decoder: str = "greedy",
        beam_width: int = 5,
        is_valid_fn: Any = None,
    ) -> None:
        if decoder not in {"greedy", "beam_regex"}:
            raise ValueError(f"M3 decoder không hỗ trợ: {decoder!r}")
        if beam_width < 1:
            raise ValueError("beam_width phải >= 1")
        self.charset = charset
        self.decoder = decoder
        self.beam_width = int(beam_width)
        self.is_valid_fn = is_valid_fn

    def decode(self, raw_output: np.ndarray, layout: str) -> list[tuple[str, float, float]]:
        """Decode a raw M3 output tensor using the declared sidecar layout."""
        probs = prepare_ctc_probs(raw_output, layout)
        if self.decoder == "greedy":
            return decode_ctc_greedy(probs, self.charset)
        return decode_ctc_beam_regex(
            probs,
            self.charset,
            beam_width=self.beam_width,
            is_valid_fn=self.is_valid_fn,
        )
