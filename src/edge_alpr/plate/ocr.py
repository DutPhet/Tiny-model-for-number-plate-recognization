"""M3 — Giải mã CTC FP32 (`greedy` / `beam_regex`) cho PP-OCRv5 (§3.4A, §3.4C).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from edge_alpr.backend import OnnxBackend
from edge_alpr.plate.rules import normalize_plate_text
from edge_alpr.plate.unwrap import prepare_ocr_image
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


@dataclass(frozen=True, slots=True)
class OcrDecodeResult:
    """Greedy OCR text and per-character confidence summary."""

    raw_text: str
    clean_text: str
    conf_mean: float
    conf_min: float
    char_confs: tuple[float, ...]


def ctc_greedy_decode(
    probs_or_logits: np.ndarray,
    charset: str = PLATE_CHARSET,
    blank_idx: int = 0,
) -> list[OcrDecodeResult]:
    """Greedy CTC decode for probabilities or logits in NTV/NVT layout."""
    values = np.asarray(probs_or_logits, dtype=np.float32)
    if values.ndim == 2:
        values = values[None, ...]
    elif values.ndim != 3:
        raise ValueError(f"CTC output phải có shape (T,V), (B,T,V) hoặc (B,V,T), nhận {values.shape}")

    vocab_size = len(charset) + 1
    if isinstance(blank_idx, bool) or not isinstance(blank_idx, (int, np.integer)):
        raise ValueError("blank_idx phải là chỉ số nguyên")
    blank_idx = int(blank_idx)
    if not 0 <= blank_idx < vocab_size:
        raise ValueError(f"blank_idx phải thuộc [0, {vocab_size - 1}]")
    if values.shape[2] == vocab_size:
        pass  # B,T,V
    elif values.shape[1] == vocab_size:
        values = np.transpose(values, (0, 2, 1))  # B,V,T -> B,T,V
    else:
        raise ValueError(f"Kích thước vocab phải là len(charset)+1={vocab_size}, nhận {values.shape}")
    if values.shape[1] < 1:
        raise ValueError("CTC output cần ít nhất một timestep")
    if not np.all(np.isfinite(values)):
        raise ValueError("CTC output chứa NaN hoặc infinity")

    row_sums = np.sum(values, axis=-1)
    looks_like_probabilities = (
        not np.any(values < 0.0)
        and not np.any(values > 1.0)
        and not np.any(np.abs(row_sums - 1.0) > 1e-2)
    )
    if looks_like_probabilities:
        probabilities = values
    else:
        shifted = values - np.max(values, axis=-1, keepdims=True)
        exp_values = np.exp(shifted)
        probabilities = exp_values / np.sum(exp_values, axis=-1, keepdims=True)

    results: list[OcrDecodeResult] = []
    for sample in probabilities:
        path = np.argmax(sample, axis=-1)
        chars: list[str] = []
        confidences: list[float] = []
        start = 0
        while start < len(path):
            token = int(path[start])
            end = start + 1
            while end < len(path) and int(path[end]) == token:
                end += 1
            if token != blank_idx:
                char_idx = token if token < blank_idx else token - 1
                if not 0 <= char_idx < len(charset):
                    raise ValueError(f"CTC token {token} không ánh xạ được vào charset")
                chars.append(charset[char_idx])
                confidences.append(float(np.max(sample[start:end, token])))
            start = end

        text = "".join(chars)
        confs = tuple(confidences)
        if confs:
            conf_mean = float(np.mean(confs))
            conf_min = float(np.min(confs))
        else:
            conf_mean = 0.0
            conf_min = 0.0
        results.append(
            OcrDecodeResult(
                raw_text=text,
                clean_text=normalize_plate_text(text),
                conf_mean=conf_mean,
                conf_min=conf_min,
                char_confs=confs,
            )
        )
    return results


class PlateRecognizer:
    """M3 PP-OCRv5/LPRNet reader with one batched ONNX call per plate batch."""

    def __init__(
        self,
        cfg: dict[str, Any],
        model_path: str | Path | None = None,
        backend: Any | None = None,
    ) -> None:
        self.cfg = cfg
        m3_cfg = cfg.get("m3", {})
        if not isinstance(m3_cfg, Mapping):
            raise ValueError("m3 phải là mapping cấu hình")
        configured_arch = str(m3_cfg.get("arch", "auto"))
        self.charset = str(m3_cfg.get("charset", PLATE_CHARSET))
        if backend is None:
            configured = cfg.get("models", {}).get("m3") if isinstance(cfg.get("models", {}), Mapping) else None
            configured_path = m3_cfg.get("model_path") or configured
            fallback_name = (
                "plate_rec_lprnet.onnx" if configured_arch == "lprnet"
                else "plate_rec_ppocrv5.onnx"
            )
            path = Path(model_path) if model_path is not None else (
                Path(str(configured_path)) if configured_path else Path("weights") / fallback_name
            )
            backend = OnnxBackend(
                path,
                expected_module="m3",
                expected_charset=self.charset,
                provider=str(cfg.get("runtime", {}).get("provider", "auto")),
            )
        self.backend = backend
        self.meta = getattr(backend, "meta", None)
        metadata_arch = getattr(self.meta, "arch", None)
        self.arch = configured_arch if configured_arch != "auto" else str(metadata_arch or "ppocr")
        if self.arch not in {"ppocr", "lprnet"}:
            raise ValueError(f"M3 arch không được hỗ trợ: {self.arch!r}")
        if configured_arch != "auto" and metadata_arch is not None and metadata_arch != configured_arch:
            raise ValueError(
                f"m3.arch={configured_arch!r} không khớp ModelMeta arch={metadata_arch!r}"
            )
        metadata_charset = getattr(self.meta, "charset", None)
        if metadata_charset is not None and metadata_charset != self.charset:
            raise ValueError("m3.charset không khớp ModelMeta charset")
        metadata_hw = getattr(self.meta, "input_hw", None)
        if metadata_hw is not None:
            self.input_hw = tuple(int(value) for value in metadata_hw)
        else:
            configured_hw = tuple(int(value) for value in m3_cfg.get("input_hw", (48, 224)))
            if self.arch == "lprnet" and configured_hw == (48, 224):
                configured_hw = (24, 94)
            self.input_hw = configured_hw
        if len(self.input_hw) != 2 or min(self.input_hw) < 1:
            raise ValueError("m3.input_hw phải có thứ tự (H, W) với kích thước dương")

        if self.arch == "lprnet":
            defaults = {
                "resize_mode": "stretch", "color_order": "BGR",
                "mean": 0.5, "std": 0.5, "scale": 1.0 / 255.0,
            }
            default_min_timesteps = 18
        else:
            defaults = {
                "resize_mode": "pad_right", "color_order": "BGR",
                "mean": 0.5, "std": 0.5, "scale": 1.0 / 255.0,
            }
            default_min_timesteps = 21
        meta_preprocess = getattr(self.meta, "preprocess", None)
        if isinstance(meta_preprocess, Mapping):
            defaults.update(meta_preprocess)
        self.preprocess_cfg = defaults
        meta_postprocess = getattr(self.meta, "postprocess", None)
        postprocess = dict(meta_postprocess) if isinstance(meta_postprocess, Mapping) else {}
        self.blank_idx = int(postprocess.get("blank_idx", 0))
        self.min_timesteps = int(postprocess.get("min_timesteps", default_min_timesteps))
        if self.min_timesteps < 1 or not 0 <= self.blank_idx <= len(self.charset):
            raise ValueError("M3 postprocess.blank_idx/min_timesteps không hợp lệ")

    def read_two_line_rows(self, crops: list[np.ndarray]) -> list[tuple[OcrDecodeResult, OcrDecodeResult]]:
        """Read upper and lower rows independently as plate_1line in one ONNX batch."""
        if not crops:
            return []
        upper, lower = [], []
        for crop in crops:
            middle = crop.shape[0] // 2
            overlap = max(1, round(0.05 * crop.shape[0]))
            upper.append((crop[:middle + overlap], "plate_1line"))
            lower.append((crop[max(0, middle - overlap):], "plate_1line"))
        decoded = self.recognize_batch(upper + lower)
        count = len(crops)
        return list(zip(decoded[:count], decoded[count:], strict=True))

    def confirm_short_motorcycle_rows(self, crops: list[np.ndarray], texts: list[str]) -> list[bool]:
        """Check that a short two-line read includes the complete 4- or 5-digit lower row."""
        return [
            bottom.clean_text.isdigit() and len(bottom.clean_text) in (4, 5)
            and top.clean_text + bottom.clean_text == text
            for (top, bottom), text in zip(self.read_two_line_rows(crops), texts, strict=True)
        ]

    def recognize_batch(
        self,
        plates: Sequence[tuple[np.ndarray, str]],
    ) -> list[OcrDecodeResult]:
        """Preprocess plate crops and recognize them in one ONNX batch."""
        if len(plates) == 0:
            return []
        m3_cfg = self.cfg.get("m3", {})
        tensors = [
            prepare_ocr_image(
                plate_bgr,
                layout,
                target_hw=self.input_hw,
                split_band=tuple(m3_cfg.get("split_band", (0.40, 0.62))),
                overlap_px=int(m3_cfg.get("split_overlap_px", 2)),
                mean=self.preprocess_cfg.get("mean", 0.5),
                std=self.preprocess_cfg.get("std", 0.5),
                resize_mode=str(self.preprocess_cfg.get("resize_mode", "pad_right")),
                color_order=str(self.preprocess_cfg.get("color_order", "BGR")),
                scale=float(self.preprocess_cfg.get("scale", 1.0 / 255.0)),
            )
            for plate_bgr, layout in plates
        ]
        batch = np.ascontiguousarray(np.stack(tensors, axis=0), dtype=np.float32)
        raw = np.asarray(self.backend.run(batch))
        if raw.ndim < 2 or raw.shape[0] != len(plates):
            raise ValueError(f"M3 output batch={raw.shape[0] if raw.ndim else 0} không khớp input={len(plates)}")
        vocab_size = len(self.charset) + 1
        if raw.ndim != 3:
            raise ValueError(f"M3 output cần rank 3, nhận {raw.shape}")
        if raw.shape[2] == vocab_size:
            timesteps = raw.shape[1]
        elif raw.shape[1] == vocab_size:
            timesteps = raw.shape[2]
        else:
            raise ValueError(f"M3 output cần một trục vocab={vocab_size}, nhận {raw.shape}")
        if timesteps < self.min_timesteps:
            raise ValueError(
                f"M3 output T={timesteps} nhỏ hơn min_timesteps={self.min_timesteps}"
            )
        return ctc_greedy_decode(raw, self.charset, blank_idx=self.blank_idx)

    def recognize(self, plate_bgr: np.ndarray, layout: str) -> OcrDecodeResult:
        """Recognize one plate crop and return its CTC result."""
        return self.recognize_batch([(plate_bgr, layout)])[0]