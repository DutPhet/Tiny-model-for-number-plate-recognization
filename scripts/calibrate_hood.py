"""Estimate the static dashboard/hood cutoff from a moving dashcam video (§3.1C)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

try:
    from ._common import REPO_ROOT, configure_cli_encoding, write_profile
except ImportError:  # ``python scripts/calibrate_hood.py``
    from _common import REPO_ROOT, configure_cli_encoding, write_profile


LOGGER = logging.getLogger("calibrate_hood")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hiệu chuẩn m1.hood_cutoff_ratio từ dải ảnh đáy tĩnh (§3.1C).")
    parser.add_argument("--video", type=Path, required=True, help="Video dashcam di chuyển có tối thiểu 300 khung.")
    parser.add_argument("--device-id", type=str, required=True, help="Định danh thiết bị ghi hình.")
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument("--out", type=Path, default=None, help="Profile đích; mặc định configs/profiles/<device-id>.json.")
    parser.add_argument("--frames", type=int, default=300, help="Số khung đầu dùng để tính (tối thiểu 300).")
    parser.add_argument("--std-threshold", type=float, default=5.0, help="Ngưỡng độ lệch chuẩn theo thời gian (mức xám 0..255).")
    parser.add_argument("--max-width", type=int, default=480, help="Giới hạn chiều rộng ảnh xám khi tích lũy.")
    parser.add_argument("--seed", type=int, default=0, help="Seed ghi log; lấy cùng các khung đầu nên kết quả xác định.")
    return parser


def _gray_small(frame: np.ndarray, max_width: int) -> np.ndarray:
    if frame is None or frame.size == 0:
        raise ValueError("Video contains an empty frame.")
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    if width > max_width:
        target = (max_width, max(1, int(round(height * max_width / width))))
        gray = cv2.resize(gray, target, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(gray, dtype=np.uint8)


def row_temporal_std(frames: Iterable[np.ndarray], *, max_width: int = 480) -> tuple[np.ndarray, int]:
    """Return per-row mean pixel temporal standard deviation using Welford updates."""
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None
    count = 0
    for frame in frames:
        gray = _gray_small(frame, max_width).astype(np.float64)
        if mean is None:
            mean = np.zeros_like(gray)
            m2 = np.zeros_like(gray)
        if gray.shape != mean.shape:
            raise ValueError("Video frame dimensions changed during hood calibration.")
        count += 1
        delta = gray - mean
        mean += delta / count
        m2 += delta * (gray - mean)
    if count < 300 or mean is None or m2 is None:
        raise ValueError(f"Hood calibration requires at least 300 decoded frames; found {count}.")
    pixel_std = np.sqrt(m2 / max(1, count - 1))
    return pixel_std.mean(axis=1), count


def find_static_bottom_band(row_std: np.ndarray, threshold: float, min_band_px: int = 5) -> tuple[int, int]:
    """Return (first row, exclusive last row) of the lowest static run in the bottom half."""
    values = np.asarray(row_std, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("row_std must be a finite non-empty vector.")
    if threshold <= 0 or min_band_px < 1:
        raise ValueError("std threshold and min_band_px must be positive.")
    static = values < float(threshold)
    floor = values.size // 2
    starts = np.flatnonzero(static & np.r_[True, ~static[:-1]])
    ends = np.flatnonzero(static & np.r_[~static[1:], True]) + 1
    runs = [(int(start), int(end)) for start, end in zip(starts, ends) if end > floor and end - start >= min_band_px]
    if not runs:
        raise ValueError(
            f"No static bottom band >= {min_band_px} rows below threshold {threshold:g}; "
            "check the video and --std-threshold."
        )
    # The lowest run that reaches deepest into the frame is the dashboard/hood band.
    start, end = max(runs, key=lambda run: (run[1], run[1] - run[0], -run[0]))
    return start, end


def calibrate_video(video_path: Path, *, frames_required: int = 300, max_width: int = 480,
                    std_threshold: float = 5.0, min_band_px: int = 5) -> tuple[float, np.ndarray, int, tuple[int, int]]:
    if frames_required < 300:
        raise ValueError("--frames must be at least 300 per §3.1C.")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video: {video_path}")
    try:
        frames: list[np.ndarray] = []
        for _ in range(frames_required):
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    finally:
        capture.release()
    row_std, count = row_temporal_std(frames, max_width=max_width)
    start, end = find_static_bottom_band(row_std, std_threshold, min_band_px)
    return start / float(row_std.size), row_std, count, (start, end)


def main() -> int:
    configure_cli_encoding()
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LOGGER.info("seed=%d video=%s", args.seed, args.video)
    try:
        if not args.video.is_file():
            raise ValueError(f"Video does not exist: {args.video}")
        ratio, row_std, count, band = calibrate_video(
            args.video,
            frames_required=args.frames,
            max_width=args.max_width,
            std_threshold=args.std_threshold,
        )
        out = args.out or (args.config_dir / "profiles" / f"{args.device_id}.json")
        write_profile(out, {"m1": {"hood_cutoff_ratio": ratio}})
        LOGGER.info(
            "device_id=%s frames=%d static_band_rows=[%d,%d) bottom_row_std=%.3f hood_cutoff_ratio=%.6f profile=%s",
            args.device_id, count, band[0], band[1], float(row_std[band[0]:band[1]].mean()), ratio, out,
        )
        return 0
    except (OSError, ValueError) as exc:
        LOGGER.error("Hood calibration failed: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
