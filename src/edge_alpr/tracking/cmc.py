"""Background camera-motion compensation using sparse Lucas–Kanade flow (§3.2A)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class CameraMotionCompensator:
    """Estimate current-frame affine motion while masking the hood and vehicles."""

    def __init__(self, cfg_cmc: dict[str, Any], hood_cutoff_ratio: float) -> None:
        self.cfg_cmc = cfg_cmc
        self.hood_cutoff_ratio = float(hood_cutoff_ratio)
        self.cmc_fail_count = 0
        self._prev_gray: np.ndarray | None = None
        self._prev_src_hw: tuple[int, int] | None = None
        self._scale = 1.0
        self._lk_params = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        }

    @property
    def fail_count(self) -> int:
        """Backward-compatible alias for the §5.1 `cmc_fail_count` counter."""
        return self.cmc_fail_count

    def _identity(self) -> np.ndarray:
        return np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    def _gray_small(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim not in (2, 3):
            raise ValueError("CMC cần frame không rỗng dạng ảnh xám hoặc BGR")
        gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        max_width = int(self.cfg_cmc.get("max_width", 480))
        scale = min(1.0, max_width / float(w))
        if scale < 1.0:
            dst = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            gray = cv2.resize(gray, dst, interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
        return np.ascontiguousarray(gray), float(scale)

    def _background_mask(
        self,
        frame_hw: tuple[int, int],
        small_hw: tuple[int, int],
        vehicle_boxes_xyxy: list[tuple[float, float, float, float]],
    ) -> np.ndarray:
        src_h, src_w = frame_hw
        small_h, small_w = small_hw
        sx, sy = small_w / float(src_w), small_h / float(src_h)
        mask = np.full((small_h, small_w), 255, dtype=np.uint8)
        hood_y = int(np.floor(self.hood_cutoff_ratio * small_h))
        mask[max(0, min(small_h, hood_y)):, :] = 0

        margin = float(self.cfg_cmc.get("vehicle_mask_margin", 0.08))
        for box in vehicle_boxes_xyxy:
            x1, y1, x2, y2 = (float(v) for v in box)
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            ax1 = max(0, int(np.floor((x1 - margin * bw) * sx)))
            ay1 = max(0, int(np.floor((y1 - margin * bh) * sy)))
            ax2 = min(small_w, int(np.ceil((x2 + margin * bw) * sx)))
            ay2 = min(small_h, int(np.ceil((y2 + margin * bh) * sy)))
            if ax2 > ax1 and ay2 > ay1:
                mask[ay1:ay2, ax1:ax2] = 0
        return mask

    def _fail(self) -> np.ndarray:
        self.cmc_fail_count += 1
        return self._identity()

    def _estimate_translation(self, prev_pts: np.ndarray, curr_pts: np.ndarray, scale: float) -> np.ndarray:
        cfg = self.cfg_cmc.get("translation", {})
        flow = (curr_pts - prev_pts).astype(np.float64)
        median = np.median(flow, axis=0)
        residual = np.linalg.norm(flow - median, axis=1)
        mad = float(np.median(residual))
        threshold = float(cfg.get("mad_k", 3.0)) * mad + float(cfg.get("mad_floor_px", 0.5))
        inliers = residual <= threshold
        min_inliers = int(cfg.get("min_inliers", 12))
        if int(inliers.sum()) < min_inliers:
            return self._fail()
        translation_small = np.median(flow[inliers], axis=0)
        src_h, src_w = self._prev_src_hw or (0, 0)
        translation = translation_small / scale
        max_shift = float(cfg.get("max_shift_ratio", 0.15)) * src_w
        if float(np.linalg.norm(translation)) > max_shift:
            return self._fail()
        result = self._identity()
        result[:, 2] = translation
        return result

    def _estimate_similarity(self, prev_pts: np.ndarray, curr_pts: np.ndarray, scale: float) -> np.ndarray:
        cfg = self.cfg_cmc.get("similarity", {})
        transform, inlier_mask = cv2.estimateAffinePartial2D(
            prev_pts.astype(np.float32),
            curr_pts.astype(np.float32),
            method=cv2.RANSAC,
        )
        if transform is None or inlier_mask is None:
            return self._fail()
        if int(np.count_nonzero(inlier_mask)) < int(cfg.get("min_inliers", 6)):
            return self._fail()
        transform = transform.astype(np.float64)
        scale_estimate = float(np.hypot(transform[0, 0], transform[1, 0]))
        scale_range = cfg.get("scale", (0.88, 1.12))
        if not float(scale_range[0]) <= scale_estimate <= float(scale_range[1]):
            return self._fail()
        src_h, src_w = self._prev_src_hw or (0, 0)
        tx, ty = transform[0, 2] / scale, transform[1, 2] / scale
        limit = float(cfg.get("max_shift_ratio", 0.25))
        if abs(tx) > limit * src_w or abs(ty) > limit * src_h:
            return self._fail()
        transform[:, 2] /= scale
        return transform

    def estimate(
        self,
        frame_bgr: np.ndarray,
        vehicle_boxes_xyxy: list[tuple[float, float, float, float]],
    ) -> np.ndarray:
        """Return previous→current affine 2x3; rejected estimates return identity."""
        gray, scale = self._gray_small(frame_bgr)
        src_hw = tuple(int(v) for v in frame_bgr.shape[:2])
        previous = self._prev_gray
        previous_hw = self._prev_src_hw
        previous_scale = self._scale
        # Advance the reference frame on every call, including failure/off.
        self._prev_gray = gray
        self._prev_src_hw = src_hw
        self._scale = scale

        mode = str(self.cfg_cmc.get("mode", "translation"))
        if mode not in {"translation", "similarity", "off"}:
            raise ValueError(f"cmc.mode không hỗ trợ: {mode!r}")
        if mode == "off":
            return self._identity()
        if previous is None:
            return self._identity()
        if previous_hw != src_hw or previous_scale != scale or previous.shape != gray.shape:
            return self._fail()

        mask = self._background_mask(src_hw, gray.shape[:2], vehicle_boxes_xyxy)
        max_corners = int(self.cfg_cmc.get("max_corners", 80))
        points = cv2.goodFeaturesToTrack(
            previous,
            maxCorners=max_corners,
            qualityLevel=0.01,
            minDistance=7,
            mask=mask,
            blockSize=3,
            useHarrisDetector=False,
        )
        if points is None or len(points) == 0:
            return self._fail()
        current_points, status, _ = cv2.calcOpticalFlowPyrLK(
            previous, gray, points, None, **self._lk_params
        )
        if current_points is None or status is None:
            return self._fail()
        good = status.reshape(-1).astype(bool)
        prev_pts = points.reshape(-1, 2)[good]
        curr_pts = current_points.reshape(-1, 2)[good]
        finite = np.isfinite(prev_pts).all(axis=1) & np.isfinite(curr_pts).all(axis=1)
        prev_pts, curr_pts = prev_pts[finite], curr_pts[finite]
        if mode == "translation":
            return self._estimate_translation(prev_pts, curr_pts, scale)
        return self._estimate_similarity(prev_pts, curr_pts, scale)
