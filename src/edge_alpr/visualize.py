"""Hợp đồng hiển thị (Silent Anchor), hysteresis, chiếu lại khung biển & chống đè nhãn (§4.1).

Màu (BGR, cố định — Phụ lục A.1):
  * Xanh lá ``(40, 200, 40)``      — đã khóa.
  * Hổ phách ``(0, 200, 255)``     — đang gom phiếu, chuỗi hợp chuẩn.
  * Xám ``(180, 180, 180)``        — định vị biển, OCR chưa qua cổng.
  * Xanh dương ``(255, 140, 0)``   — khung biển (2 px; 1 px nếu ước lượng).
  * Xám đậm ``(110, 110, 110)``    — debug-draw-all.

Cổng hiển thị (§4.1):
  (a) plate_box_xyxy có & plate_det_conf >= display_min_plate_conf & plate_hits >= display_min_plate_hits
  (b) plate_text hợp chuẩn

Hysteresis: tiếp tục vẽ thêm display_hold_sec sau khung thỏa cuối.
Track đã khóa vẽ suốt đời track.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from edge_alpr.plate.rules import format_plate_display, is_valid_vn_plate
from edge_alpr.types import FrameAlprResult, TrackedPlateResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Màu (BGR) — hằng số cài đặt cố định (Phụ lục A.1, §4.1)
# ---------------------------------------------------------------------------
COLOR_LOCKED_BGR: tuple[int, int, int] = (40, 200, 40)      # xanh lá
COLOR_VOTING_BGR: tuple[int, int, int] = (0, 200, 255)       # hổ phách
COLOR_PLATE_ONLY_BGR: tuple[int, int, int] = (180, 180, 180) # xám
COLOR_PLATE_BOX_BGR: tuple[int, int, int] = (255, 140, 0)   # xanh dương
COLOR_DEBUG_BGR: tuple[int, int, int] = (110, 110, 110)      # xám đậm

# Font và kích thước chữ (cố định)
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.52
_FONT_THICKNESS = 1
_BOX_THICKNESS = 2
_PLATE_BOX_THICKNESS_EST = 1

# ---------------------------------------------------------------------------
# VisualizeState — hysteresis theo track
# ---------------------------------------------------------------------------

class VisualizeState:
    """Trạng thái hysteresis cho từng track (§4.1)."""

    def __init__(self) -> None:
        # {track_id: last_display_ts}
        self._last_display_ts: dict[int, float] = {}
        # {track_id: plate_hits} — đếm số lần M2 thấy biển (không lưu trong types để giữ sạch)
        self._plate_hits: dict[int, int] = {}
        # EMA FPS
        self._fps_ema: float = 0.0
        self._last_frame_ts: float | None = None

    def update_plate_hits(self, track_id: int, has_plate: bool) -> None:
        """Cập nhật số lần M2 phát hiện biển cho track."""
        if has_plate:
            self._plate_hits[track_id] = self._plate_hits.get(track_id, 0) + 1

    def get_plate_hits(self, track_id: int) -> int:
        return self._plate_hits.get(track_id, 0)

    def mark_displayed(self, track_id: int, ts: float) -> None:
        self._last_display_ts[track_id] = ts

    def should_display(
        self,
        v: TrackedPlateResult,
        ts: float,
        display_cfg: dict[str, Any],
        single_shot: bool = False,
        max_coast_sec: float = 0.85,
    ) -> bool:
        """Kiểm tra cổng hiển thị + hysteresis (§4.1)."""
        display_min_conf = float(display_cfg.get("display_min_plate_conf", 0.50))
        display_hold_sec = float(display_cfg.get("display_hold_sec", 1.0))
        if single_shot:
            min_hits = int(display_cfg.get("display_min_plate_hits_single_shot", 1))
        else:
            min_hits = int(display_cfg.get("display_min_plate_hits", 2))

        tid = v.track_id

        # Track đã khóa vẽ suốt đời (§4.1)
        if v.is_locked:
            self.mark_displayed(tid, ts)
            return True

        if not single_shot and v.time_since_update_sec > max_coast_sec:
            return False

        # Điều kiện (a): plate_box và conf đủ và hits đủ
        hits = self.get_plate_hits(tid)
        cond_a = (
            v.plate_box_xyxy is not None
            and v.plate_det_conf is not None
            and v.plate_det_conf >= display_min_conf
            and hits >= min_hits
        )

        # Điều kiện (b): có plate_text hợp chuẩn
        cond_b = v.plate_text is not None and bool(v.plate_text) and is_valid_vn_plate(v.plate_text)

        if cond_a or cond_b:
            self.mark_displayed(tid, ts)
            return True

        # Hysteresis: tiếp tục vẽ trong display_hold_sec
        last_ts = self._last_display_ts.get(tid, -1e9)
        if (ts - last_ts) <= display_hold_sec:
            return True

        return False

    def on_track_removed(self, track_id: int) -> None:
        self._last_display_ts.pop(track_id, None)
        self._plate_hits.pop(track_id, None)

    def update_fps_ema(self, ts: float, alpha: float = 0.1) -> float:
        """Cập nhật EMA tốc độ xử lý, trả FPS hiện tại (§4.1)."""
        if self._last_frame_ts is not None:
            dt = ts - self._last_frame_ts
            if dt > 0:
                instant_fps = 1.0 / dt
                if self._fps_ema <= 0:
                    self._fps_ema = instant_fps
                else:
                    self._fps_ema = alpha * instant_fps + (1 - alpha) * self._fps_ema
        self._last_frame_ts = ts
        return self._fps_ema


# ---------------------------------------------------------------------------
# Hàm hỗ trợ vẽ
# ---------------------------------------------------------------------------

def _rects_overlap(r1: tuple[int, int, int, int], r2: tuple[int, int, int, int]) -> bool:
    """Kiểm tra hai hình chữ nhật có giao nhau không."""
    return not (r1[2] <= r2[0] or r2[2] <= r1[0] or r1[3] <= r2[1] or r2[3] <= r1[1])


def _clamp(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, val))


def _pick_label_y(
    label_text: str,
    bx1: int, by1: int, bx2: int,
    placed: list[tuple[int, int, int, int]],
    H: int, W: int,
    max_iter: int = 8,
) -> tuple[int, int, int, int]:
    """Chọn vị trí nhãn, chống đè tối đa max_iter vòng (§4.1).

    Returns (lx1, ly1, lx2, ly2) của hình chữ nhật nhãn.
    """
    (tw, th), _ = cv2.getTextSize(label_text, _FONT, _FONT_SCALE, _FONT_THICKNESS)

    # Khởi tạo tất cả biến trước vòng lặp (§4.1)
    lx1: int = bx1
    ly1: int = max(by1 - 6 - th, th + 6) - th  # top-left y của rect
    lx2: int = lx1 + tw + 4
    ly2: int = ly1 + th + 4
    # label_y theo spec = max(y1 - 6, th + 6) là baseline text
    label_y_baseline: int = max(by1 - 6, th + 6)
    # Hình chữ nhật nhãn: đặt ngay dưới baseline
    ly1 = label_y_baseline - th - 2
    ly2 = label_y_baseline + 2
    lx1 = bx1
    lx2 = lx1 + tw + 4
    # Kẹp trong khung
    lx2 = _clamp(lx2, 0, W)
    lx1 = _clamp(lx1, 0, W)
    ly1 = _clamp(ly1, 0, H)
    ly2 = _clamp(ly2, 0, H)

    candidate: tuple[int, int, int, int] = (lx1, ly1, lx2, ly2)
    collided = False
    for _ in range(max_iter):
        collided = any(_rects_overlap(candidate, p) for p in placed)
        if not collided:
            break
        # Dịch xuống: ly2 của candidate + th + 8
        new_ly1 = candidate[3] + 8
        new_ly2 = new_ly1 + (candidate[3] - candidate[1])
        candidate = (candidate[0], new_ly1, candidate[2], new_ly2)
        # Kẹp trong khung
        candidate = (
            _clamp(candidate[0], 0, W),
            _clamp(candidate[1], 0, H),
            _clamp(candidate[2], 0, W),
            _clamp(candidate[3], 0, H),
        )

    if collided:
        # Fallback: đặt nhãn bên trong đỉnh box xe (§4.1)
        candidate = (bx1, by1 + 2, _clamp(bx1 + tw + 4, 0, W), _clamp(by1 + th + 6, 0, H))

    return candidate


# ---------------------------------------------------------------------------
# render_frame — API công khai
# ---------------------------------------------------------------------------

def render_frame(
    frame_bgr: np.ndarray,
    result: FrameAlprResult,
    cfg: dict[str, Any],
    *,
    viz_state: VisualizeState | None = None,
    debug_draw_all: bool = False,
    blur_plates: bool = False,
    tier: str | None = None,
    single_shot: bool = False,
    is_live: bool | None = None,
) -> np.ndarray:
    """Vẽ khung kết quả theo hợp đồng hiển thị §4.1.

    Parameters
    ----------
    frame_bgr:
        Khung BGR để vẽ lên (bản sao hoặc original).
    result:
        ``FrameAlprResult`` từ pipeline.
    cfg:
        ``config.inference`` (toàn bộ dict cấu hình).
    viz_state:
        Đối tượng lưu trạng thái hysteresis & FPS EMA; ``None`` → không hysteresis.
    debug_draw_all:
        Nếu ``True``, vẽ cả track chưa qua cổng hiển thị (màu xám đậm).
    blur_plates:
        Làm mờ vùng biển số trên khung xuất (§4.2).
    tier:
        Tên Tier hiển thị trên HUD.
    single_shot:
        Chế độ ảnh đơn — dùng ``display_min_plate_hits_single_shot``.

    Returns
    -------
    ndarray
        Khung BGR đã vẽ.
    """
    display_cfg: dict[str, Any] = cfg.get("display", {})
    plate_rules: dict[str, Any] = cfg.get("_plate_rules", {})

    H, W = frame_bgr.shape[:2]
    ts = result.timestamp_sec
    placed_labels: list[tuple[int, int, int, int]] = []

    # EMA FPS
    fps_val = 0.0
    if viz_state is not None:
        fps_val = viz_state.update_fps_ema(ts)

    # Cập nhật plate_hits từ kết quả hiện tại
    if viz_state is not None:
        for v in result.vehicles:
            has_plate = (
                v.plate_box_xyxy is not None
                and v.plate_det_conf is not None
                and (v.plate_det_conf or 0.0) >= float(display_cfg.get("display_min_plate_conf", 0.50))
                and not v.plate_box_is_estimated
            )
            viz_state.update_plate_hits(v.track_id, has_plate)

    locked_count = sum(1 for v in result.vehicles if v.is_locked)

    # --- Vẽ từng vehicle ---
    for v in result.vehicles:
        tid = v.track_id

        # Kiểm tra cổng hiển thị
        should_draw = False
        if viz_state is not None:
            should_draw = viz_state.should_display(
                v,
                ts,
                display_cfg,
                single_shot=single_shot,
                max_coast_sec=float(cfg.get("tracker", {}).get("max_coast_sec", 0.85)),
            )
        else:
            # Không có state: kiểm tra điều kiện tức thì
            min_hits_key = "display_min_plate_hits_single_shot" if single_shot else "display_min_plate_hits"
            min_hits = int(display_cfg.get(min_hits_key, 1 if single_shot else 2))
            min_conf = float(display_cfg.get("display_min_plate_conf", 0.50))
            cond_a = (
                single_shot
                and
                v.plate_box_xyxy is not None
                and v.plate_det_conf is not None
                and v.plate_det_conf >= min_conf
                and min_hits <= 1
                and not v.plate_box_is_estimated
            )
            cond_b = v.plate_text is not None and bool(v.plate_text) and is_valid_vn_plate(v.plate_text)
            should_draw = cond_a or cond_b or v.is_locked

        # Debug-draw-all: vẽ nhẹ track chưa hiển thị
        if not should_draw:
            if debug_draw_all:
                bx = v.vehicle_box_xyxy
                bx1, by1, bx2, by2 = int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3])
                cv2.rectangle(frame_bgr, (bx1, by1), (bx2, by2), COLOR_DEBUG_BGR, 1)
                debug_label = f"#{tid} {v.vehicle_class}"
                (tw, th), _ = cv2.getTextSize(debug_label, _FONT, 0.42, 1)
                ly = max(by1 - 4, th + 2)
                cv2.putText(frame_bgr, debug_label, (bx1, ly), _FONT, 0.42, COLOR_DEBUG_BGR, 1, cv2.LINE_AA)
            continue

        bx = v.vehicle_box_xyxy
        bx1, by1, bx2, by2 = int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3])

        # Chọn màu box xe
        if v.is_locked:
            box_color = COLOR_LOCKED_BGR
        elif v.plate_text:
            box_color = COLOR_VOTING_BGR
        else:
            box_color = COLOR_PLATE_ONLY_BGR

        cv2.rectangle(frame_bgr, (bx1, by1), (bx2, by2), box_color, _BOX_THICKNESS)

        # Vẽ khung biển (§4.1)
        if v.plate_box_xyxy is not None:
            pb = v.plate_box_xyxy
            pb1 = (int(pb[0]), int(pb[1]))
            pb2 = (int(pb[2]), int(pb[3]))
            plate_thickness = _PLATE_BOX_THICKNESS_EST if v.plate_box_is_estimated else _BOX_THICKNESS

            # Làm mờ vùng biển (§4.2 --blur-plates)
            if blur_plates:
                px1, py1, px2, py2 = max(0, pb1[0]), max(0, pb1[1]), min(W, pb2[0]), min(H, pb2[1])
                if px2 > px1 and py2 > py1:
                    roi = frame_bgr[py1:py2, px1:px2]
                    blurred = cv2.GaussianBlur(roi, (21, 21), 0)
                    frame_bgr[py1:py2, px1:px2] = blurred

            cv2.rectangle(frame_bgr, pb1, pb2, COLOR_PLATE_BOX_BGR, plate_thickness)

        # Dựng nhãn — tính lại plate_display mỗi khung vẽ (§4.1)
        plate_display_str = ""
        if v.plate_text:
            plate_display_str = format_plate_display(v.plate_text, v.vehicle_class, plate_rules)
            if v.is_locked:
                plate_display_str += " [OK]"

        label = v.vehicle_class
        if plate_display_str:
            label = f"{v.vehicle_class} {plate_display_str}"

        # Thêm ký hiệu loại hình sử dụng (§4.1)
        if v.usage_category:
            label += f" {v.usage_category}"

        # Chống đè nhãn (§4.1) — tất cả biến được khởi tạo trước vòng lặp
        label_rect = _pick_label_y(label, bx1, by1, bx2, placed_labels, H, W,
                                    max_iter=int(display_cfg.get("max_label_iter", 8)))
        placed_labels.append(label_rect)

        # Vẽ nền nhãn
        lx1, ly1, lx2, ly2 = label_rect
        cv2.rectangle(frame_bgr, (lx1, ly1), (lx2, ly2), box_color, cv2.FILLED)
        # Vẽ chữ (màu đen trên nền màu)
        text_x = lx1 + 2
        text_y = ly2 - 2
        cv2.putText(frame_bgr, label, (text_x, text_y), _FONT, _FONT_SCALE,
                    (10, 10, 10), _FONT_THICKNESS, cv2.LINE_AA)

    # --- HUD góc trên-trái (§4.1) ---
    _draw_hud(
        frame_bgr,
        fps=fps_val,
        frame_idx=result.frame_idx,
        n_tracks=len(result.vehicles),
        n_locked=locked_count,
        dropped=result.dropped_frames,
        tier=tier,
        is_live=(not single_shot if is_live is None else is_live),
    )

    return frame_bgr


def _draw_hud(
    frame: np.ndarray,
    fps: float,
    frame_idx: int,
    n_tracks: int,
    n_locked: int,
    dropped: int,
    tier: str | None,
    is_live: bool,
) -> None:
    """Vẽ HUD góc trên-trái (§4.1): FPS, Frame, Tracks, Locked, Dropped, Tier."""
    H, W = frame.shape[:2]
    lines: list[str] = [
        f"FPS: {fps:.1f}",
        f"Frame: {frame_idx}",
        f"Tracks: {n_tracks}",
        f"Locked: {n_locked}",
    ]
    if is_live:
        lines.append(f"Dropped: {dropped}")
    if tier:
        lines.append(f"Tier: {tier}")

    x0, y0 = 8, 20
    bg_color = (20, 20, 20)
    text_color = (220, 220, 220)
    line_h = 20

    for i, line in enumerate(lines):
        y = y0 + i * line_h
        (tw, th), _ = cv2.getTextSize(line, _FONT, 0.48, 1)
        cv2.rectangle(frame, (x0 - 2, y - th - 2), (x0 + tw + 2, y + 2), bg_color, cv2.FILLED)
        cv2.putText(frame, line, (x0, y), _FONT, 0.48, text_color, 1, cv2.LINE_AA)
