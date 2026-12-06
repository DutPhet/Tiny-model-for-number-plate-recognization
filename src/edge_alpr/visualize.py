"""v5.0 traffic/security frame annotation after privacy transformations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

from edge_alpr.types import FrameResult

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.52
_FONT_THICKNESS = 1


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
def draw_frame_annotations(
    frame_bgr: np.ndarray,
    result: FrameResult,
    cfg: Mapping[str, Any],
    *,
    blur_faces: bool | None = None,
    blur_plates: bool | None = None,
) -> np.ndarray:
    """Render traffic/security results after applying privacy blurs first."""
    frame = np.asarray(frame_bgr).copy()
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame_bgr phải có shape (H, W, 3)")
    height, width = frame.shape[:2]
    privacy = cfg.get("privacy", {})
    faces_blurred = bool(privacy.get("blur_faces", False)) if blur_faces is None else bool(blur_faces)
    plates_blurred = bool(privacy.get("blur_plates", False)) if blur_plates is None else bool(blur_plates)
    kernel_ratio = max(0.01, float(privacy.get("blur_kernel_ratio", 0.25)))

    def pixel_box(value: Any, pad: float = 0.0) -> tuple[int, int, int, int] | None:
        box = np.asarray(value, dtype=np.float64)
        if box.shape != (4,) or not np.all(np.isfinite(box)):
            return None
        bw, bh = max(0.0, float(box[2] - box[0])), max(0.0, float(box[3] - box[1]))
        x1 = max(0, min(width, int(np.floor(box[0] - bw * pad))))
        y1 = max(0, min(height, int(np.floor(box[1] - bh * pad))))
        x2 = max(0, min(width, int(np.ceil(box[2] + bw * pad))))
        y2 = max(0, min(height, int(np.ceil(box[3] + bh * pad))))
        return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None

    def blur_region(bounds: tuple[int, int, int, int]) -> None:
        x1, y1, x2, y2 = bounds
        roi = frame[y1:y2, x1:x2]
        kernel = max(15, int(min(x2 - x1, y2 - y1) * kernel_ratio) | 1)
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (kernel, kernel), 0)

    def polygon_points(polygon: Any) -> np.ndarray | None:
        if not isinstance(polygon, (list, tuple)) or len(polygon) < 3:
            return None
        points = np.asarray(
            [[round(float(point[0]) * width), round(float(point[1]) * height)] for point in polygon],
            dtype=np.int32,
        )
        return points.reshape((-1, 1, 2))

    # Apply privacy transforms before polygons, boxes, and text.
    if result.mode == "security" and faces_blurred:
        pad = float(cfg.get("m4", {}).get("blur_pad_ratio", 0.15))
        for face in result.security_faces:
            bounds = pixel_box(face.face_box_xyxy, pad)
            if bounds is not None:
                blur_region(bounds)
    elif result.mode == "traffic" and plates_blurred:
        for track in result.tracks:
            if track.plate_box_xyxy is not None:
                bounds = pixel_box(track.plate_box_xyxy)
                if bounds is not None:
                    blur_region(bounds)

    yellow = (200, 200, 0)
    if result.mode == "traffic":
        points = polygon_points(cfg.get("camera", {}).get("capture_polygon", []))
        if points is not None:
            cv2.polylines(frame, [points], True, yellow, 1, cv2.LINE_AA)
        placed: list[tuple[int, int, int, int]] = []
        max_iter = min(8, max(0, int(cfg.get("display", {}).get("max_label_iter", 8))))
        for track in result.tracks:
            bounds = pixel_box(track.vehicle_box_xyxy)
            if bounds is None:
                continue
            x1, y1, x2, y2 = bounds
            if track.is_locked:
                color = (40, 200, 40)
            elif track.votes > 0 or track.plate_text:
                color = (0, 200, 255)
            else:
                color = (180, 180, 180)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            if track.plate_box_xyxy is not None:
                plate_box = pixel_box(track.plate_box_xyxy)
                if plate_box is not None:
                    thickness = 1 if track.plate_box_is_estimated else 2
                    cv2.rectangle(frame, plate_box[:2], plate_box[2:], (255, 140, 0), thickness)

            parts = [track.vehicle_class]
            if track.plate_expected:
                parts.append("[BLUR]" if plates_blurred else (track.plate_display or "..."))
                if track.is_locked:
                    parts.append("[OK]")
            label = " ".join(parts)
            label_rect = _pick_label_y(label, x1, y1, x2, placed, height, width, max_iter=max_iter)
            placed.append(label_rect)
            lx1, ly1, lx2, ly2 = label_rect
            if lx2 > lx1 and ly2 > ly1:
                cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), color, cv2.FILLED)
                cv2.putText(frame, label, (lx1 + 2, max(ly1 + 12, ly2 - 2)),
                            _FONT, 0.48, (10, 10, 10), 1, cv2.LINE_AA)

        locked = sum(bool(track.is_locked) for track in result.tracks)
        hud = [
            "Mode: TRAFFIC",
            f"FPS: {float(result.fps):.1f}",
            f"Frame: {result.frame_idx}",
            f"Tracks: {len(result.tracks)}",
            f"Locked: {locked}",
            f"PlateBlur: {'ON' if plates_blurred else 'OFF'}",
        ]
    else:
        points = polygon_points(cfg.get("security", {}).get("monitor_polygon", []))
        if points is not None:
            cv2.polylines(frame, [points], True, yellow, 1, cv2.LINE_AA)
        face_labels: list[tuple[int, int, int, int]] = []
        max_iter = min(8, max(0, int(cfg.get("display", {}).get("max_label_iter", 8))))
        for face in result.security_faces:
            bounds = pixel_box(face.face_box_xyxy)
            if bounds is None:
                continue
            x1, y1, x2, y2 = bounds
            color = (255, 0, 255)
            if face.is_estimated:
                dash = 6
                for x in range(x1, x2, dash * 2):
                    cv2.line(frame, (x, y1), (min(x + dash, x2), y1), color, 1, cv2.LINE_AA)
                    cv2.line(frame, (x, y2), (min(x + dash, x2), y2), color, 1, cv2.LINE_AA)
                for y in range(y1, y2, dash * 2):
                    cv2.line(frame, (x1, y), (x1, min(y + dash, y2)), color, 1, cv2.LINE_AA)
                    cv2.line(frame, (x2, y), (x2, min(y + dash, y2)), color, 1, cv2.LINE_AA)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1 if faces_blurred else 2)
            if not faces_blurred:
                label = f"face #{face.face_id} {face.conf:.2f}"
                label_box = _pick_label_y(label, x1, y1, x2, face_labels,
                                          height, width, max_iter=max_iter)
                face_labels.append(label_box)
                lx1, ly1, lx2, ly2 = label_box
                if lx2 > lx1 and ly2 > ly1:
                    cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (20, 20, 20), cv2.FILLED)
                cv2.putText(frame, label, (lx1 + 2, max(12, ly2 - 2)),
                            _FONT, 0.48, color, 1, cv2.LINE_AA)
        hud = [
            "Mode: SECURITY",
            f"FPS: {float(result.fps):.1f}",
            f"Frame: {result.frame_idx}",
            f"Faces: {len(result.security_faces)}",
            f"FaceBlur: {'ON' if faces_blurred else 'OFF'}",
        ]

    for index, line in enumerate(hud):
        y = min(height - 2, 20 + index * 20)
        (text_w, text_h), _ = cv2.getTextSize(line, _FONT, 0.48, 1)
        cv2.rectangle(frame, (6, max(0, y - text_h - 2)),
                      (min(width - 1, text_w + 12), min(height - 1, y + 2)),
                      (20, 20, 20), cv2.FILLED)
        cv2.putText(frame, line, (8, y), _FONT, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
    return frame

__all__ = ["draw_frame_annotations", "_pick_label_y"]
