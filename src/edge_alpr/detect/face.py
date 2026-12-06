"""M4 YOLO face detector used to locate privacy-blur regions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from edge_alpr.backend import OnnxBackend
from edge_alpr.detect.yolo_utils import decode_yolo_batch, prepare_yolo_batch
from edge_alpr.types import Detection
from edge_alpr.zones import is_in_security_zone


FACE_CLASSES: tuple[str, ...] = ("face",)


class FaceDetector:
    """M4 face detector supporting legacy vehicle ROIs and security full frames."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        model_path: str | Path | None = None,
        backend: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.m4_cfg = cfg.get("m4", {})
        self.input_hw = tuple(int(v) for v in self.m4_cfg.get("input_hw", (384, 640)))
        if self.input_hw != (384, 640):
            raise ValueError("m4.input_hw phải khớp hợp đồng security (384, 640)")
        if backend is None:
            configured = cfg.get("models", {}).get("m4") if isinstance(cfg.get("models", {}), Mapping) else None
            path = Path(model_path) if model_path is not None else (
                Path(str(configured)) if configured else Path("weights") / "face_yolo11n.onnx"
            )
            backend = OnnxBackend(
                path,
                expected_module="m4",
                expected_input_hw=self.input_hw,
                expected_classes=FACE_CLASSES,
                provider=str(cfg.get("runtime", {}).get("provider", "auto")),
            )
        self.backend = backend

    def detect_batch(self, rois_bgr: Sequence[np.ndarray]) -> list[list[Detection]]:
        """Run one dynamic batch and retain at most max_faces_per_roi per ROI."""
        if len(rois_bgr) == 0:
            return []
        batch, params = prepare_yolo_batch(rois_bgr, self.input_hw)
        raw = self.backend.run(batch)
        return decode_yolo_batch(
            raw,
            len(FACE_CLASSES),
            [tuple(roi.shape[:2]) for roi in rois_bgr],
            params,
            float(self.m4_cfg.get("score_thresh", 0.45)),
            float(self.m4_cfg.get("nms_iou", 0.50)),
            int(self.m4_cfg.get("max_faces_per_roi", 4)),
        )

    def detect(self, roi_bgr: np.ndarray) -> list[Detection]:
        """Run M4 on one vehicle ROI."""
        return self.detect_batch([roi_bgr])[0]

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        monitor_polygon: list[list[float]] | None = None,
        ignore_polygons: list[list[list[float]]] | None = None,
    ) -> list[tuple[np.ndarray, float]]:
        """Run one full-frame inference and retain faces in configured zones."""
        frame = np.asarray(frame_bgr)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] < 1 or frame.shape[1] < 1:
            raise ValueError("frame_bgr phải có shape (H, W, 3) với kích thước dương")
        batch, params = prepare_yolo_batch([frame], self.input_hw)
        raw = self.backend.run(batch)
        decoded = decode_yolo_batch(
            raw,
            len(FACE_CLASSES),
            [tuple(frame.shape[:2])],
            params,
            float(self.m4_cfg.get("score_thresh", 0.45)),
            float(self.m4_cfg.get("nms_iou", 0.50)),
            int(self.m4_cfg.get("max_det", 50)),
        )[0]
        frame_hw = (int(frame.shape[0]), int(frame.shape[1]))
        if monitor_polygon is None:
            security_cfg = self.cfg.get("security", {})
            configured_monitor = security_cfg.get("monitor_polygon", [])
            monitor_polygon = configured_monitor or None
        if ignore_polygons is None:
            camera_cfg = self.cfg.get("camera", {})
            ignore_polygons = camera_cfg.get("ignore_polygons", [])
        return [
            (detection.box_xyxy.copy(), float(detection.score))
            for detection in decoded
            if is_in_security_zone(
                detection.box_xyxy,
                monitor_polygon,
                ignore_polygons,
                frame_hw,
            )
        ]


__all__ = ["FACE_CLASSES", "FaceDetector"]
