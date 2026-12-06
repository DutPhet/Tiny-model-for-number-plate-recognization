"""M2 — Batch plate localization, crop extraction and sharpness (§3.3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from edge_alpr.backend import OnnxBackend
from edge_alpr.exceptions import ContractMismatchError
from edge_alpr.types import Detection, LetterboxInfo, PLATE_LAYOUTS
from edge_alpr.detect.vehicle import _model_color, _normalized_chw
from edge_alpr.detect.yolo_utils import decode_yolo_batch, prepare_yolo_batch


PLATE_CLASSES: tuple[str, ...] = PLATE_LAYOUTS


def crop_plate_from_roi(
    roi_bgr: np.ndarray,
    plate_box_roi: np.ndarray,
    crop_pad_ratio: float = 0.04,
) -> np.ndarray:
    """Expand an ROI-local plate box by a symmetric margin and return a copy."""
    roi = np.asarray(roi_bgr)
    if roi.ndim != 3 or roi.shape[2] != 3:
        raise ValueError("roi_bgr phải có shape (H, W, 3)")
    box = np.asarray(plate_box_roi, dtype=np.float64)
    if box.shape != (4,):
        raise ValueError("plate_box_roi phải có shape (4,)")
    if crop_pad_ratio < 0.0:
        raise ValueError("crop_pad_ratio không được âm")
    empty = np.empty((0, 0, 3), dtype=roi.dtype)
    if roi.shape[0] < 1 or roi.shape[1] < 1:
        return empty
    width = float(box[2] - box[0])
    height = float(box[3] - box[1])
    if not np.all(np.isfinite(box)) or width <= 0.0 or height <= 0.0:
        return empty
    x1 = max(0, int(np.floor(box[0] - crop_pad_ratio * width)))
    y1 = max(0, int(np.floor(box[1] - crop_pad_ratio * height)))
    x2 = min(roi.shape[1], int(np.ceil(box[2] + crop_pad_ratio * width)))
    y2 = min(roi.shape[0], int(np.ceil(box[3] + crop_pad_ratio * height)))
    if x2 <= x1 or y2 <= y1:
        return empty
    return roi[y1:y2, x1:x2].copy()


def compute_plate_sharpness(
    plate_crop: np.ndarray,
    *,
    target_height: int = 48,
    min_height: int = 8,
    min_width: int = 16,
) -> float | None:
    """Tính phương sai Laplacian sau chuẩn hóa chiều cao (§3.3).

    `None` cho crop rỗng hoặc thấp hơn sàn kỹ thuật; ngưỡng OCR được hiệu chuẩn
    riêng trong `ocr_voting.min_sharpness`.
    """
    if plate_crop is None or plate_crop.size == 0 or plate_crop.ndim not in (2, 3):
        return None
    h, w = plate_crop.shape[:2]
    if h < min_height or w < min_width or target_height <= 0:
        return None
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY) if plate_crop.ndim == 3 else plate_crop
    target_w = max(1, int(round(w * target_height / h)))
    interpolation = cv2.INTER_AREA if target_height < h else cv2.INTER_LINEAR
    normalized = cv2.resize(gray, (target_w, target_height), interpolation=interpolation)
    laplacian = cv2.Laplacian(normalized, cv2.CV_64F)
    return float(laplacian.var())


def _boxes_from_raw(raw_roi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores_by_class = np.asarray(raw_roi[4:6], dtype=np.float32)
    cls_ids = np.argmax(scores_by_class, axis=0)
    scores = np.max(scores_by_class, axis=0)
    cx, cy, width, height = np.asarray(raw_roi[:4], dtype=np.float32)
    boxes = np.column_stack(
        (cx - width * 0.5, cy - height * 0.5, cx + width * 0.5, cy + height * 0.5)
    )
    return boxes, scores, cls_ids


class PlateDetector:
    """Bộ định vị M2 theo batch động `1 <= B <= priority.k` trên ROI nguồn."""

    def __init__(
        self,
        cfg: Mapping[str, Any] | Any,
        model_path: str | Path | Any | None = None,
        backend: Any | Mapping[str, Any] | None = None,
    ) -> None:
        # Keep VehicleDetector/PlateDetector call sites from the current runtime.
        if isinstance(backend, Mapping) and hasattr(model_path, "input") and hasattr(model_path, "output"):
            legacy_backend, legacy_meta, legacy_cfg = cfg, model_path, backend
            self._legacy_api = True
            self.backend = legacy_backend
            self.meta = legacy_meta
            self.cfg = legacy_cfg
        else:
            self._legacy_api = False
            if not isinstance(cfg, Mapping):
                raise TypeError("cfg phải là mapping cấu hình")
            self.cfg = cfg
            self.meta = None
            self.input_hw = tuple(int(v) for v in cfg.get("roi", {}).get("letterbox_hw", (384, 384)))
            if len(self.input_hw) != 2:
                raise ValueError("roi.letterbox_hw phải có thứ tự (H, W)")
            if backend is None:
                configured = cfg.get("models", {}).get("m2") if isinstance(cfg.get("models", {}), Mapping) else None
                path = Path(model_path) if isinstance(model_path, (str, Path)) else (
                    Path(str(configured)) if configured else Path("weights") / "plate_yolo11n.onnx"
                )
                backend = OnnxBackend(
                    path,
                    expected_module="m2",
                    expected_input_hw=self.input_hw,
                    expected_classes=PLATE_CLASSES,
                    provider=str(cfg.get("runtime", {}).get("provider", "auto")),
                )
            self.backend = backend
            return

        meta = self.meta
        if meta.module != "m2_plate":
            raise ContractMismatchError(f"PlateDetector cần module='m2_plate', nhận {meta.module!r}")
        if meta.output.get("layout") != "yolo_cxcywh_cls":
            raise ContractMismatchError(
                f"m2_plate: output.layout không được hỗ trợ: {meta.output.get('layout')!r}"
            )
        if meta.class_names != list(PLATE_LAYOUTS):
            raise ContractMismatchError(f"m2_plate: class_names phải theo thứ tự {PLATE_LAYOUTS}")
        if tuple(meta.input.get("shape", ())[-2:]) != (320, 320):
            raise ContractMismatchError("m2_plate: input.shape phải có HxW=(320, 320)")
        if tuple(meta.output.get("shape", ())[-2:]) != (6, 2100):
            raise ContractMismatchError("m2_plate: output.shape phải là (B, 6, 2100)")

    def preprocess_batch(self, rois_bgr: list[np.ndarray]) -> tuple[np.ndarray, list[LetterboxInfo]]:
        """Letterbox mỗi ROI độc lập, chuẩn hóa sidecar và trả batch NCHW liền mạch."""
        if not rois_bgr:
            raise ValueError("M2 cần ít nhất một ROI")
        k = int(self.cfg.get("priority", {}).get("k", len(rois_bgr)))
        if len(rois_bgr) > k:
            raise ValueError(f"M2 batch={len(rois_bgr)} vượt priority.k={k}")
        tensors: list[np.ndarray] = []
        infos: list[LetterboxInfo] = []
        from edge_alpr.postprocess import letterbox

        for roi in rois_bgr:  # B <= K (normally 1 or 2), never an anchor loop.
            if roi is None or roi.size == 0:
                raise ValueError("M2 không nhận ROI rỗng")
            model_image = _model_color(roi, self.meta)
            boxed, info = letterbox(model_image, self.meta)
            tensors.append(_normalized_chw(boxed, self.meta))
            infos.append(info)
        return np.ascontiguousarray(np.stack(tensors, axis=0)), infos

    def preprocess(self, frame_full: np.ndarray) -> tuple[np.ndarray, LetterboxInfo]:
        """Adapter một ROI cho Protocol `Detector` ở §5.2."""
        batch, infos = self.preprocess_batch([frame_full])
        return batch, infos[0]

    def decode(self, raw: np.ndarray, lb: LetterboxInfo) -> list[Detection]:
        """Adapter giải mã một output M2 theo Protocol `Detector` ở §5.2."""
        if self.meta.output.get("layout") != "yolo_cxcywh_cls":
            raise ContractMismatchError(
                f"m2_plate: output.layout không được hỗ trợ: {self.meta.output.get('layout')!r}"
            )
        output = np.asarray(raw)
        if output.ndim == 3:
            if output.shape[0] != 1:
                raise ValueError("PlateDetector.decode chỉ giải mã một ROI; dùng detect_batch cho batch")
            output = output[0]
        if output.shape != (6, 2100):
            raise ContractMismatchError(f"m2_plate: output phải là (1, 6, 2100), nhận {output.shape}")
        boxes, scores, cls_ids = _boxes_from_raw(output)
        m2_cfg = self.cfg.get("m2", self.cfg)
        candidates = np.flatnonzero(scores >= float(m2_cfg.get("score_thresh", 0.40)))
        if candidates.size == 0:
            return []
        from edge_alpr.postprocess import nms_xyxy, unletterbox_xyxy

        keep_local = nms_xyxy(
            boxes[candidates], scores[candidates],
            float(m2_cfg.get("nms_iou", 0.50)), int(m2_cfg.get("top_k", 1)),
        )
        selected = candidates[keep_local]
        mapped = unletterbox_xyxy(boxes[selected], lb)
        return [
            Detection(
                box_xyxy=tuple(float(v) for v in mapped[j]),
                y2_raw=float(mapped[j, 3]),
                score=float(scores[index]),
                cls_id=int(cls_ids[index]),
                touched_bottom=False,
            )
            for j, index in enumerate(selected)
        ]

    def detect_batch(
        self,
        rois_bgr: Sequence[np.ndarray],
        *,
        roi_origins: Sequence[tuple[int, int]] | None = None,
        vehicle_boxes_xyxy: Sequence[tuple[float, float, float, float]] | None = None,
        vehicle_y2_raw: Sequence[float] | None = None,
    ) -> list[list[Detection]] | list[dict[str, Any] | None]:
        """Suy luận batch, NMS per-ROI, kiểm tra xe và cắt crop biển.

        Context tùy chọn ánh xạ ROI lên `frame_full`. Khi không truyền, ROI được
        coi là toàn bộ box xe với origin `(0, 0)`; plate worker nên truyền context
        lấy từ `RoiJob` để tạo `plate_box_xyxy` và `plate_box_rel` chính xác.
        """
        if not self._legacy_api:
            rois_bgr = list(rois_bgr)
            if len(rois_bgr) == 0:
                return []
            valid_indices = [
                index
                for index, roi in enumerate(rois_bgr)
                if roi is not None
                and roi.ndim == 3
                and roi.shape[0] >= 1
                and roi.shape[1] >= 1
            ]
            if not valid_indices:
                return [[] for _ in rois_bgr]
            valid_rois = [rois_bgr[index] for index in valid_indices]
            batch, params = prepare_yolo_batch(valid_rois, self.input_hw)
            raw = self.backend.run(batch)
            decoded = decode_yolo_batch(
                raw,
                len(PLATE_CLASSES),
                [tuple(roi.shape[:2]) for roi in valid_rois],
                params,
                float(self.cfg.get("m2", {}).get("score_thresh", 0.40)),
                float(self.cfg.get("m2", {}).get("nms_iou", 0.50)),
                int(self.cfg.get("m2", {}).get("top_k", 1)),
            )
            results: list[list[Detection]] = [[] for _ in rois_bgr]
            for index, detections in zip(valid_indices, decoded):
                results[index] = detections
            return results

        rois_bgr = list(rois_bgr)
        from edge_alpr.postprocess import nms_xyxy, unletterbox_xyxy

        batch, infos = self.preprocess_batch(rois_bgr)
        raw = np.asarray(self.backend.run(batch))
        expected = (len(rois_bgr), 6, 2100)
        if raw.shape != expected:
            raise ContractMismatchError(f"m2_plate: output phải là {expected}, nhận {raw.shape}")
        if self.meta.output.get("layout") != "yolo_cxcywh_cls":
            raise ContractMismatchError(
                f"m2_plate: output.layout không được hỗ trợ: {self.meta.output.get('layout')!r}"
            )

        count = len(rois_bgr)
        origins = list(roi_origins) if roi_origins is not None else [(0, 0)] * count
        if len(origins) != count:
            raise ValueError("roi_origins phải có cùng số phần tử với rois_bgr")
        if vehicle_boxes_xyxy is None:
            vehicle_boxes = [
                (float(origins[i][0]), float(origins[i][1]),
                 float(origins[i][0] + roi.shape[1]), float(origins[i][1] + roi.shape[0]))
                for i, roi in enumerate(rois_bgr)
            ]
        else:
            vehicle_boxes = list(vehicle_boxes_xyxy)
            if len(vehicle_boxes) != count:
                raise ValueError("vehicle_boxes_xyxy phải có cùng số phần tử với rois_bgr")
        raw_y2 = list(vehicle_y2_raw) if vehicle_y2_raw is not None else [None] * count
        if len(raw_y2) != count:
            raise ValueError("vehicle_y2_raw phải có cùng số phần tử với rois_bgr")

        m2_cfg = self.cfg.get("m2", self.cfg)
        threshold = float(m2_cfg.get("score_thresh", 0.40))
        nms_iou = float(m2_cfg.get("nms_iou", 0.50))
        top_k = int(m2_cfg.get("top_k", 1))
        pad_ratio = float(m2_cfg.get("crop_pad_ratio", 0.04))
        min_h = int(m2_cfg.get("min_crop_h_px", 8))
        min_w = int(m2_cfg.get("min_crop_w_px", 16))
        sharp_h = int(m2_cfg.get("sharpness_norm_h", 48))
        if top_k < 1:
            raise ValueError("m2.top_k phải >= 1")

        results: list[dict[str, Any] | None] = []
        for i, roi in enumerate(rois_bgr):
            boxes_model, scores, cls_ids = _boxes_from_raw(raw[i])
            candidates = np.flatnonzero(np.isfinite(scores) & (scores >= threshold))
            if candidates.size == 0:
                results.append(None)
                continue
            candidate_boxes = boxes_model[candidates]
            candidate_scores = scores[candidates]
            keep_local = nms_xyxy(candidate_boxes, candidate_scores, nms_iou, top_k)
            if keep_local.size == 0:
                results.append(None)
                continue
            selected = int(candidates[int(keep_local[0])])
            local_box = unletterbox_xyxy(boxes_model[selected:selected + 1], infos[i])[0]
            ox, oy = origins[i]
            full_box = local_box + np.asarray([ox, oy, ox, oy], dtype=np.float32)
            confidence = float(scores[selected])
            layout = PLATE_LAYOUTS[int(cls_ids[selected])]
            vehicle_box = np.asarray(vehicle_boxes[i], dtype=np.float32)
            center = (full_box[:2] + full_box[2:]) * 0.5
            inside = bool(
                vehicle_box[0] <= center[0] <= vehicle_box[2]
                and vehicle_box[1] <= center[1] <= vehicle_box[3]
            )
            if not inside:
                results.append({
                    "plate_box_xyxy": None,
                    "plate_box_rel": None,
                    "plate_det_conf": None,
                    "plate_layout": None,
                    "plate_crop": None,
                    "sharpness": None,
                    "rejected_reason": "center_outside_vehicle",
                })
                continue

            ref_box = vehicle_box.copy()
            if raw_y2[i] is not None:
                ref_box[3] = float(raw_y2[i])
            ref_w = float(ref_box[2] - ref_box[0])
            ref_h = float(ref_box[3] - ref_box[1])
            if ref_w <= 0.0 or ref_h <= 0.0:
                raise ValueError(f"B_ref không hợp lệ cho ROI {i}: {ref_box.tolist()}")
            rel = (
                (full_box[0] - ref_box[0]) / ref_w,
                (full_box[1] - ref_box[1]) / ref_h,
                (full_box[2] - ref_box[0]) / ref_w,
                (full_box[3] - ref_box[1]) / ref_h,
            )

            # Crop remains in the original source-resolution ROI and is padded
            # symmetrically by the configured fraction of the detected box.
            roi_h, roi_w = roi.shape[:2]
            local_x1, local_y1, local_x2, local_y2 = local_box
            box_w = max(0.0, float(local_x2 - local_x1))
            box_h = max(0.0, float(local_y2 - local_y1))
            x1 = max(0, int(np.floor(local_x1 - pad_ratio * box_w)))
            y1 = max(0, int(np.floor(local_y1 - pad_ratio * box_h)))
            x2 = min(roi_w, int(np.ceil(local_x2 + pad_ratio * box_w)))
            y2 = min(roi_h, int(np.ceil(local_y2 + pad_ratio * box_h)))
            crop = roi[y1:y2, x1:x2].copy() if x2 > x1 and y2 > y1 else None
            if crop is None or crop.shape[0] < min_h or crop.shape[1] < min_w:
                results.append({
                    "plate_box_xyxy": tuple(float(v) for v in full_box),
                    "plate_box_rel": tuple(float(v) for v in rel),
                    "plate_det_conf": confidence,
                    "plate_layout": layout,
                    "plate_crop": None,
                    "sharpness": None,
                    "rejected_reason": "quality_gate",
                })
                continue
            sharpness = compute_plate_sharpness(
                crop, target_height=sharp_h, min_height=min_h, min_width=min_w
            )
            results.append({
                "plate_box_xyxy": tuple(float(v) for v in full_box),
                "plate_box_rel": tuple(float(v) for v in rel),
                "plate_det_conf": confidence,
                "plate_layout": layout,
                "plate_crop": crop,
                "sharpness": sharpness,
                "rejected_reason": None,
            })
        return results

    def detect(self, roi_bgr: np.ndarray) -> list[Detection]:
        """Run M2 for a single vehicle ROI and return ROI-local plate boxes."""
        if self._legacy_api:
            raise RuntimeError("detect() của API mới không dùng với constructor legacy")
        return self.detect_batch([roi_bgr])[0]  # type: ignore[return-value]
