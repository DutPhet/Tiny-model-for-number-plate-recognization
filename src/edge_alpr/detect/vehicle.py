"""M1 — Phát hiện và phân loại bốn lớp phương tiện (§3.1)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from edge_alpr.backend import OnnxBackend, unletterbox_boxes
from edge_alpr.exceptions import ContractMismatchError
from edge_alpr.model_paths import default_weight_path
from edge_alpr.types import Detection, LetterboxInfo, VEHICLE_CLASSES
from edge_alpr.detect.yolo_utils import decode_yolo_batch, nms_boxes, prepare_yolo_batch
from edge_alpr.zones import filter_vehicle_geometry, is_in_ignore_zones


_DTYPES: dict[str, np.dtype[Any]] = {
    "float16": np.dtype(np.float16),
    "float32": np.dtype(np.float32),
    "uint8": np.dtype(np.uint8),
    "int8": np.dtype(np.int8),
}


def _channel_values(value: Any, name: str) -> np.ndarray:
    values = np.asarray(value, dtype=np.float32)
    if values.ndim == 0:
        values = np.repeat(values.reshape(1), 3)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ContractMismatchError(f"preprocess.{name} phải là số hữu hạn hoặc ba số")
    if name == "std" and np.any(values == 0.0):
        raise ContractMismatchError("preprocess.std không được bằng 0")
    return values.reshape(1, 1, 3)


def _normalized_chw(image: np.ndarray, meta: Any) -> np.ndarray:
    cfg = meta.input
    dtype_name = str(cfg.get("dtype", "float32"))
    if dtype_name not in _DTYPES:
        raise ContractMismatchError(f"{meta.module}: input.dtype không hỗ trợ: {dtype_name!r}")
    values = image.astype(np.float32, copy=False) * float(cfg["scale"])
    mean = np.asarray(cfg["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg["std"], dtype=np.float32).reshape(1, 1, 3)
    values = (values - mean) / std
    chw = np.ascontiguousarray(values.transpose(2, 0, 1), dtype=_DTYPES[dtype_name])
    return chw


def _model_color(image_bgr: np.ndarray, meta: Any) -> np.ndarray:
    color_order = meta.input.get("color_order")
    if color_order == "RGB":
        if image_bgr.ndim == 2:
            return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if color_order == "BGR":
        if image_bgr.ndim == 2:
            return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        if image_bgr.ndim == 3 and image_bgr.shape[2] == 3:
            return image_bgr
    raise ContractMismatchError(f"{meta.module}: input.color_order phải là RGB hoặc BGR")


def _merge_vehicle_detections(detections: list[Detection]) -> list[Detection]:
    """Resolve coincident classes and consolidate compatible parts of one vehicle."""
    ranked = sorted(detections, key=lambda d: -d.score)
    # Compare original observations for class conflicts. A larger union alone is
    # insufficient evidence to suppress another class in the adjacent lane.
    filtered: list[Detection] = []
    for det in ranked:
        if any(prev.cls_id != det.cls_id and _pair_geometry(prev, det)[0] >= 0.55
               for prev in filtered):
            continue
        filtered.append(det)

    merged: list[Detection] = []
    while filtered:
        winner, *rest = filtered
        remaining: list[Detection] = []
        parts = [winner]
        for det in rest:
            if det.cls_id != winner.cls_id:
                remaining.append(det)
                continue
            # Always test against the original best box. Chaining unions in
            # stopped traffic can swallow several distinct riders in a queue.
            iou, ioa, center_dx, bottom_dy, area_ratio = _pair_geometry(winner, det)
            nested = ioa >= 0.75 and center_dx <= 0.45 and (area_ratio < 0.45 or bottom_dy <= 0.20)
            split = bottom_dy <= 0.15 and center_dx <= 0.40 and (iou >= 0.42 or ioa >= 0.65)
            if nested or split:
                parts.append(det)
            else:
                remaining.append(det)
        if len(parts) > 1:
            boxes = np.stack([part.box_xyxy for part in parts])
            union = np.r_[boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)]
            winner = Detection(union, score=winner.score, cls_id=winner.cls_id,
                               y2_raw=max(part.y2_raw for part in parts),
                               touched_bottom=any(part.touched_bottom for part in parts))
        # A union can introduce a new overlap with a stronger class winner.
        if not any(prev.cls_id != winner.cls_id and _pair_geometry(prev, winner)[0] >= 0.55
                   for prev in merged):
            merged.append(winner)
        filtered = remaining
    return merged


def _pair_geometry(a: Detection, b: Detection) -> tuple[float, float, float, float, float]:
    ax, ay, ar, ab = map(float, a.box_xyxy)
    bx, by, br, bb = map(float, b.box_xyxy)
    aw, ah, bw, bh = ar - ax, ab - ay, br - bx, bb - by
    inter = max(0.0, min(ar, br) - max(ax, bx)) * max(0.0, min(ab, bb) - max(ay, by))
    small, large = sorted((aw * ah, bw * bh))
    return (inter / (small + large - inter), inter / small,
            abs(ax + ar - bx - br) / (2 * min(aw, bw)), abs(ab - bb) / max(ah, bh),
            small / large)


class VehicleDetector:
    """M1 vehicle detector with the v4.1 DI API and a legacy runtime adapter."""

    def __init__(
        self,
        cfg: Mapping[str, Any] | Any,
        model_path: str | Path | None = None,
        backend: Any | Mapping[str, Any] | None = None,
    ) -> None:
        # Preserve the existing constructor: VehicleDetector(backend, meta, cfg).
        if isinstance(backend, Mapping) and hasattr(model_path, "input") and hasattr(model_path, "output"):
            legacy_backend, legacy_meta, legacy_cfg = cfg, model_path, backend
            self._legacy_api = True
            self.backend = legacy_backend
            self.meta = legacy_meta
            self.cfg = legacy_cfg
            self.arch = str(getattr(legacy_meta, "arch", "yolo"))
            self.input_hw = tuple(int(v) for v in tuple(legacy_meta.input.get("shape", (1, 3, 384, 640)))[-2:])
            self.preprocess_cfg = {}
        else:
            self._legacy_api = False
            if not isinstance(cfg, Mapping):
                raise TypeError("cfg phải là mapping cấu hình")
            self.cfg = cfg
            m1_cfg = cfg.get("m1", {})
            if not isinstance(m1_cfg, Mapping):
                raise ValueError("m1 phải là mapping cấu hình")
            configured_arch = str(m1_cfg.get("arch", "auto"))
            if backend is None:
                default_model_name = default_weight_path(
                    Path("weights"), "m1", "dfine" if configured_arch == "dfine" else "yolo"
                ).name
                resolved_path = self._resolve_model_path(
                    model_path if isinstance(model_path, (str, Path)) else None,
                    cfg,
                    "m1",
                    default_model_name,
                )
                backend = OnnxBackend(
                    resolved_path,
                    expected_module="m1",
                    expected_classes=VEHICLE_CLASSES,
                    provider=str(cfg.get("runtime", {}).get("provider", "auto")),
                )
            self.backend = backend
            self.meta = getattr(backend, "meta", None)
            metadata_arch = getattr(self.meta, "arch", None)
            self.arch = configured_arch if configured_arch != "auto" else str(metadata_arch or "yolo")
            if self.arch not in {"yolo", "dfine"}:
                raise ContractMismatchError(f"M1 arch không được hỗ trợ: {self.arch!r}")
            if configured_arch != "auto" and metadata_arch is not None and metadata_arch != configured_arch:
                raise ContractMismatchError(
                    f"m1.arch={configured_arch!r} không khớp ModelMeta arch={metadata_arch!r}"
                )
            metadata_hw = getattr(self.meta, "input_hw", None)
            input_hw = metadata_hw if metadata_hw is not None else m1_cfg.get("input_hw", (384, 640))
            self.input_hw = tuple(int(v) for v in input_hw)
            if len(self.input_hw) != 2 or min(self.input_hw) < 1:
                raise ValueError("m1.input_hw phải có thứ tự (H, W) với kích thước dương")
            metadata_classes = getattr(self.meta, "class_names", None)
            if metadata_classes is not None and tuple(metadata_classes) != tuple(VEHICLE_CLASSES):
                raise ContractMismatchError(f"m1 class_names phải theo thứ tự {VEHICLE_CLASSES}")
            meta_preprocess = getattr(self.meta, "preprocess", None)
            self.preprocess_cfg = dict(meta_preprocess) if isinstance(meta_preprocess, Mapping) else {
                "resize_mode": "letterbox", "pad_value": 114, "color_order": "RGB",
                "mean": 0.0, "std": 1.0, "scale": 1.0 / 255.0,
            }
            return

        meta = self.meta
        if meta.module != "m1_vehicle":
            raise ContractMismatchError(f"VehicleDetector cần module='m1_vehicle', nhận {meta.module!r}")
        if meta.output.get("layout") != "yolo_cxcywh_cls":
            raise ContractMismatchError(
                f"m1_vehicle: output.layout không được hỗ trợ: {meta.output.get('layout')!r}"
            )
        if meta.class_names != list(VEHICLE_CLASSES):
            raise ContractMismatchError(f"m1_vehicle: class_names phải theo thứ tự {VEHICLE_CLASSES}")
        if tuple(meta.input.get("shape", ())[-2:]) != (384, 640):
            raise ContractMismatchError("m1_vehicle: input.shape phải có HxW=(384, 640)")
        if int(meta.output.get("shape", [0, 0, 0])[1]) != 8 or int(
            meta.output.get("shape", [0, 0, 0])[2]
        ) != 5040:
            raise ContractMismatchError("m1_vehicle: output.shape phải là (1, 8, 5040)")

    @staticmethod
    def _resolve_model_path(
        model_path: str | Path | None,
        cfg: Mapping[str, Any],
        model_key: str,
        fallback_name: str,
    ) -> Path:
        if model_path is not None:
            return Path(model_path)
        section = cfg.get(model_key, {})
        configured_path = section.get("model_path") if isinstance(section, Mapping) else None
        if configured_path:
            return Path(str(configured_path))
        configured = cfg.get("models", {}).get(model_key) if isinstance(cfg.get("models", {}), Mapping) else None
        return Path(str(configured)) if configured else Path("weights") / fallback_name

    def preprocess(self, frame_full: np.ndarray) -> tuple[np.ndarray, LetterboxInfo]:
        """Letterbox ảnh BGR, chuẩn hóa theo sidecar và trả tensor NCHW."""
        if not self._legacy_api:
            if self.arch == "dfine":
                return self._preprocess_dfine(frame_full)
            batch, params = prepare_yolo_batch([frame_full], self.input_hw)
            scale, pad_x, pad_y = params[0]
            return batch, LetterboxInfo(
                scale, pad_x, pad_y, tuple(frame_full.shape[:2]), self.input_hw
            )
        from edge_alpr.postprocess import letterbox

        model_image = _model_color(frame_full, self.meta)
        boxed, info = letterbox(model_image, self.meta)
        tensor = _normalized_chw(boxed, self.meta)[None, ...]
        return tensor, info

    def _preprocess_dfine(self, frame_full: np.ndarray) -> tuple[np.ndarray, LetterboxInfo]:
        image = np.asarray(frame_full)
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
            raise ValueError("frame_full phải có shape (H, W, 3) và kích thước dương")
        resize_mode = str(self.preprocess_cfg.get("resize_mode", "letterbox"))
        if resize_mode != "letterbox":
            raise ContractMismatchError("M1 D-FINE yêu cầu preprocess.resize_mode='letterbox'")
        target_h, target_w = self.input_hw
        orig_h, orig_w = image.shape[:2]
        scale = min(target_w / orig_w, target_h / orig_h)
        resized_w = min(target_w, max(1, int(round(orig_w * scale))))
        resized_h = min(target_h, max(1, int(round(orig_h * scale))))
        pad_x = (target_w - resized_w) // 2
        pad_y = (target_h - resized_h) // 2
        pad_value = int(round(float(self.preprocess_cfg.get("pad_value", 114))))
        color_order = str(self.preprocess_cfg.get("color_order", "RGB"))
        if color_order not in {"RGB", "BGR"}:
            raise ContractMismatchError("preprocess.color_order phải là RGB hoặc BGR")
        scale_value = float(self.preprocess_cfg.get("scale", 1.0 / 255.0))
        mean = _channel_values(self.preprocess_cfg.get("mean", 0.0), "mean")
        std = _channel_values(self.preprocess_cfg.get("std", 1.0), "std")
        if (
            np.all(mean == 0.0)
            and np.all(std == 1.0)
        ):
            resized_blob = cv2.dnn.blobFromImage(
                image,
                scalefactor=scale_value,
                size=(resized_w, resized_h),
                mean=(0.0, 0.0, 0.0),
                swapRB=color_order == "RGB",
                crop=False,
            )
            if pad_x == 0 and pad_y == 0 and resized_w == target_w and resized_h == target_h:
                tensor = resized_blob
            else:
                pad_normalized = np.float32(pad_value) * np.float32(scale_value)
                tensor = np.full(
                    (1, 3, target_h, target_w), pad_normalized, dtype=np.float32
                )
                tensor[:, :, pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = resized_blob
        else:
            resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
            canvas[pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = resized
            if color_order == "RGB":
                canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            values = (
                canvas.astype(np.float32) / np.float32(255.0)
                if scale_value == 1.0 / 255.0
                else canvas.astype(np.float32) * np.float32(scale_value)
            )
            values = (values - mean) / std
            tensor = np.ascontiguousarray(values.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        info = LetterboxInfo(
            scale=float(scale), pad_x=float(pad_x), pad_y=float(pad_y),
            orig_hw=(orig_h, orig_w), target_hw=(target_h, target_w),
        )
        return tensor, info

    def decode(self, raw: Any, lb: LetterboxInfo) -> list[Detection]:
        """Giải mã vector hóa `(1, 8, 5040)` và gọi chuỗi Guardrail M1."""
        if self._legacy_api:
            if self.meta.output.get("layout") != "yolo_cxcywh_cls":
                raise ContractMismatchError(
                    f"m1_vehicle: output.layout không được hỗ trợ: {self.meta.output.get('layout')!r}"
                )
            output = np.asarray(raw)
            if output.shape != (1, 8, 5040):
                raise ContractMismatchError(
                    f"m1_vehicle: đầu ra runtime phải là (1, 8, 5040), nhận {output.shape}"
                )
            from edge_alpr.postprocess import postprocess_m1

            return postprocess_m1(output, lb, self.cfg)
        if self.arch == "dfine":
            return self._decode_dfine(raw, lb)
        else:
            m1_cfg = self.cfg.get("m1", {})
            result = decode_yolo_batch(
                raw,
                len(VEHICLE_CLASSES),
                [lb.orig_hw],
                [(lb.scale, lb.pad_x, lb.pad_y)],
                float(m1_cfg.get("score_floor", 0.25)),
                float(m1_cfg.get("nms_iou", 0.60)),
                int(m1_cfg.get("max_det", 60)),
                class_aware_nms=True,
            )
            return self._apply_v5_guardrails(result[0], lb.orig_hw)

    def _dfine_arrays(self, raw: Any) -> tuple[np.ndarray, np.ndarray]:
        values: list[tuple[str, np.ndarray]] = []
        if isinstance(raw, Mapping):
            values = [(str(name), np.asarray(value)) for name, value in raw.items()]
        elif isinstance(raw, (tuple, list)) and len(raw) == 2:
            values = [(str(index), np.asarray(value)) for index, value in enumerate(raw)]
        else:
            raise ContractMismatchError("D-FINE output phải là mapping hoặc cặp (logits, boxes)")
        if len(values) < 2:
            raise ContractMismatchError("D-FINE cần logits và boxes")

        declared = getattr(self.meta, "outputs", None)
        roles_by_name: dict[str, str] = {}
        if isinstance(declared, list):
            for spec in declared:
                if not isinstance(spec, Mapping):
                    continue
                name = spec.get("name")
                role = spec.get("role", spec.get("kind", spec.get("key", name)))
                if isinstance(name, str) and isinstance(role, str):
                    roles_by_name[name] = role.lower()

        logits: np.ndarray | None = None
        boxes: np.ndarray | None = None
        role_identified: set[int] = set()
        roles = [roles_by_name.get(name, name.lower()) for name, _ in values]

        # Prefer explicit output names/metadata roles. Mark recognized roles so
        # a duplicate explicit role is never misclassified by shape fallback.
        for index, ((_, value), role) in enumerate(zip(values, roles)):
            if "logit" in role:
                role_identified.add(index)
                if logits is None:
                    logits = value
            elif "box" in role:
                role_identified.add(index)
                if boxes is None:
                    boxes = value

        # Generic names and tuple inputs have no semantic role. Their final
        # dimension is ambiguous for four classes, so preserve output order.
        for index, (_, value) in enumerate(values):
            if index in role_identified:
                continue
            if logits is None and value.ndim == 3 and value.shape[-1] == len(VEHICLE_CLASSES):
                logits = value
            elif boxes is None and value.ndim == 3 and value.shape[-1] == 4:
                boxes = value
        if logits is None or boxes is None:
            raise ContractMismatchError("Không xác định được hai output D-FINE logits/boxes")
        return logits, boxes

    def _decode_dfine(self, raw: Any, lb: LetterboxInfo) -> list[Detection]:
        logits, boxes = self._dfine_arrays(raw)
        if (
            logits.ndim != 3
            or logits.shape[0] != 1
            or logits.shape[1] != 300
            or logits.shape[2] != len(VEHICLE_CLASSES)
        ):
            raise ContractMismatchError(
                f"D-FINE logits phải có shape (1,300,4), nhận {logits.shape}"
            )
        if (
            boxes.ndim != 3
            or boxes.shape[0] != 1
            or boxes.shape[1] != 300
            or boxes.shape[2] != 4
        ):
            raise ContractMismatchError(
                f"D-FINE boxes phải có shape (1,300,4), nhận {boxes.shape}"
            )
        logits = np.asarray(logits, dtype=np.float32)
        boxes = np.asarray(boxes, dtype=np.float32)
        if not np.isfinite(logits).all() or not np.isfinite(boxes).all():
            raise ContractMismatchError("D-FINE outputs chứa NaN hoặc infinity")
        tolerance = np.float32(1e-3)
        if np.any(boxes < -tolerance) or np.any(boxes > 1.0 + tolerance):
            raise ContractMismatchError("D-FINE boxes phải được chuẩn hóa trong [-1e-3, 1+1e-3]")
        boxes = np.clip(boxes, np.float32(0.0), np.float32(1.0))

        probs = np.float32(1.0) / (
            np.float32(1.0) + np.exp(-np.clip(logits, -60.0, 60.0).astype(np.float32))
        )
        cls_ids = np.argmax(probs[0], axis=1).astype(np.int64)
        scores = np.max(probs[0], axis=1).astype(np.float32)
        m1_cfg = self.cfg.get("m1", {})
        score_floor = float(m1_cfg.get("score_floor", 0.25))
        candidates = np.flatnonzero(np.isfinite(scores) & (scores >= score_floor))
        if candidates.size == 0:
            return []

        # In runtime configs, remove weak truck/bus queries before top-k/NMS so
        # they cannot evict stronger car/motorcycle candidates. Evaluation uses
        # a score floor <= 0.01 and deliberately bypasses these runtime floors.
        per_class_track_floor = m1_cfg.get("per_class_track_floor")
        if score_floor > 0.01 and isinstance(per_class_track_floor, Mapping):
            class_floors = np.asarray([
                float(per_class_track_floor.get(name, score_floor))
                for name in VEHICLE_CLASSES
            ], dtype=np.float32)
            candidates = candidates[scores[candidates] >= class_floors[cls_ids[candidates]]]
            if candidates.size == 0:
                return []
        max_det = int(m1_cfg.get("max_det", 60))
        if max_det <= 0:
            return []
        postprocess = getattr(self.meta, "postprocess", None)
        use_nms = bool(postprocess.get("use_nms", False)) if isinstance(postprocess, Mapping) else False
        candidate_scores = scores[candidates]
        if use_nms or m1_cfg.get("class_agnostic_nms_iou") is not None:
            cx, cy, width, height = boxes[0, candidates].T
            input_h, input_w = self.input_hw
            candidate_xyxy = np.column_stack((
                (cx - width * 0.5) * input_w,
                (cy - height * 0.5) * input_h,
                (cx + width * 0.5) * input_w,
                (cy + height * 0.5) * input_h,
            )).astype(np.float32)
            nms_iou = float(m1_cfg.get("class_agnostic_nms_iou", m1_cfg.get("nms_iou", 0.60)))
            class_aware = use_nms and m1_cfg.get("class_agnostic_nms_iou") is None
            keep_local = nms_boxes(
                candidate_xyxy, candidate_scores, nms_iou, max_det,
                class_ids=cls_ids[candidates] if class_aware else None,
            )
            selected = candidates[keep_local]
        else:
            order = np.argsort(-candidate_scores, kind="stable")
            selected = candidates[order[:max_det]]

        cx, cy, width, height = boxes[0, selected].T
        input_h, input_w = self.input_hw
        selected_boxes = np.column_stack((
            (cx - width * 0.5) * input_w,
            (cy - height * 0.5) * input_h,
            (cx + width * 0.5) * input_w,
            (cy + height * 0.5) * input_h,
        )).astype(np.float32)
        selected_xyxy = unletterbox_boxes(selected_boxes, lb, clamp_to_orig=False)
        frame_h, frame_w = lb.orig_hw
        detections: list[Detection] = []
        for index, box in zip(selected, selected_xyxy):
            x1, y1, x2, y2 = (float(value) for value in box)
            y2_raw = y2
            touched_bottom = bool(y2_raw >= frame_h - 1.0)
            x1, x2 = float(np.clip(x1, 0.0, float(frame_w))), float(np.clip(x2, 0.0, float(frame_w)))
            y1, y2 = float(np.clip(y1, 0.0, float(frame_h))), float(np.clip(y2, 0.0, float(frame_h)))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(Detection(
                box_xyxy=np.asarray([x1, y1, x2, y2], dtype=np.float32),
                score=float(scores[index]), cls_id=int(cls_ids[index]),
                y2_raw=y2_raw, touched_bottom=touched_bottom,
            ))
        return self._apply_v5_guardrails(detections, lb.orig_hw)

    def _apply_v5_guardrails(
        self,
        detections: list[Detection],
        frame_hw: tuple[int, int],
    ) -> list[Detection]:
        """Apply center-based ignore zones and class-specific geometry limits."""
        camera_cfg = self.cfg.get("camera", {})
        ignore_polygons = camera_cfg.get("ignore_polygons", [])
        candidates = [
            detection
            for detection in detections
            if not is_in_ignore_zones(detection.box_xyxy, ignore_polygons, frame_hw)
        ]
        if not candidates:
            return []

        boxes = np.asarray([item.box_xyxy for item in candidates], dtype=np.float32)
        scores = np.asarray([item.score for item in candidates], dtype=np.float64)
        class_ids = np.asarray([item.cls_id for item in candidates], dtype=np.int64)
        kept_boxes, kept_scores, kept_class_ids = filter_vehicle_geometry(
            boxes,
            scores,
            class_ids,
            frame_hw,
            self.cfg.get("guard", {}),
        )

        # Preserve decoder metadata while using the shared geometry filter.
        source_indices: dict[tuple[tuple[float, ...], float, int], list[int]] = {}
        for index in range(len(candidates)):
            key = (
                tuple(float(value) for value in boxes[index]),
                float(scores[index]),
                int(class_ids[index]),
            )
            source_indices.setdefault(key, []).append(index)
        selected: list[Detection] = []
        for box, score, cls_id in zip(kept_boxes, kept_scores, kept_class_ids):
            key = (tuple(float(value) for value in box), float(score), int(cls_id))
            matches = source_indices.get(key)
            if matches:
                selected.append(candidates[matches.pop(0)])
        return _merge_vehicle_detections(selected) if self.arch == "yolo" else selected

    def detect(self, frame_full: np.ndarray) -> list[Detection]:
        """Tiền xử lý, suy luận và giải mã một khung hình."""
        tensor, lb = self.preprocess(frame_full)
        if self.arch == "dfine" and callable(getattr(self.backend, "run_outputs", None)):
            raw = self.backend.run_outputs(tensor)
        else:
            raw = self.backend.run(tensor)
        return self.decode(raw, lb)
