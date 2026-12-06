"""Synchronous-friendly image/video session wrapper around the Edge ALPR runtime."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
from pathlib import Path
import time
from typing import Any, Literal

import cv2
import numpy as np

from demo.face_matcher import FaceMatcher
from demo.registry import DemoSelectionConfig, build_runtime_config, validate_selection


def _box_tuple(value: Any) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.shape != (4,) or not np.isfinite(array).all():
        return None
    return tuple(float(coordinate) for coordinate in array)


def _safe_crop(frame_bgr: np.ndarray, box: Any) -> np.ndarray | None:
    bounds = _box_tuple(box)
    if bounds is None:
        return None
    height, width = frame_bgr.shape[:2]
    x1 = int(np.clip(math.floor(bounds[0]), 0, width))
    y1 = int(np.clip(math.floor(bounds[1]), 0, height))
    x2 = int(np.clip(math.ceil(bounds[2]), 0, width))
    y2 = int(np.clip(math.ceil(bounds[3]), 0, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame_bgr[y1:y2, x1:x2].copy()


@dataclass(slots=True)
class DemoVehicleRecord:
    track_id: int
    vehicle_class: str
    class_conf: float
    plate_expected: bool
    plate_text: str | None
    plate_display: str | None
    plate_layout: str | None
    is_locked: bool
    votes: int
    vote_score: float
    vehicle_box_xyxy: tuple[float, float, float, float]
    plate_box_xyxy: tuple[float, float, float, float] | None
    vehicle_crop_bgr: np.ndarray | None
    plate_crop_bgr: np.ndarray | None

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "vehicle_class": self.vehicle_class,
            "class_conf": self.class_conf,
            "plate_expected": self.plate_expected,
            "plate_text": self.plate_text,
            "plate_display": self.plate_display,
            "plate_layout": self.plate_layout,
            "is_locked": self.is_locked,
            "votes": self.votes,
            "vote_score": self.vote_score,
            "vehicle_box_xyxy": list(self.vehicle_box_xyxy),
            "plate_box_xyxy": list(self.plate_box_xyxy) if self.plate_box_xyxy is not None else None,
        }


@dataclass(slots=True)
class DemoFaceRecord:
    face_id: int
    conf: float
    is_estimated: bool
    face_box_xyxy: tuple[float, float, float, float]
    face_crop_bgr: np.ndarray | None = None
    match_score: float | None = None
    is_match: bool = False
    matched_ref_id: str | None = None
    matched_ref_name: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "face_id": self.face_id,
            "conf": self.conf,
            "is_estimated": self.is_estimated,
            "face_box_xyxy": list(self.face_box_xyxy),
            "match_score": self.match_score,
            "is_match": self.is_match,
            "matched_ref_id": self.matched_ref_id,
            "matched_ref_name": self.matched_ref_name,
        }


@dataclass(slots=True)
class DemoFrameOutput:
    mode: Literal["traffic", "security"]
    frame_idx: int
    timestamp_sec: float
    fps: float
    timing_ms: dict[str, float]
    annotated_bgr: np.ndarray
    vehicles: list[DemoVehicleRecord]
    faces: list[DemoFaceRecord]
    blur_plates_active: bool
    blur_faces_active: bool
    summary_counts: dict[str, int]

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize output metadata while omitting all image arrays and crops."""
        return {
            "mode": self.mode,
            "frame_idx": self.frame_idx,
            "timestamp_sec": self.timestamp_sec,
            "fps": self.fps,
            "timing_ms": {str(key): float(value) for key, value in self.timing_ms.items()},
            "vehicles": [vehicle.to_json_dict() for vehicle in self.vehicles],
            "faces": [face.to_json_dict() for face in self.faces],
            "blur_plates_active": self.blur_plates_active,
            "blur_faces_active": self.blur_faces_active,
            "summary_counts": {str(key): int(value) for key, value in self.summary_counts.items()},
        }


class DemoEngine:
    """Own one runtime pipeline and adapt its results into UI-neutral records."""

    def __init__(self, face_matcher: FaceMatcher | None = None) -> None:
        self.pipeline: Any | None = None
        self.selection: DemoSelectionConfig | None = None
        self.runtime_config: dict[str, Any] | None = None
        self.plate_rules: dict[str, Any] | None = None
        self.face_matcher = face_matcher or FaceMatcher()

    def __enter__(self) -> "DemoEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    @staticmethod
    def _default_pipeline_factory(
        cfg: dict[str, Any],
        rules: dict[str, Any],
        *,
        weights_dir: Path,
        enable_worker: bool,
    ) -> Any:
        from edge_alpr.pipeline import create_pipeline

        mode = str(cfg.get("app", {}).get("mode", "traffic"))
        kwargs: dict[str, Any] = {"weights_dir": weights_dir}
        created_models: list[Any] = []
        try:
            if mode == "traffic":
                from edge_alpr.detect.plate import PlateDetector

                kwargs["plate_detector"] = PlateDetector(
                    cfg, model_path=Path(cfg["m2"]["model_path"])
                )
                created_models.append(kwargs["plate_detector"])
                kwargs["enable_worker"] = enable_worker
            elif mode == "security":
                from edge_alpr.detect.face import FaceDetector

                kwargs["face_detector"] = FaceDetector(
                    cfg, model_path=Path(cfg["m4"]["model_path"])
                )
                created_models.append(kwargs["face_detector"])
            else:
                raise ValueError(f"Chế độ runtime không được hỗ trợ: {mode!r}")
            return create_pipeline(cfg, rules, **kwargs)
        except Exception:
            for model in created_models:
                close = getattr(getattr(model, "backend", None), "close", None)
                if callable(close):
                    close()
            raise

    def _shutdown_current(self) -> None:
        pipeline, self.pipeline = self.pipeline, None
        if pipeline is None:
            return
        shutdown = getattr(pipeline, "shutdown", None)
        if callable(shutdown):
            shutdown()

    def load(
        self,
        selection: DemoSelectionConfig,
        *,
        pipeline_factory: Any | None = None,
        validate_models: bool = True,
    ) -> dict[str, Any]:
        """Validate and replace the active model session."""
        selected_paths = validate_selection(selection, check_files=validate_models)
        built = build_runtime_config(selection, validate_models=validate_models)
        cfg = built.inference
        rules = built.plate_rules
        if selection.face_match_threshold is not None:
            self.face_matcher.set_threshold(selection.face_match_threshold)
        self._shutdown_current()
        factory = pipeline_factory or self._default_pipeline_factory
        enable_worker = selection.mode == "traffic" and not selection.single_image_mode
        parameters = inspect.signature(factory).parameters
        supports_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        if "enable_worker" in parameters or supports_kwargs:
            pipeline = factory(
                cfg, rules, weights_dir=Path(selection.weights_dir).expanduser().resolve(),
                enable_worker=enable_worker,
            )
        else:
            pipeline = factory(cfg, rules, weights_dir=Path(selection.weights_dir).expanduser().resolve())
        self.pipeline = pipeline
        self.selection = selection
        self.runtime_config = cfg
        self.plate_rules = rules
        return {
            "mode": selection.mode,
            "provider": selection.provider,
            "enable_worker": enable_worker,
            "models": {module: str(path) for module, path in selected_paths.items()},
        }

    def close(self) -> None:
        """Shutdown the active pipeline once; safe to call repeatedly."""
        try:
            self._shutdown_current()
        finally:
            self.selection = None
            self.runtime_config = None
            self.plate_rules = None

    def set_privacy(
        self,
        blur_plates: bool | None = None,
        blur_faces: bool | None = None,
    ) -> None:
        if self.selection is None or self.runtime_config is None:
            raise RuntimeError("Hãy load cấu hình demo trước khi đổi quyền riêng tư.")
        if blur_plates is not None:
            self.selection.blur_plates = bool(blur_plates)
            self.runtime_config["privacy"]["blur_plates"] = bool(blur_plates)
        if blur_faces is not None:
            self.selection.blur_faces = bool(blur_faces)
            self.runtime_config["privacy"]["blur_faces"] = bool(blur_faces)
        pipeline_cfg = getattr(self.pipeline, "cfg", None)
        if isinstance(pipeline_cfg, dict) and isinstance(pipeline_cfg.get("privacy"), dict):
            pipeline_cfg["privacy"].update(self.runtime_config["privacy"])

    def process_image(self, image_bgr: np.ndarray) -> DemoFrameOutput:
        """Process one still image synchronously and return its annotated result."""
        pipeline = self._require_pipeline()
        if hasattr(pipeline, "process_image"):
            result = pipeline.process_image(image_bgr)
        else:
            result = self._process_runtime_frame(pipeline, image_bgr, 0.0, sync=True)
        return self._adapt_result(image_bgr, result)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: float | None = None,
        *,
        sync: bool | None = None,
    ) -> DemoFrameOutput:
        """Process a video/camera frame, selecting sync behavior explicitly or by preset."""
        pipeline = self._require_pipeline()
        if sync is None:
            sync = bool(self.selection and self.selection.single_image_mode)
        result = self._process_runtime_frame(pipeline, frame_bgr, timestamp_sec, sync=bool(sync))
        return self._adapt_result(frame_bgr, result)

    @staticmethod
    def _process_runtime_frame(
        pipeline: Any,
        frame_bgr: np.ndarray,
        timestamp_sec: float | None,
        *,
        sync: bool,
    ) -> Any:
        process = pipeline.process_frame
        parameters = inspect.signature(process).parameters
        accepts_sync = "sync" in parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        if accepts_sync:
            return process(frame_bgr, timestamp_sec, sync=sync)
        return process(frame_bgr, timestamp_sec)

    def _require_pipeline(self) -> Any:
        if self.pipeline is None or self.runtime_config is None or self.selection is None:
            raise RuntimeError("DemoEngine chưa có phiên runtime; hãy gọi load() trước.")
        return self.pipeline

    def _adapt_result(self, frame_bgr: np.ndarray, result: Any) -> DemoFrameOutput:
        from edge_alpr.types import FrameResult
        from edge_alpr.visualize import draw_frame_annotations

        selection = self.selection
        cfg = self.runtime_config
        if selection is None or cfg is None:
            raise RuntimeError("DemoEngine chưa có cấu hình runtime.")
        frame = np.asarray(frame_bgr)
        if frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 1:
            raise ValueError("frame_bgr phải có shape (H, W, 3) và kích thước dương")
        if not isinstance(result, FrameResult):
            raise TypeError("Pipeline phải trả về edge_alpr.types.FrameResult")

        mode = str(result.mode)
        vehicles: list[DemoVehicleRecord] = []
        faces: list[DemoFaceRecord] = []
        if mode == "traffic":
            for track in result.tracks:
                vehicle_box = _box_tuple(track.vehicle_box_xyxy)
                if vehicle_box is None:
                    continue
                plate_box = _box_tuple(track.plate_box_xyxy)
                vehicles.append(DemoVehicleRecord(
                    track_id=int(track.track_id),
                    vehicle_class=str(track.vehicle_class),
                    class_conf=float(track.class_conf),
                    plate_expected=bool(getattr(track, "plate_expected", True)),
                    plate_text=track.plate_text,
                    plate_display=track.plate_display,
                    plate_layout=track.plate_layout,
                    is_locked=bool(track.is_locked),
                    votes=int(track.votes),
                    vote_score=float(track.vote_score),
                    vehicle_box_xyxy=vehicle_box,
                    plate_box_xyxy=plate_box,
                    vehicle_crop_bgr=_safe_crop(frame, vehicle_box),
                    plate_crop_bgr=_safe_crop(frame, plate_box),
                ))
            summary_counts = {
                "total_vehicles": len(vehicles),
                "locked_plates": sum(vehicle.is_locked for vehicle in vehicles),
            }
            for vehicle in vehicles:
                key = f"vehicle_class:{vehicle.vehicle_class}"
                summary_counts[key] = summary_counts.get(key, 0) + 1
        elif mode == "security":
            has_references = self.face_matcher.has_references()
            for face in result.security_faces:
                face_box = _box_tuple(face.face_box_xyxy)
                if face_box is None:
                    continue
                crop = _safe_crop(frame, face_box) if selection.capture_faces or has_references else None
                match_result = self.face_matcher.match(crop) if has_references and crop is not None else None
                faces.append(DemoFaceRecord(
                    face_id=int(face.face_id), conf=float(face.conf),
                    is_estimated=bool(face.is_estimated), face_box_xyxy=face_box,
                    face_crop_bgr=crop,
                    match_score=float(match_result.score) if match_result is not None else None,
                    is_match=bool(match_result.is_match) if match_result is not None else False,
                    matched_ref_id=match_result.ref_id if match_result is not None else None,
                    matched_ref_name=match_result.ref_name if match_result is not None else None,
                ))
            summary_counts = {
                "total_faces": len(faces),
                "matched_faces": sum(face.is_match for face in faces),
            }
        else:
            raise ValueError(f"FrameResult.mode không được hỗ trợ: {mode!r}")

        blur_plates = mode == "traffic" and bool(selection.blur_plates)
        blur_faces = mode == "security" and bool(selection.blur_faces)
        render_started = time.perf_counter()
        annotated = draw_frame_annotations(
            frame,
            result,
            cfg,
            blur_plates=blur_plates,
            blur_faces=blur_faces,
        )
        if mode == "security":
            height, width = annotated.shape[:2]
            for face in faces:
                if not face.is_match:
                    continue
                x1 = int(np.clip(math.floor(face.face_box_xyxy[0]), 0, width - 1))
                y1 = int(np.clip(math.floor(face.face_box_xyxy[1]), 0, height - 1))
                x2 = int(np.clip(math.ceil(face.face_box_xyxy[2]), 0, width - 1))
                y2 = int(np.clip(math.ceil(face.face_box_xyxy[3]), 0, height - 1))
                green = (45, 220, 80)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), green, 3)
                label = f"MATCH: {face.matched_ref_name or 'reference'} ({float(face.match_score or 0.0):.2f})"
                label_y = max(16, y1 - 8)
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(
                    annotated, (x1, max(0, label_y - label_h - 5)),
                    (min(width - 1, x1 + label_w + 8), label_y + 3), green, cv2.FILLED,
                )
                cv2.putText(
                    annotated, label, (x1 + 4, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (5, 20, 10), 2, cv2.LINE_AA,
                )
        timing_ms = {str(key): float(value) for key, value in result.timing_ms.items()}
        render_ms = (time.perf_counter() - render_started) * 1000.0
        timing_ms["render"] = render_ms
        timing_ms["total"] = float(timing_ms.get("total", 0.0)) + render_ms
        return DemoFrameOutput(
            mode=mode, frame_idx=int(result.frame_idx), timestamp_sec=float(result.timestamp_sec),
            fps=float(result.fps),
            timing_ms=timing_ms,
            annotated_bgr=annotated,
            vehicles=vehicles,
            faces=faces,
            blur_plates_active=blur_plates,
            blur_faces_active=blur_faces,
            summary_counts=summary_counts,
        )


__all__ = ["DemoEngine", "DemoFaceRecord", "DemoFrameOutput", "DemoVehicleRecord"]
