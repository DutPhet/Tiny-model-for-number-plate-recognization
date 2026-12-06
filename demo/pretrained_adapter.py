"""Adapters for trying Ultralytics pretrained checkpoints beside the ONNX runtime.

Training packages are deliberately imported only when a pretrained session is
constructed. The normal demo server and ONNX sessions do not need them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from demo.registry import ARCHITECTURES, inspect_weight_file
from edge_alpr.types import VEHICLE_CLASSES


COCO_TO_VN_VEHICLE: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    7: "truck",
    5: "bus",
}
VN_VEHICLE_TO_ID = {name: index for index, name in enumerate(VEHICLE_CLASSES)}
PRETRAINED_COCO_WARNING = (
    "Đang chạy Trọng số gốc Pretrained (COCO) — chưa fine-tune dữ liệu Việt Nam "
    "(chưa có trọng số nhận diện biển số VN chuyên biệt)"
)
PRETRAINED_PERSON_WARNING = "Pretrained COCO person fallback — hộp người dùng thử nghiệm vùng an ninh, không phải hộp khuôn mặt."


def _default_model_loader(weights_path: Path) -> Any:
    # Lazy import: importing demo.server or running ONNX sessions stays lightweight.
    from ultralytics import YOLO

    return YOLO(str(weights_path))


def _to_numpy(value: Any, dtype: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


def _result_boxes(result: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
    xyxy = _to_numpy(getattr(boxes, "xyxy", ()), np.float32).reshape(-1, 4)
    conf = _to_numpy(getattr(boxes, "conf", ()), np.float32).reshape(-1)
    cls_ids = _to_numpy(getattr(boxes, "cls", ()), np.int64).reshape(-1)
    count = min(len(xyxy), len(conf), len(cls_ids))
    return xyxy[:count], conf[:count], cls_ids[:count]


class PretrainedVehicleDetector:
    """Ultralytics M1 adapter returning the runtime's four-class Detection type."""

    def __init__(
        self,
        model: Any,
        cfg: dict[str, Any],
    ) -> None:
        self.model = model
        self.cfg = cfg

    def detect(self, frame_full: np.ndarray) -> list[Any]:
        from edge_alpr.types import Detection

        frame = np.asarray(frame_full)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame_full phải có shape (H, W, 3)")
        m1_cfg = self.cfg.get("m1", {})
        runtime_cfg = self.cfg.get("runtime", {})
        kwargs: dict[str, Any] = {
            "source": frame,
            "conf": float(m1_cfg.get("score_floor", 0.25)),
            "classes": list(COCO_TO_VN_VEHICLE),
            "imgsz": int(m1_cfg.get("pretrained_imgsz", 640)),
            "verbose": False,
        }
        provider = str(runtime_cfg.get("provider", "auto")).lower()
        if provider == "cpu":
            kwargs["device"] = "cpu"
        elif provider == "cuda":
            kwargs["device"] = "0"
        predictions = self.model.predict(**kwargs)
        detections: list[Detection] = []
        for result in predictions or ():
            boxes, scores, source_ids = _result_boxes(result)
            for box, score, source_id in zip(boxes, scores, source_ids):
                class_name = COCO_TO_VN_VEHICLE.get(int(source_id))
                if class_name is None:
                    continue
                detections.append(Detection(
                    box_xyxy=box,
                    score=float(score),
                    cls_id=VN_VEHICLE_TO_ID[class_name],
                ))
        from edge_alpr.pipeline import apply_vehicle_guards

        return apply_vehicle_guards(
            detections,
            (int(frame.shape[0]), int(frame.shape[1])),
            self.cfg.get("guard", {}),
            self.cfg.get("camera", {}).get("ignore_polygons", []),
        )


class PretrainedPersonDetector:
    """Security fallback that presents COCO person boxes as temporary blur zones."""

    def __init__(self, model: Any, cfg: dict[str, Any]) -> None:
        self.model = model
        self.cfg = cfg

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        monitor_polygon: list[list[float]] | None = None,
        ignore_polygons: list[list[list[float]]] | None = None,
    ) -> list[tuple[np.ndarray, float]]:
        from edge_alpr.zones import is_in_security_zone

        frame = np.asarray(frame_bgr)
        m4_cfg = self.cfg.get("m4", {})
        kwargs: dict[str, Any] = {
            "source": frame,
            "conf": float(m4_cfg.get("score_thresh", 0.45)),
            "classes": [0],
            "imgsz": int(m4_cfg.get("pretrained_imgsz", 640)),
            "verbose": False,
        }
        provider = str(self.cfg.get("runtime", {}).get("provider", "auto")).lower()
        if provider == "cpu":
            kwargs["device"] = "cpu"
        elif provider == "cuda":
            kwargs["device"] = "0"
        predictions = self.model.predict(**kwargs)
        if monitor_polygon is None:
            monitor_polygon = self.cfg.get("security", {}).get("monitor_polygon") or None
        if ignore_polygons is None:
            ignore_polygons = self.cfg.get("camera", {}).get("ignore_polygons", [])
        frame_hw = (int(frame.shape[0]), int(frame.shape[1]))
        detections: list[tuple[np.ndarray, float]] = []
        for result in predictions or ():
            boxes, scores, classes = _result_boxes(result)
            for box, score, class_id in zip(boxes, scores, classes):
                if int(class_id) != 0:
                    continue
                if not is_in_security_zone(box, monitor_polygon, ignore_polygons, frame_hw):
                    continue
                detections.append((box.astype(np.float32, copy=True), float(score)))
        return detections


class EmptyPlateDetector:
    """M2-safe fallback: return no plate candidates for every vehicle ROI."""

    backend = None

    def detect_batch(self, rois_bgr: list[np.ndarray]) -> list[list[Any]]:
        return [[] for _ in rois_bgr]


class EmptyPlateRecognizer:
    """M3-safe fallback used when no compatible OCR ONNX is installed."""

    backend = None

    def recognize_batch(self, plates: list[tuple[np.ndarray, str]]) -> list[Any]:
        from edge_alpr.plate.ocr import OcrDecodeResult

        return [OcrDecodeResult("", "", 0.0, 0.0, ()) for _ in plates]


def _ready_model_path(
    cfg: dict[str, Any],
    weights_dir: Path,
    module: str,
    arch: str,
) -> Path | None:
    section = cfg.get(module, {})
    configured = section.get("model_path") if isinstance(section, dict) else None
    candidates: list[Path] = []
    if configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        candidates.append(path)
    model_spec = next(item for item in ARCHITECTURES[module] if item.arch == arch)
    default_path = weights_dir / model_spec.filename
    if default_path.resolve() not in candidates:
        candidates.append(default_path.resolve())
    for path in candidates:
        candidate = inspect_weight_file(path)
        if (
            candidate.status == "ready"
            and candidate.module in {module, model_spec.runtime_module}
            and candidate.arch == arch
            and candidate.input_hw == model_spec.input_hw
        ):
            return candidate.path
    return None


def build_pretrained_pipeline_factory(
    pretrained_m1_weights: str | Path | None = None,
    *,
    model_loader: Callable[[Path], Any] | None = None,
) -> Callable[..., Any]:
    """Create a mixed pipeline factory with pretrained M1 and safe ONNX fallbacks.

    The returned callable is compatible with ``DemoEngine.load``. ONNX models
    are reused only when their sidecar is valid and matches the selected
    architecture. Missing or unusable M2/M3 models fall back to inert stubs.
    """

    selected_pt = Path(pretrained_m1_weights or "yolo11n.pt").expanduser()
    loader = model_loader or _default_model_loader
    warnings: list[str] = []

    def factory(
        cfg: dict[str, Any],
        rules: dict[str, Any],
        *,
        weights_dir: str | Path,
        enable_worker: bool = True,
    ) -> Any:
        from edge_alpr.pipeline import create_pipeline

        weights = Path(weights_dir).expanduser().resolve()
        m1_value = cfg.get("m1", {}).get("model_path")
        pt_path = Path(m1_value).expanduser() if m1_value else selected_pt
        if pt_path.is_absolute() and pt_path.name.lower() == "yolo11n.pt" and not pt_path.exists():
            # ``build_runtime_config`` may resolve the default below weights/;
            # preserve Ultralytics' canonical name so it can resolve/download it.
            pt_path = Path("yolo11n.pt")
        if not pt_path.is_absolute():
            # Ultralytics resolves its standard model name itself; resolve local
            # relative paths against the project root for predictable uploads.
            if pt_path.exists():
                pt_path = pt_path.resolve()
            elif pt_path.name.lower() == "yolo11n.pt" and len(pt_path.parts) == 1:
                pt_path = Path("yolo11n.pt")
            else:
                pt_path = (Path.cwd() / pt_path).resolve()
        mode = str(cfg.get("app", {}).get("mode", "traffic"))
        if mode == "security":
            m4_path = _ready_model_path(cfg, weights, "m4", "yolo")
            if m4_path is not None:
                from edge_alpr.detect.face import FaceDetector

                try:
                    detector = FaceDetector(cfg, model_path=m4_path)
                except Exception as exc:
                    warnings.append(f"Không nạp được M4 ONNX ({exc}); dùng COCO person fallback.")
                    detector = PretrainedPersonDetector(loader(pt_path), cfg)
                    factory.is_pretrained = True  # type: ignore[attr-defined]
            else:
                detector = PretrainedPersonDetector(loader(pt_path), cfg)
                warnings.append(PRETRAINED_PERSON_WARNING)
                factory.is_pretrained = True  # type: ignore[attr-defined]
            if m4_path is not None and isinstance(detector, FaceDetector):
                factory.is_pretrained = False  # type: ignore[attr-defined]
            factory.last_warnings = warnings  # type: ignore[attr-defined]
            return create_pipeline(cfg, rules, face_detector=detector, weights_dir=weights)

        model = loader(pt_path)
        factory.is_pretrained = True  # type: ignore[attr-defined]

        m2_path = _ready_model_path(cfg, weights, "m2", "yolo")
        m3_arch = str(cfg.get("m3", {}).get("arch", "ppocr"))
        if m3_arch not in {item.arch for item in ARCHITECTURES["m3"]}:
            m3_arch = "ppocr"
        m3_path = _ready_model_path(cfg, weights, "m3", m3_arch)

        if m2_path is not None:
            from edge_alpr.detect.plate import PlateDetector

            try:
                plate_detector: Any = PlateDetector(cfg, model_path=m2_path)
            except Exception as exc:
                warnings.append(f"M2 ONNX không dùng được ({exc}); biển số sẽ không được dò.")
                plate_detector = EmptyPlateDetector()
        else:
            plate_detector = EmptyPlateDetector()
            warnings.append("Không có M2 ONNX hợp lệ; biển số sẽ không được dò.")

        if m3_path is not None:
            from edge_alpr.plate.ocr import PlateRecognizer

            try:
                plate_recognizer: Any = PlateRecognizer(cfg, model_path=m3_path)
            except Exception as exc:
                warnings.append(f"M3 ONNX không dùng được ({exc}); OCR trả về rỗng.")
                plate_recognizer = EmptyPlateRecognizer()
        else:
            plate_recognizer = EmptyPlateRecognizer()
            warnings.append("Không có M3 ONNX hợp lệ; OCR trả về rỗng.")

        detector = PretrainedVehicleDetector(model, cfg)
        pipeline = create_pipeline(
            cfg,
            rules,
            vehicle_detector=detector,
            plate_detector=plate_detector,
            plate_recognizer=plate_recognizer,
            weights_dir=weights,
            enable_worker=enable_worker,
        )
        factory.last_warnings = warnings  # type: ignore[attr-defined]
        return pipeline

    factory.pretrained_m1_weights = selected_pt  # type: ignore[attr-defined]
    return factory


__all__ = [
    "COCO_TO_VN_VEHICLE",
    "PRETRAINED_COCO_WARNING",
    "PRETRAINED_PERSON_WARNING",
    "EmptyPlateDetector",
    "EmptyPlateRecognizer",
    "PretrainedPersonDetector",
    "PretrainedVehicleDetector",
    "build_pretrained_pipeline_factory",
]
