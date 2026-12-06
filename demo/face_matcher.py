"""Offline reference-face storage and lightweight similarity matching."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any
from uuid import uuid4

import cv2
import numpy as np


@dataclass(slots=True)
class FaceMatchResult:
    score: float
    is_match: bool
    ref_id: str | None = None
    ref_name: str | None = None


@dataclass(slots=True)
class ReferenceFaceRecord:
    ref_id: str
    name: str
    crop_bgr: np.ndarray
    auto_cropped: bool
    added_at: str
    _feature: np.ndarray = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref_id": self.ref_id,
            "name": self.name,
            "auto_cropped": self.auto_cropped,
            "added_at": self.added_at,
        }


def _as_bgr(image: np.ndarray) -> np.ndarray:
    value = np.asarray(image)
    if value.ndim == 2:
        value = cv2.cvtColor(value.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if value.ndim != 3 or value.shape[2] != 3 or min(value.shape[:2]) < 2:
        raise ValueError("Ảnh khuôn mặt phải có shape (H, W, 3) và kích thước tối thiểu 2x2")
    if value.dtype != np.uint8:
        value = np.clip(value, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(value)


def _box_from_detection(value: Any) -> np.ndarray | None:
    candidate = getattr(value, "face_box_xyxy", None)
    if candidate is None:
        candidate = getattr(value, "box_xyxy", None)
    if candidate is None and isinstance(value, (tuple, list)) and value:
        candidate = value[0] if np.asarray(value[0]).shape == (4,) else value
    if candidate is None:
        try:
            if np.asarray(value).shape == (4,):
                candidate = value
        except (TypeError, ValueError):
            pass
    try:
        box = np.asarray(candidate, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if box.shape != (4,) or not np.all(np.isfinite(box)) or box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def _crop_box(image: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    height, width = image.shape[:2]
    x1 = int(np.clip(np.floor(box[0]), 0, width))
    y1 = int(np.clip(np.floor(box[1]), 0, height))
    x2 = int(np.clip(np.ceil(box[2]), 0, width))
    y2 = int(np.clip(np.ceil(box[3]), 0, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2].copy()


def _largest_detector_crop(image: np.ndarray, detector: Any) -> np.ndarray | None:
    detect = getattr(detector, "detect_frame", None)
    if not callable(detect):
        return None
    try:
        detections = detect(image)
    except Exception:
        return None
    candidates: list[tuple[float, np.ndarray]] = []
    for item in detections or ():
        box = _box_from_detection(item)
        if box is not None:
            candidates.append((float((box[2] - box[0]) * (box[3] - box[1])), box))
    if not candidates:
        return None
    return _crop_box(image, max(candidates, key=lambda item: item[0])[1])


def _haar_crop(image: np.ndarray) -> np.ndarray | None:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.is_file():
        return None
    try:
        classifier = cv2.CascadeClassifier(str(cascade_path))
        if classifier.empty():
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes = classifier.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
    except (cv2.error, AttributeError):
        return None
    if len(boxes) == 0:
        return None
    x, y, width, height = max(boxes, key=lambda item: int(item[2]) * int(item[3]))
    return _crop_box(image, np.asarray([x, y, x + width, y + height], dtype=np.float64))


class FaceMatcher:
    """Thread-safe in-memory face references with SFace or OpenCV-only matching."""

    def __init__(self, weights_dir: str | Path = Path("weights")) -> None:
        self.weights_dir = Path(weights_dir).expanduser()
        self._lock = threading.RLock()
        self._references: dict[str, ReferenceFaceRecord] = {}
        self._sface: Any | None = None
        self._sface_factory: Any | None = None
        self.backend_name = "opencv_descriptor"
        self.default_threshold = 0.72
        self.threshold = self.default_threshold
        self._configure_backend()

    def _configure_backend(self) -> None:
        factory = getattr(cv2, "FaceRecognizerSF_create", None)
        if not callable(factory):
            recognizer_type = getattr(cv2, "FaceRecognizerSF", None)
            factory = getattr(recognizer_type, "create", None)
        if not callable(factory) or not self.weights_dir.is_dir():
            return
        preferred = self.weights_dir / "face_recognition_sface.onnx"
        candidates = ([preferred] if preferred.is_file() else []) + [
            path for path in sorted(self.weights_dir.rglob("*sface*.onnx"), key=lambda item: str(item).lower())
            if path != preferred
        ]
        for path in candidates:
            try:
                self._sface = factory(str(path), "")
            except (cv2.error, TypeError):
                self._sface = None
                continue
            if self._sface is not None:
                self._sface_factory = factory
                self.backend_name = "sface_onnx"
                self.default_threshold = 0.363
                self.threshold = self.default_threshold
                return

    @staticmethod
    def _opencv_descriptor(image_bgr: np.ndarray) -> np.ndarray:
        face = cv2.resize(image_bgr, (112, 112), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
        enhanced_l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])

        gray_grid = cv2.resize(enhanced_l, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        gray_grid = (gray_grid - float(gray_grid.mean())) / max(float(gray_grid.std()), 1.0)

        gx = cv2.Sobel(enhanced_l, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(enhanced_l, cv2.CV_32F, 0, 1, ksize=3)
        magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=False)
        bins = np.floor(angle * (9.0 / (2.0 * np.pi))).astype(np.int32) % 9
        hog: list[float] = []
        for row in range(7):
            for col in range(7):
                y1, y2 = row * 16, (row + 1) * 16
                x1, x2 = col * 16, (col + 1) * 16
                hist = np.bincount(
                    bins[y1:y2, x1:x2].reshape(-1),
                    weights=magnitude[y1:y2, x1:x2].reshape(-1),
                    minlength=9,
                ).astype(np.float32)
                hist /= max(float(np.linalg.norm(hist)), 1e-6)
                hog.extend(hist.tolist())

        color_features: list[float] = []
        for row in range(2):
            for col in range(2):
                y1, y2 = row * 56, (row + 1) * 56
                x1, x2 = col * 56, (col + 1) * 56
                for channel in range(3):
                    hist, _ = np.histogram(lab[y1:y2, x1:x2, channel], bins=16, range=(0, 256))
                    hist = hist.astype(np.float32)
                    hist /= max(float(np.linalg.norm(hist)), 1e-6)
                    color_features.extend(hist.tolist())

        feature = np.concatenate((np.asarray(hog, dtype=np.float32), gray_grid.reshape(-1), color_features))
        norm = float(np.linalg.norm(feature))
        if not np.isfinite(norm) or norm <= 1e-8:
            raise ValueError("Không trích xuất được descriptor khuôn mặt")
        return feature / norm

    def _extract_feature(self, crop_bgr: np.ndarray) -> np.ndarray:
        crop = _as_bgr(crop_bgr)
        if self._sface is not None:
            aligned = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
            feature = np.asarray(self._sface.feature(aligned), dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(feature))
            if not np.isfinite(norm) or norm <= 1e-8:
                raise ValueError("SFace trả vector embedding không hợp lệ")
            return feature / norm
        return self._opencv_descriptor(crop)

    def _similarity(self, left: np.ndarray, right: np.ndarray) -> float:
        cosine = float(np.clip(np.dot(left, right), -1.0, 1.0))
        if self.backend_name == "opencv_descriptor":
            return float(np.clip((cosine + 1.0) * 0.5, 0.0, 1.0))
        return cosine

    def add_reference(
        self,
        image_bgr: np.ndarray,
        name: str | None,
        *,
        detector: Any | None = None,
    ) -> ReferenceFaceRecord:
        image = _as_bgr(image_bgr)
        with self._lock:
            crop = _largest_detector_crop(image, detector) if detector is not None else None
            if crop is None:
                crop = _haar_crop(image)
            auto_cropped = crop is not None
            crop = _as_bgr(crop if crop is not None else image).copy()
            feature = self._extract_feature(crop)
            ref_name = str(name or "").strip() or f"Reference {len(self._references) + 1}"
            record = ReferenceFaceRecord(
                ref_id=uuid4().hex,
                name=ref_name[:120],
                crop_bgr=crop,
                auto_cropped=auto_cropped,
                added_at=datetime.now(timezone.utc).isoformat(),
                _feature=feature,
            )
            self._references[record.ref_id] = record
            return record

    def remove_reference(self, ref_id: str) -> bool:
        with self._lock:
            return self._references.pop(str(ref_id), None) is not None

    def clear(self) -> None:
        with self._lock:
            self._references.clear()

    def list_references(self) -> list[ReferenceFaceRecord]:
        with self._lock:
            return list(self._references.values())

    def has_references(self) -> bool:
        with self._lock:
            return bool(self._references)

    def set_threshold(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(float(value)):
            raise ValueError("Ngưỡng so khớp phải là số hữu hạn trong [0, 1]")
        threshold = float(value)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Ngưỡng so khớp phải thuộc [0, 1]")
        with self._lock:
            self.threshold = threshold

    def match(self, face_crop_bgr: np.ndarray) -> FaceMatchResult:
        with self._lock:
            feature = self._extract_feature(face_crop_bgr)
            if not self._references:
                return FaceMatchResult(score=0.0, is_match=False)
            best_record: ReferenceFaceRecord | None = None
            best_score = -1.0
            for record in self._references.values():
                score = self._similarity(feature, record._feature)
                if score > best_score:
                    best_record, best_score = record, score
            assert best_record is not None
            return FaceMatchResult(
                score=float(best_score),
                is_match=bool(best_score >= self.threshold),
                ref_id=best_record.ref_id,
                ref_name=best_record.name,
            )

    def status(self) -> dict[str, Any]:
        with self._lock:
            references = [record.to_dict() for record in self._references.values()]
            return {
                "backend": self.backend_name,
                "threshold": self.threshold,
                "default_threshold": self.default_threshold,
                "count": len(references),
                "references": references,
            }


__all__ = ["FaceMatcher", "FaceMatchResult", "ReferenceFaceRecord"]
