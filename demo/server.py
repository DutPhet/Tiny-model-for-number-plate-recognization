"""FastAPI localhost application for the Edge ALPR demo."""

from __future__ import annotations

import base64
import csv
from contextlib import asynccontextmanager
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Iterator
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from demo.engine import DemoEngine, DemoFrameOutput
from demo.face_matcher import FaceMatcher
from demo.pretrained_adapter import (
    PRETRAINED_COCO_WARNING,
    PRETRAINED_PERSON_WARNING,
    build_pretrained_pipeline_factory,
)
from demo.registry import (
    ARCHITECTURES,
    PRESETS,
    DemoSelectionConfig,
    scan_weights_dir,
    list_candidates_for_module,
    selection_from_preset,
)


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def _candidate_dict(candidate: Any) -> dict[str, Any]:
    result = asdict(candidate)
    return _jsonable(result)


def _encode_jpeg_base64(image: np.ndarray | None) -> str | None:
    if image is None:
        return None
    array = np.asarray(image)
    if array.size == 0:
        return None
    ok, encoded = cv2.imencode(".jpg", array)
    if not ok:
        return None
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _output_payload(output: DemoFrameOutput, *, include_annotated: bool = True) -> dict[str, Any]:
    payload = output.to_json_dict()
    for source, target in (("vehicle_crop_bgr", "vehicle_crop_base64"), ("plate_crop_bgr", "plate_crop_base64")):
        for record, row in zip(output.vehicles, payload["vehicles"]):
            row[target] = _encode_jpeg_base64(getattr(record, source))
    for record, row in zip(output.faces, payload["faces"]):
        row["face_crop_base64"] = _encode_jpeg_base64(record.face_crop_bgr)
    if include_annotated:
        payload["annotated_image_base64"] = _encode_jpeg_base64(output.annotated_bgr)
    return payload


def _security_matcher_payload(matcher: Any, *, capture_faces: bool) -> dict[str, Any]:
    payload = matcher.status()
    references = []
    for record in matcher.list_references():
        item = record.to_dict()
        item["crop_base64"] = _encode_jpeg_base64(record.crop_bgr)
        references.append(item)
    payload["references"] = references
    payload["capture_faces"] = bool(capture_faces)
    return payload


class MediaStreamController:
    """Own a video/camera capture and its playback controls."""

    def __init__(self, capture_factory: Callable[[Any], Any] | None = None) -> None:
        self._capture_factory = capture_factory or cv2.VideoCapture
        self._lock = threading.RLock()
        self._capture: Any | None = None
        self._kind: str | None = None
        self._source: str | int | None = None
        self._playing = False
        self._loop = False
        self._step_pending = False
        self._frame_idx = 0
        self._fps = 0.0
        self._temp_dir = tempfile.TemporaryDirectory(prefix="edge_alpr_demo_")

    def _open_capture(self, source: Any, kind: str, *, loop: bool = False) -> dict[str, Any]:
        self.stop()
        capture = self._capture_factory(source)
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            raise ValueError(f"Không mở được nguồn video/camera: {source}")
        with self._lock:
            self._capture = capture
            self._kind = kind
            self._source = source
            self._playing = True
            self._loop = bool(loop)
            self._step_pending = False
            self._frame_idx = 0
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            self._fps = fps if np.isfinite(fps) and fps > 0.0 else 0.0
        return self.state()

    def open_video(self, path: str | Path, *, loop: bool = False, sample_root: Path | None = None) -> dict[str, Any]:
        video = Path(path).expanduser().resolve()
        if video.suffix.lower() not in _VIDEO_EXTENSIONS:
            raise ValueError("Định dạng video hỗ trợ: .mp4, .avi, .mov, .mkv")
        if not video.is_file():
            raise ValueError(f"Không tìm thấy tệp video: {video}")
        if sample_root is not None:
            root = Path(sample_root).expanduser().resolve()
            try:
                video.relative_to(root)
            except ValueError as exc:
                raise ValueError("Chỉ được chọn video nằm trong thư mục samples/") from exc
        return self._open_capture(str(video), "video", loop=loop)

    def save_upload(self, filename: str, content: bytes) -> Path:
        suffix = Path(filename).suffix.lower()
        if suffix not in _VIDEO_EXTENSIONS:
            raise ValueError("Định dạng video hỗ trợ: .mp4, .avi, .mov, .mkv")
        destination = Path(self._temp_dir.name) / f"{uuid4().hex}{suffix}"
        destination.write_bytes(content)
        return destination

    def open_camera(self, source: str | int) -> dict[str, Any]:
        value: str | int = int(source) if str(source).strip().isdigit() else str(source).strip()
        if isinstance(value, str) and not value:
            raise ValueError("Cần nhập webcam index hoặc RTSP URL")
        return self._open_capture(value, "camera", loop=False)

    def read_frame(self) -> tuple[np.ndarray, float] | None:
        with self._lock:
            capture = self._capture
            if capture is None or (not self._playing and not self._step_pending):
                return None
            stepping = self._step_pending
            self._step_pending = False
            ok, frame = capture.read()
            if not ok and self._kind == "video" and self._loop:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._frame_idx = 0
                ok, frame = capture.read()
            if not ok:
                self._playing = False
                return None
            self._frame_idx += 1
            if stepping:
                self._playing = False
            timestamp = (self._frame_idx - 1) / self._fps if self._kind == "video" and self._fps > 0 else time.monotonic()
            return np.asarray(frame), float(timestamp)

    def control(self, action: str, *, loop: bool | None = None) -> dict[str, Any]:
        command = str(action).lower()
        with self._lock:
            capture = self._capture
            if command == "stop":
                pass
            elif capture is None:
                raise ValueError("Chưa có nguồn video/camera đang mở")
            elif command == "play":
                self._playing = True
                self._step_pending = False
            elif command == "pause":
                self._playing = False
                self._step_pending = False
            elif command == "step":
                self._playing = False
                self._step_pending = True
            elif command == "restart":
                if self._kind != "video":
                    raise ValueError("Restart chỉ khả dụng cho video")
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._frame_idx = 0
                self._playing = True
                self._step_pending = False
            elif command == "loop":
                self._loop = not self._loop if loop is None else bool(loop)
            else:
                raise ValueError("Lệnh điều khiển phải là play, pause, step, restart, loop hoặc stop")
        if command == "stop":
            self.stop()
        return self.state()

    def stop(self) -> None:
        with self._lock:
            capture, self._capture = self._capture, None
            self._kind = None
            self._source = None
            self._playing = False
            self._step_pending = False
            self._frame_idx = 0
            self._fps = 0.0
        if capture is not None:
            capture.release()

    def state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._capture is not None,
                "running": self._capture is not None and self._playing,
                "playing": self._playing,
                "loop": self._loop,
                "kind": self._kind,
                "source": self._source,
                "frame_idx": self._frame_idx,
            }

    def close(self) -> None:
        self.stop()
        self._temp_dir.cleanup()


def _selection_from_payload(
    payload: dict[str, Any], *, weights_dir: Path, base_config_path: Path, plate_rules_path: Path,
) -> DemoSelectionConfig:
    allowed = {
        "mode", "provider", "view_mode", "m1_arch", "m1_model_path", "m1_conf",
        "m2_model_path", "m2_conf", "m3_arch", "m3_model_path", "m4_model_path",
        "m4_conf", "capture_faces", "face_match_threshold", "max_plate_batch",
        "blur_plates", "blur_faces", "single_image_mode", "full_frame_capture",
    }
    values = {key: payload[key] for key in allowed if key in payload}
    for key in ("m1_model_path", "m2_model_path", "m3_model_path", "m4_model_path"):
        if values.get(key):
            values[key] = Path(values[key]).expanduser()
    preset_id = payload.get("preset_id", payload.get("preset"))
    if preset_id:
        selection = selection_from_preset(
            str(preset_id),
            weights_dir=weights_dir,
            base_config_path=base_config_path,
            plate_rules_path=plate_rules_path,
            **values,
        )
    else:
        selection = DemoSelectionConfig(
            weights_dir=weights_dir,
            base_config_path=base_config_path,
            plate_rules_path=plate_rules_path,
            **values,
        )
    return selection


def _sample_videos(samples_dir: Path) -> list[dict[str, str]]:
    if not samples_dir.is_dir():
        return []
    return [
        {"name": path.name, "path": str(path.resolve())}
        for path in sorted(samples_dir.rglob("*"), key=lambda item: str(item).lower())
        if path.is_file() and path.suffix.lower() in _VIDEO_EXTENSIONS
    ]


def _module_hint(candidate: Any) -> str | None:
    aliases = {
        "m1": "m1", "m1_vehicle": "m1", "m2": "m2", "m2_plate": "m2",
        "m3": "m3", "m3_ocr": "m3", "m4": "m4", "m4_face": "m4",
    }
    if candidate.module in aliases:
        return aliases[candidate.module]
    for module, models in ARCHITECTURES.items():
        if candidate.filename in {item.filename for item in models}:
            return module
    if candidate.meta_exists:
        try:
            module_value = json.loads(candidate.path.with_suffix(".meta.json").read_text(encoding="utf-8")).get("module")
            return aliases.get(module_value) if isinstance(module_value, str) else None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            return None
    return None


def _history_csv(history: list[dict[str, Any]]) -> str:
    columns = [
        "mode", "frame_idx", "timestamp_sec", "track_id", "vehicle_class", "class_conf",
        "plate_text", "plate_display", "plate_layout",
        "is_locked", "votes", "vote_score", "vehicle_box_xyxy", "plate_box_xyxy",
        "face_id", "face_conf", "face_box_xyxy", "face_match_score", "face_is_match",
        "matched_ref_name", "fps", "timing_ms", "summary_counts",
    ]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    for frame in history:
        common = {
            "mode": frame.get("mode"), "frame_idx": frame.get("frame_idx"),
            "timestamp_sec": frame.get("timestamp_sec"), "fps": frame.get("fps"),
            "timing_ms": json.dumps(frame.get("timing_ms", {}), ensure_ascii=False),
            "summary_counts": json.dumps(frame.get("summary_counts", {}), ensure_ascii=False),
        }
        rows = frame.get("vehicles", []) if frame.get("mode") == "traffic" else frame.get("faces", [])
        if not rows:
            writer.writerow(common)
        for item in rows:
            row = dict(common)
            if frame.get("mode") == "traffic":
                row.update({key: item.get(key) for key in (
                    "track_id", "vehicle_class", "class_conf", "plate_text", "plate_display",
                    "plate_layout", "is_locked", "votes", "vote_score",
                )})
                row["vehicle_box_xyxy"] = json.dumps(item.get("vehicle_box_xyxy"), ensure_ascii=False)
                row["plate_box_xyxy"] = json.dumps(item.get("plate_box_xyxy"), ensure_ascii=False)
            else:
                row.update({
                    "face_id": item.get("face_id"),
                    "face_conf": item.get("conf"),
                    "face_match_score": item.get("match_score"),
                    "face_is_match": item.get("is_match"),
                    "matched_ref_name": item.get("matched_ref_name"),
                })
                row["face_box_xyxy"] = json.dumps(item.get("face_box_xyxy"), ensure_ascii=False)
            writer.writerow(row)
    return output.getvalue()


def create_app(
    *,
    weights_dir: str | Path = Path("weights"),
    samples_dir: str | Path = Path("samples"),
    base_config_path: str | Path = Path("configs/config.yaml"),
    plate_rules_path: str | Path = Path("configs/plate_rules.yaml"),
    engine: DemoEngine | None = None,
    pipeline_factory: Callable[..., Any] | None = None,
    pretrained_factory_builder: Callable[[str | Path | None], Callable[..., Any]] | None = None,
    capture_factory: Callable[[Any], Any] | None = None,
) -> FastAPI:
    """Create an independently configurable app instance (also used by tests)."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        _app.state.stream.close()
        _app.state.engine.close()

    app = FastAPI(
        title="Edge ALPR v5.1 — BTL Edition", docs_url=None, redoc_url=None,
        lifespan=lifespan,
    )
    app.state.weights_dir = Path(weights_dir).expanduser().resolve()
    app.state.samples_dir = Path(samples_dir).expanduser().resolve()
    app.state.base_config_path = Path(base_config_path).expanduser().resolve()
    app.state.plate_rules_path = Path(plate_rules_path).expanduser().resolve()
    app.state.engine = engine or DemoEngine(face_matcher=FaceMatcher(app.state.weights_dir))
    app.state.face_matcher = app.state.engine.face_matcher
    app.state.capture_faces = True
    app.state.pipeline_factory = pipeline_factory
    app.state.pretrained_factory_builder = pretrained_factory_builder or build_pretrained_pipeline_factory
    app.state.active_factory = pipeline_factory
    app.state.is_pretrained = False
    app.state.banner = None
    app.state.session_info = None
    app.state.stream = MediaStreamController(capture_factory=capture_factory)
    app.state.latest: dict[str, Any] | None = None
    app.state.history: list[dict[str, Any]] = []
    app.state.lock = threading.RLock()
    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(static_dir / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/api/state")
    async def api_state() -> dict[str, Any]:
        scanned = scan_weights_dir(app.state.weights_dir)
        module_candidates: dict[str, list[dict[str, Any]]] = {}
        for module in ARCHITECTURES:
            items = list_candidates_for_module(app.state.weights_dir, module)
            paths = {item.path for item in items}
            items.extend(item for item in scanned if _module_hint(item) == module and item.path not in paths)
            module_candidates[module] = [_candidate_dict(item) for item in items]
        weights_payload = dict(module_candidates)
        weights_payload.update({module.upper(): candidates for module, candidates in module_candidates.items()})
        defaults = {
            "mode": "traffic", "provider": "auto", "view_mode": "front",
            "m1_arch": "yolo", "m1_conf": 0.25, "m2_conf": 0.40,
            "m3_arch": "ppocr", "m4_conf": 0.45, "max_plate_batch": None,
            "blur_plates": False, "blur_faces": False,
            "capture_faces": app.state.capture_faces,
            "face_match_threshold": app.state.face_matcher.threshold,
        }
        if app.state.engine.selection is not None:
            defaults.update(_jsonable(asdict(app.state.engine.selection)))
            defaults["face_match_threshold"] = app.state.face_matcher.threshold
        return {
            "presets": [asdict(preset) for preset in PRESETS.values()],
            "architectures": {
                module: [asdict(item) for item in items]
                for module, items in ARCHITECTURES.items()
            },
            "weights": weights_payload,
            "config": defaults,
            "session": {
                "loaded": app.state.engine.pipeline is not None,
                "pretrained": app.state.is_pretrained,
                "banner": app.state.banner,
                "info": _jsonable(app.state.session_info),
            },
            "stream": app.state.stream.state(),
            "samples": _sample_videos(app.state.samples_dir),
            "latest": app.state.latest,
            "security_matcher": _security_matcher_payload(
                app.state.face_matcher,
                capture_faces=(app.state.engine.selection.capture_faces
                               if app.state.engine.selection is not None else app.state.capture_faces),
            ),
        }

    async def _load_session(payload: dict[str, Any], *, pretrained_button: bool = False) -> dict[str, Any]:
        try:
            selection = _selection_from_payload(
                payload,
                weights_dir=app.state.weights_dir,
                base_config_path=app.state.base_config_path,
                plate_rules_path=app.state.plate_rules_path,
            )
            if "capture_faces" not in payload:
                selection.capture_faces = app.state.capture_faces
            use_pretrained = bool(payload.get("use_pretrained", False) or pretrained_button)
            app.state.stream.stop()
            with app.state.lock:
                if use_pretrained:
                    pretrained_path = payload.get("pretrained_m1_weights")
                    if pretrained_path:
                        selected_path = Path(pretrained_path).expanduser()
                        if not selected_path.is_absolute():
                            selected_path = (Path.cwd() / selected_path).resolve()
                    else:
                        selected_path = Path("yolo11n.pt")
                    selection.m1_arch = "yolo"
                    selection.m1_model_path = selected_path
                    factory = app.state.pretrained_factory_builder(selected_path)
                    info = app.state.engine.load(selection, pipeline_factory=factory, validate_models=False)
                    warnings = list(getattr(factory, "last_warnings", []))
                    is_pretrained = bool(getattr(factory, "is_pretrained", True))
                    banner = (
                        (PRETRAINED_PERSON_WARNING if is_pretrained else "Đang dùng M4 ONNX fine-tuned.")
                        if selection.mode == "security" else PRETRAINED_COCO_WARNING
                    )
                    if warnings:
                        banner += " " + " ".join(str(item) for item in warnings)
                    app.state.active_factory = factory
                    app.state.is_pretrained = is_pretrained
                    app.state.banner = banner
                else:
                    factory = app.state.pipeline_factory
                    info = app.state.engine.load(selection, pipeline_factory=factory)
                    app.state.active_factory = factory
                    app.state.is_pretrained = False
                    app.state.banner = None
                app.state.session_info = info
                app.state.capture_faces = selection.capture_faces
                app.state.latest = None
                app.state.history.clear()
            return {"ok": True, "session": _jsonable(info), "pretrained": app.state.is_pretrained, "banner": app.state.banner}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể nạp phiên: {exc}") from exc

    @app.post("/api/session/load")
    async def session_load(request: Request) -> dict[str, Any]:
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Body phải là JSON hợp lệ.") from exc
        return await _load_session(payload)

    @app.post("/api/session/pretrained")
    async def session_pretrained(request: Request) -> dict[str, Any]:
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        payload.setdefault("mode", "traffic")
        return await _load_session(payload, pretrained_button=True)

    @app.post("/api/session/privacy")
    async def session_privacy(request: Request) -> dict[str, Any]:
        try:
            payload = await request.json()
            with app.state.lock:
                app.state.engine.set_privacy(
                    blur_plates=payload.get("blur_plates"),
                    blur_faces=payload.get("blur_faces"),
                )
            return {"ok": True, "blur_plates": app.state.engine.selection.blur_plates,
                    "blur_faces": app.state.engine.selection.blur_faces}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể cập nhật quyền riêng tư: {exc}") from exc

    def _reference_detector() -> Any | None:
        selection = app.state.engine.selection
        pipeline = app.state.engine.pipeline
        if selection is None or selection.mode != "security" or pipeline is None:
            return None
        detector = getattr(pipeline, "face_detector", None)
        try:
            from edge_alpr.detect.face import FaceDetector

            return detector if isinstance(detector, FaceDetector) else None
        except ImportError:
            return None

    @app.get("/api/security/references")
    async def security_references_list() -> dict[str, Any]:
        with app.state.lock:
            capture_faces = (
                app.state.engine.selection.capture_faces
                if app.state.engine.selection is not None else app.state.capture_faces
            )
            return _security_matcher_payload(app.state.face_matcher, capture_faces=capture_faces)

    @app.post("/api/security/references")
    async def security_reference_add(request: Request) -> dict[str, Any]:
        try:
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="Cần gửi ảnh trong trường file.")
            filename = str(getattr(upload, "filename", ""))
            if Path(filename).suffix.lower() not in _IMAGE_EXTENSIONS:
                raise HTTPException(status_code=400, detail="Ảnh hỗ trợ .jpg, .png, .webp, .bmp.")
            content = await upload.read(20 * 1024 * 1024 + 1)
            if not content or len(content) > 20 * 1024 * 1024:
                raise HTTPException(status_code=400, detail="Ảnh rỗng hoặc vượt quá giới hạn 20 MB.")
            image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise HTTPException(status_code=400, detail="Không giải mã được ảnh tải lên.")
            name = form.get("name")
            with app.state.lock:
                record = app.state.face_matcher.add_reference(
                    image,
                    str(name) if name is not None else None,
                    detector=_reference_detector(),
                )
                reference = record.to_dict()
                reference["crop_base64"] = _encode_jpeg_base64(record.crop_bgr)
                capture_faces = (
                    app.state.engine.selection.capture_faces
                    if app.state.engine.selection is not None else app.state.capture_faces
                )
                matcher_state = _security_matcher_payload(
                    app.state.face_matcher, capture_faces=capture_faces
                )
            return {"ok": True, "reference": reference, "matcher": matcher_state}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể thêm ảnh tham chiếu: {exc}") from exc

    @app.delete("/api/security/references/{ref_id}")
    async def security_reference_delete(ref_id: str) -> dict[str, Any]:
        with app.state.lock:
            if not app.state.face_matcher.remove_reference(ref_id):
                raise HTTPException(status_code=404, detail="Không tìm thấy ảnh tham chiếu.")
            capture_faces = (
                app.state.engine.selection.capture_faces
                if app.state.engine.selection is not None else app.state.capture_faces
            )
            return {"ok": True, "matcher": _security_matcher_payload(
                app.state.face_matcher, capture_faces=capture_faces
            )}

    @app.delete("/api/security/references")
    async def security_references_clear() -> dict[str, Any]:
        with app.state.lock:
            app.state.face_matcher.clear()
            capture_faces = (
                app.state.engine.selection.capture_faces
                if app.state.engine.selection is not None else app.state.capture_faces
            )
            return {"ok": True, "matcher": _security_matcher_payload(
                app.state.face_matcher, capture_faces=capture_faces
            )}

    @app.post("/api/security/config")
    async def security_config_update(request: Request) -> dict[str, Any]:
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError("Body phải là JSON object.")
            with app.state.lock:
                if "capture_faces" in payload:
                    capture_faces = payload["capture_faces"]
                    if not isinstance(capture_faces, bool):
                        raise ValueError("capture_faces phải là boolean.")
                    app.state.capture_faces = capture_faces
                    if app.state.engine.selection is not None:
                        app.state.engine.selection.capture_faces = capture_faces
                if "threshold" in payload:
                    app.state.face_matcher.set_threshold(payload["threshold"])
                    if app.state.engine.selection is not None:
                        app.state.engine.selection.face_match_threshold = app.state.face_matcher.threshold
                current_capture = (
                    app.state.engine.selection.capture_faces
                    if app.state.engine.selection is not None else app.state.capture_faces
                )
                state = _security_matcher_payload(
                    app.state.face_matcher, capture_faces=current_capture
                )
            return {"ok": True, "security_matcher": state}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể cập nhật cấu hình Security: {exc}") from exc

    @app.post("/api/infer/image")
    async def infer_image(request: Request) -> dict[str, Any]:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Cần gửi ảnh trong trường file.")
        filename = str(getattr(upload, "filename", ""))
        if Path(filename).suffix.lower() not in _IMAGE_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Ảnh hỗ trợ .jpg, .png, .webp, .bmp.")
        content = await upload.read()
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Không giải mã được ảnh tải lên.")
        if app.state.engine.pipeline is None:
            raise HTTPException(status_code=400, detail="Hãy nạp cấu hình mô hình trước.")
        try:
            with app.state.lock:
                selection = app.state.engine.selection
                old_single_image_mode = selection.single_image_mode if selection is not None else False
                if selection is not None:
                    selection.single_image_mode = True
                try:
                    output = app.state.engine.process_image(image)
                finally:
                    if selection is not None:
                        selection.single_image_mode = old_single_image_mode
                payload = _output_payload(output)
                app.state.latest = payload
                app.state.history.append(output.to_json_dict())
            return payload
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Lỗi suy luận ảnh: {exc}") from exc

    @app.post("/api/stream/video")
    async def stream_video(request: Request) -> dict[str, Any]:
        try:
            if app.state.engine.pipeline is None:
                raise ValueError("Hãy nạp cấu hình mô hình trước khi mở video.")
            content_type = request.headers.get("content-type", "")
            uploaded = False
            if "multipart/form-data" in content_type:
                form = await request.form()
                upload = form.get("file")
                if upload is not None and hasattr(upload, "read"):
                    path = app.state.stream.save_upload(str(upload.filename or "video.mp4"), await upload.read())
                    uploaded = True
                else:
                    path = form.get("path") or form.get("sample")
                loop = str(form.get("loop", "false")).lower() in {"1", "true", "yes", "on"}
            else:
                payload = await request.json()
                path = payload.get("path") or payload.get("sample")
                loop = bool(payload.get("loop", False))
            if not path:
                raise ValueError("Cần tải video lên hoặc chọn một video trong samples/.")
            sample_root = None if uploaded else (app.state.samples_dir if Path(path).expanduser().is_absolute() else None)
            if not uploaded and sample_root is None:
                # Relative names are interpreted only under samples/.
                path = (app.state.samples_dir / str(path)).resolve()
                sample_root = app.state.samples_dir
            return app.state.stream.open_video(path, loop=loop, sample_root=sample_root)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể mở video: {exc}") from exc

    @app.post("/api/stream/camera")
    async def stream_camera(request: Request) -> dict[str, Any]:
        try:
            if app.state.engine.pipeline is None:
                raise ValueError("Hãy nạp cấu hình mô hình trước khi mở camera.")
            payload = await request.json()
            source = payload.get("source", payload.get("index", 0))
            return app.state.stream.open_camera(source)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể mở camera/RTSP: {exc}") from exc

    @app.post("/api/stream/control")
    async def stream_control(request: Request) -> dict[str, Any]:
        try:
            payload = await request.json()
            return app.state.stream.control(payload.get("action", ""), loop=payload.get("loop"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể điều khiển luồng: {exc}") from exc

    def mjpeg_frames() -> Iterator[bytes]:
        while True:
            if app.state.stream.state()["active"]:
                frame_item = app.state.stream.read_frame()
                if frame_item is not None:
                    frame, timestamp = frame_item
                    try:
                        with app.state.lock:
                            output = app.state.engine.process_frame(frame, timestamp, sync=False)
                            payload = _output_payload(output, include_annotated=False)
                            app.state.latest = payload
                            app.state.history.append(output.to_json_dict())
                        ok, encoded = cv2.imencode(".jpg", output.annotated_bgr)
                        if ok:
                            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n"
                    except Exception as exc:
                        error = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                        yield b"--frame\r\nContent-Type: application/json\r\n\r\n" + error + b"\r\n"
                else:
                    time.sleep(0.08)
            else:
                time.sleep(0.2)

    @app.get("/api/stream/mjpeg")
    async def stream_mjpeg() -> StreamingResponse:
        return StreamingResponse(mjpeg_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/stream/latest")
    async def stream_latest() -> dict[str, Any]:
        return app.state.latest or {"ready": False, "stream": app.state.stream.state()}

    @app.get("/api/export/jsonl")
    async def export_jsonl() -> Response:
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in app.state.history)
        return Response(text, media_type="application/x-ndjson", headers={"Content-Disposition": "attachment; filename=edge_alpr_results.jsonl"})

    @app.get("/api/export/csv")
    async def export_csv() -> Response:
        return Response(_history_csv(app.state.history), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": "attachment; filename=edge_alpr_results.csv"})

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run("demo.server:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
