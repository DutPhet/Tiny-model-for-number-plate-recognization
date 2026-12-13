"""FastAPI localhost application for the VN-EdgeAlpr demo."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
import csv
from dataclasses import asdict
import io
import json
import logging
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, AsyncIterator, Callable
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from demo.captures import CaptureHistory, _redact
from demo.engine import DemoEngine, DemoFrameOutput, _crop_bounds, _safe_crop
from demo.registry import (
    ARCHITECTURES,
    PRESETS,
    TRAFFIC_MODES,
    DemoSelectionConfig,
    list_candidates_for_module,
    scan_weights_dir,
    selection_from_preset,
)


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
_MAX_IMAGE_BYTES = 20 * 1024 * 1024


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
    if include_annotated:
        payload["annotated_image_base64"] = _encode_jpeg_base64(output.annotated_bgr)
    return payload


def _privacy_frame(frame: np.ndarray, output: DemoFrameOutput | None, enabled: bool) -> np.ndarray:
    """Redact observed plate regions before transmission or storage."""
    if not enabled or output is None or output.mode not in TRAFFIC_MODES:
        return frame
    boxes = [bounds for v in output.vehicles
             if (bounds := _crop_bounds(frame, v.observed_plate_box_xyxy or v.plate_box_xyxy, 0))]
    return _redact(frame.copy(), boxes) if boxes else frame


def _annotate_stream_frame(frame: np.ndarray, output: DemoFrameOutput, private: bool) -> np.ndarray:
    from edge_alpr.visualize import draw_plate_annotation

    image = frame.copy()
    for vehicle in output.vehicles:
        text = "" if private else vehicle.plate_display
        if output.mode != "traffic_fullframe" and vehicle.vehicle_box_xyxy:
            bounds = _crop_bounds(frame, vehicle.vehicle_box_xyxy, 0)
            if bounds:
                draw_plate_annotation(image, bounds, f"#{vehicle.track_id} {vehicle.vehicle_class}", True)
        if vehicle.plate_box_xyxy:
            draw_plate_annotation(image, vehicle.plate_box_xyxy, text, vehicle.is_locked)
    return image


def _jpeg(frame: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("Không mã hóa được khung MJPEG")
    return encoded.tobytes()


class _MjpegPlayout:
    """Bounded JPEG playout queue. Only same-frame inference can replace an image."""

    def __init__(self):
        self.frames = OrderedDict()
        self.size = 0
        self.scope = None
        self.last_annotation = None

    def reset(self, scope):
        self.frames.clear()
        self.size = 0
        self.scope = scope
        self.last_annotation = None

    def append(self, source_idx, frame, deadline):
        data = _jpeg(frame)
        self.frames[source_idx] = (deadline, data)
        self.size += len(data)

    def annotate(self, key, result):
        if key is None or key[:2] != self.scope or key == self.last_annotation:
            return
        self.last_annotation = key
        if key[2] in self.frames and (result.vehicles):
            deadline, raw = self.frames[key[2]]
            annotated = _jpeg(_annotate_stream_frame(result.annotated_bgr, result, False))
            self.frames[key[2]] = (deadline, annotated)
            self.size += len(annotated) - len(raw)

    def take_due(self, now):
        if not self.frames:
            return None
        deadline, _ = next(iter(self.frames.values()))
        if now < deadline and self.size < 48 * 1024 * 1024 and len(self.frames) < 120:
            return None
        index, (_, data) = self.frames.popitem(last=False)
        self.size -= len(data)
        return index, data


class MediaStreamController:
    """Own demo media capture, with wall-clock video pacing and live latest-wins reads."""

    def __init__(
        self,
        capture_factory: Callable[[Any], Any] | None = None,
        *,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self._capture_factory = capture_factory or cv2.VideoCapture
        self._condition = threading.Condition(threading.RLock())
        self._lock = self._condition
        self._monotonic = monotonic or time.monotonic
        self._capture: Any | None = None
        self._kind: str | None = None
        self._source: str | int | None = None
        self._playing = False
        self._loop = False
        self._step_pending = False
        self._realtime_sync = True
        self._frame_idx = 0
        self._eof = False
        self._current_frame_idx: int | None = None
        self._next_frame_idx = 0
        self._frame_count = 0
        self._display_timestamp = None
        self._video_fps = 0.0
        self._playback_elapsed_sec = 0.0
        self._playback_t0: float | None = None
        self._dropped_frames = 0
        self._source_skipped_frames = 0
        self._display_dropped_frames = 0
        self._inference_fps = 0.0
        self._inference_times: deque[float] = deque(maxlen=30)
        self._latest_input_frame: tuple[np.ndarray, float, int, int] | None = None
        self._generation = 0
        self._reset_generation: int | None = None
        self._camera_stop: threading.Event | None = None
        self._camera_thread: threading.Thread | None = None
        self._camera_latest: tuple[np.ndarray, float, int] | None = None
        self._camera_next_frame_idx = 0
        self._camera_capture_times: deque[float] = deque(maxlen=30)
        self._camera_fps = 0.0
        self._temp_dir = tempfile.TemporaryDirectory(prefix="edge_alpr_demo_")

    def _wait_locked(self, timeout: float) -> None:
        """Wait interruptibly; isolated for deterministic pacing tests."""
        self._condition.wait(timeout=max(0.0, timeout))

    def _elapsed_locked(self, now: float | None = None) -> float:
        if self._kind != "video":
            return 0.0
        current = self._monotonic() if now is None else now
        if self._playback_t0 is None:
            return self._playback_elapsed_sec
        if self._playing and not self._step_pending:
            return max(self._playback_elapsed_sec, current - self._playback_t0)
        return self._playback_elapsed_sec

    def _anchor_video_clock_locked(self, elapsed_sec: float) -> None:
        self._playback_elapsed_sec = max(0.0, float(elapsed_sec))
        self._playback_t0 = self._monotonic() - self._playback_elapsed_sec

    def _start_video_clock_locked(self) -> None:
        if self._kind == "video" and self._playback_t0 is None:
            self._playback_t0 = self._monotonic() - self._playback_elapsed_sec

    def _freeze_video_clock_locked(self) -> None:
        if self._kind == "video":
            self._playback_elapsed_sec = self._elapsed_locked()

    def _open_capture(
        self,
        source: Any,
        kind: str,
        *,
        loop: bool = False,
        realtime_sync: bool = True,
    ) -> dict[str, Any]:
        self.stop()
        capture = self._capture_factory(source)
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            raise ValueError(f"Không mở được nguồn video/camera: {source}")
        try:
            raw_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        except (AttributeError, TypeError, ValueError, cv2.error):
            raw_fps = 0.0
        fps = raw_fps if np.isfinite(raw_fps) and raw_fps > 0.0 else (30.0 if kind == "video" else 0.0)
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if kind == "video" else 0
        except (AttributeError, TypeError, ValueError, OverflowError, cv2.error):
            count = 0
        camera_stop = threading.Event() if kind == "camera" else None
        with self._condition:
            self._capture = capture
            self._eof = False
            self._kind = kind
            self._source = source
            self._playing = True
            self._loop = bool(loop)
            self._step_pending = False
            self._realtime_sync = bool(realtime_sync)
            self._frame_idx = 0
            self._current_frame_idx = None
            self._next_frame_idx = 0
            self._video_fps = fps
            self._frame_count = max(0, count)
            self._display_timestamp = None
            self._playback_elapsed_sec = 0.0
            self._playback_t0 = None
            self._dropped_frames = 0
            self._source_skipped_frames = 0
            self._display_dropped_frames = 0
            self._inference_fps = 0.0
            self._inference_times.clear()
            self._latest_input_frame = None
            self._generation += 1
            self._reset_generation = None
            self._camera_stop = camera_stop
            self._camera_latest = None
            self._camera_next_frame_idx = 0
            self._camera_capture_times.clear()
            self._camera_fps = fps if kind == "camera" and fps > 0.0 else 0.0
            self._condition.notify_all()
            if kind == "camera":
                reader = threading.Thread(
                    target=self._camera_reader,
                    args=(capture, camera_stop),
                    name="edge-alpr-latest-frame",
                    daemon=True,
                )
                self._camera_thread = reader
            else:
                self._camera_thread = None
                reader = None
        if reader is not None:
            reader.start()
        return self.state()

    def _camera_reader(self, capture: Any, stop_event: threading.Event) -> None:
        """Drain a live source continuously and retain only its newest decoded frame."""
        while not stop_event.is_set():
            try:
                ok, frame = capture.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                stop_event.wait(0.01)
                continue
            captured_at = self._monotonic()
            with self._condition:
                if self._capture is not capture or stop_event.is_set():
                    return
                frame_idx = self._camera_next_frame_idx
                self._camera_next_frame_idx += 1
                self._camera_capture_times.append(captured_at)
                if len(self._camera_capture_times) >= 2:
                    span = self._camera_capture_times[-1] - self._camera_capture_times[0]
                    if span > 0.0:
                        self._camera_fps = (len(self._camera_capture_times) - 1) / span
                if self._camera_latest is not None:
                    self._display_dropped_frames += 1
                    self._dropped_frames += 1
                self._camera_latest = (np.asarray(frame), captured_at, frame_idx)
                self._condition.notify_all()

    def open_video(
        self,
        path: str | Path,
        *,
        loop: bool = False,
        sample_root: Path | None = None,
        realtime_sync: bool = True,
    ) -> dict[str, Any]:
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
        return self._open_capture(
            str(video), "video", loop=loop, realtime_sync=realtime_sync
        )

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

    def _rewind_video_locked(self, capture: Any) -> None:
        self._eof = False
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._frame_idx = 0
        self._current_frame_idx = None
        self._next_frame_idx = 0
        self._playback_elapsed_sec = 0.0
        self._playback_t0 = None
        self._latest_input_frame = None
        self._generation += 1
        self._reset_generation = self._generation

    def _finish_video_locked(self) -> None:
        self._eof = True
        self._freeze_video_clock_locked()
        self._playing = False
        self._step_pending = False
        self._condition.notify_all()

    def _read_video_next_locked(self, capture: Any, *, step: bool) -> tuple[np.ndarray, float] | None:
        current_idx = self._next_frame_idx
        if step or not self._realtime_sync or not self._playing:
            ok, frame = capture.read()
            if not ok and self._loop:
                self._rewind_video_locked(capture)
                current_idx = 0
                ok, frame = capture.read()
        else:
            elapsed = self._elapsed_locked()
            target_frame_idx = int(elapsed * self._video_fps)
            if current_idx < self._frame_count:
                # A late display tick should still retrieve the final picture
                # before the next read reports EOF.
                target_frame_idx = min(target_frame_idx, self._frame_count - 1)
            if current_idx < target_frame_idx:
                grab = getattr(capture, "grab", None)
                retrieve = getattr(capture, "retrieve", None)
                if callable(grab) and callable(retrieve):
                    while self._next_frame_idx < target_frame_idx:
                        if not grab():
                            if not self._loop:
                                self._finish_video_locked()
                                return None
                            self._rewind_video_locked(capture)
                            current_idx = 0
                            ok, frame = capture.read()
                            break
                        self._next_frame_idx += 1
                        self._source_skipped_frames += 1
                    else:
                        current_idx = self._next_frame_idx
                        if not grab():
                            if not self._loop:
                                self._finish_video_locked()
                                return None
                            self._rewind_video_locked(capture)
                            current_idx = 0
                            ok, frame = capture.read()
                        else:
                            self._next_frame_idx += 1
                            ok, frame = retrieve()
                else:  # Compatibility for minimal capture stubs; OpenCV uses grab/retrieve.
                    while self._next_frame_idx < target_frame_idx:
                        ok, frame = capture.read()
                        if not ok:
                            break
                        self._next_frame_idx += 1
                        self._source_skipped_frames += 1
                    current_idx = self._next_frame_idx
                    if ok:
                        ok, frame = capture.read()
                        self._next_frame_idx += 1
            else:
                ok, frame = capture.read()

        if not ok or frame is None:
            if self._loop and self._playing:
                self._rewind_video_locked(capture)
                current_idx = 0
                ok, frame = capture.read()
            if not ok or frame is None:
                self._finish_video_locked()
                return None

        self._next_frame_idx = current_idx + 1
        self._current_frame_idx = current_idx
        self._frame_idx = current_idx + 1
        timestamp = current_idx / self._video_fps
        if step:
            self._playing = False
            self._step_pending = False
            self._anchor_video_clock_locked(timestamp)
            self._condition.notify_all()
        return np.asarray(frame), float(timestamp)

    def read_frame(self) -> tuple[np.ndarray, float] | None:
        """Compatibility wrapper; callers needing display/inference mode use read_display_frame."""
        item = self.read_display_frame()
        return None if item is None else (item[0], item[1])

    def _publish_input_locked(
        self, frame: np.ndarray, timestamp: float, frame_idx: int
    ) -> None:
        if self._latest_input_frame is not None:
            self._dropped_frames += 1
        self._latest_input_frame = (
            np.asarray(frame), float(timestamp), int(frame_idx), self._generation
        )
        self._condition.notify_all()

    def read_display_frame(self) -> tuple[np.ndarray, float, bool, int] | None:
        packet = self.read_display_packet()
        return packet[:4] if packet else None

    def read_display_packet(self) -> tuple[np.ndarray, float, bool, int, int] | None:
        """Return one display frame and enqueue it for async inference when realtime."""
        with self._condition:
            capture = self._capture
            if capture is None or (not self._playing and not self._step_pending):
                return None
            if self._kind == "camera":
                while self._camera_latest is None and self._capture is capture and (self._playing or self._step_pending):
                    self._condition.wait(timeout=0.1)
                    if self._camera_latest is None:
                        return None
                if self._capture is not capture or not (self._playing or self._step_pending):
                    return None
                item = self._camera_latest
                if item is None:
                    return None
                self._camera_latest = None
                frame, timestamp, frame_idx = item
                self._display_timestamp = timestamp
                self._frame_idx += 1
                self._current_frame_idx = frame_idx
                stepping = self._step_pending
                decoupled = not stepping
                if stepping:
                    self._step_pending = False
                    self._playing = False
                if decoupled:
                    self._publish_input_locked(frame, timestamp, frame_idx)
                return frame, float(timestamp), decoupled, self._generation, frame_idx

            stepping = self._step_pending
            while self._realtime_sync and self._playing and not stepping:
                elapsed = self._elapsed_locked()
                target_frame_idx = int((elapsed + 1e-9) * self._video_fps)
                if self._next_frame_idx <= target_frame_idx:
                    break
                delay = self._next_frame_idx / self._video_fps - elapsed
                self._start_video_clock_locked()
                delay = self._next_frame_idx / self._video_fps - self._elapsed_locked()
                self._wait_locked(max(0.001, delay + 1e-6))
                if self._capture is not capture:
                    return None
                if self._step_pending:
                    stepping = True
                    break
                if not self._playing:
                    return None

            if stepping:
                self._step_pending = False
            if self._playing and not stepping:
                self._start_video_clock_locked()
            item = self._read_video_next_locked(capture, step=stepping)
            if item is None:
                return None
            frame, timestamp = item
            self._display_timestamp = timestamp
            decoupled = bool(self._realtime_sync and not stepping)
            if decoupled:
                assert self._current_frame_idx is not None
                self._publish_input_locked(frame, timestamp, self._current_frame_idx)
            return frame, timestamp, decoupled, self._generation, int(self._current_frame_idx)

    def wait_for_latest_input(
        self, stop_event: threading.Event
    ) -> tuple[np.ndarray, float, int, int] | None:
        """Wait until realtime inference has a newest frame to consume."""
        with self._condition:
            while not stop_event.is_set():
                if self._latest_input_frame is not None and self._playing and self._capture is not None:
                    item = self._latest_input_frame
                    self._latest_input_frame = None
                    return item
                self._condition.wait()
            return None

    def clear_pending_input(self) -> None:
        with self._condition:
            self._latest_input_frame = None
            self._condition.notify_all()

    def start_inference_session(self) -> int:
        """Invalidate queued frames and FPS history without moving the playhead."""
        with self._condition:
            self._generation += 1
            self._latest_input_frame = None
            self._inference_times.clear()
            self._inference_fps = 0.0
            self._condition.notify_all()
            return self._generation

    def set_realtime_sync(self, enabled: bool) -> dict[str, Any]:
        with self._condition:
            if self._kind != "video":
                raise ValueError("Realtime 1.0x chỉ áp dụng cho video tệp")
            self._realtime_sync = bool(enabled)
            # Re-anchor at the next frame so changing modes cannot create a seek/drop jump.
            self._anchor_video_clock_locked(self._next_frame_idx / self._video_fps)
            self._condition.notify_all()
        return self.state()

    def mark_inferred(self) -> None:
        with self._condition:
            now = self._monotonic()
            self._inference_times.append(now)
            if len(self._inference_times) >= 2:
                span = self._inference_times[-1] - self._inference_times[0]
                self._inference_fps = (len(self._inference_times) - 1) / span if span > 0 else 0.0

    def control(
        self,
        action: str,
        *,
        loop: bool | None = None,
        realtime_sync: bool | None = None,
        frame_idx: int | None = None,
    ) -> dict[str, Any]:
        command = str(action).lower()
        if command == "realtime_sync":
            if realtime_sync is None:
                raise ValueError("Lệnh realtime_sync cần giá trị boolean")
            return self.set_realtime_sync(realtime_sync)
        with self._condition:
            capture = self._capture
            if command == "stop":
                pass
            elif capture is None:
                raise ValueError("Chưa có nguồn video/camera đang mở")
            elif command == "play":
                if self._kind == "video":
                    self._playback_t0 = (
                        None if self._current_frame_idx is None and self._playback_elapsed_sec == 0.0
                        else self._monotonic() - self._playback_elapsed_sec
                    )
                self._playing = True
                self._step_pending = False
                self._condition.notify_all()
            elif command == "pause":
                self._freeze_video_clock_locked()
                self._playing = False
                self._step_pending = False
                self._latest_input_frame = None
                self._condition.notify_all()
            elif command == "step":
                self._freeze_video_clock_locked()
                self._playing = False
                self._step_pending = True
                self._latest_input_frame = None
                self._condition.notify_all()
            elif command == "seek":
                if self._kind != "video" or type(frame_idx) is not int or not 0 <= frame_idx < self._frame_count:
                    raise ValueError("Vị trí tua nằm ngoài video")
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx):
                    raise ValueError("Nguồn video không hỗ trợ tua")
                self._eof = False
                self._next_frame_idx = frame_idx
                self._display_timestamp = None
                self._latest_input_frame = None
                self._generation += 1
                self._reset_generation = self._generation
                self._step_pending = not self._playing
                self._anchor_video_clock_locked(frame_idx / self._video_fps)
            elif command == "restart":
                if self._kind != "video":
                    raise ValueError("Restart chỉ khả dụng cho video")
                self._rewind_video_locked(capture)
                self._playing = True
                self._step_pending = False
            elif command == "loop":
                self._loop = not self._loop if loop is None else bool(loop)
            else:
                raise ValueError("Lệnh điều khiển phải là play, pause, step, restart, loop hoặc stop")
            if realtime_sync is not None and self._kind == "video":
                self._realtime_sync = bool(realtime_sync)
                self._anchor_video_clock_locked(self._next_frame_idx / self._video_fps)
            self._condition.notify_all()
        if command == "stop":
            self.stop()
        return self.state()

    def stop(self) -> None:
        with self._condition:
            capture, self._capture = self._capture, None
            camera_stop, self._camera_stop = self._camera_stop, None
            camera_thread, self._camera_thread = self._camera_thread, None
            if camera_stop is not None:
                camera_stop.set()
            self._kind = None
            self._source = None
            self._playing = False
            self._step_pending = False
            self._frame_idx = 0
            self._current_frame_idx = None
            self._next_frame_idx = 0
            self._video_fps = 0.0
            self._playback_elapsed_sec = 0.0
            self._playback_t0 = None
            self._dropped_frames = 0
            self._source_skipped_frames = 0
            self._display_dropped_frames = 0
            self._inference_fps = 0.0
            self._inference_times.clear()
            self._latest_input_frame = None
            self._generation += 1
            self._reset_generation = None
            self._camera_latest = None
            self._camera_capture_times.clear()
            self._camera_fps = 0.0
            self._condition.notify_all()
        if camera_thread is not None and camera_thread is not threading.current_thread():
            camera_thread.join(timeout=2.0)
        if capture is not None:
            capture.release()

    def state(self) -> dict[str, Any]:
        with self._condition:
            return {
                "active": self._capture is not None,
                "eof": self._capture is not None and self._eof,
                "running": self._capture is not None and self._playing,
                "playing": self._playing,
                "loop": self._loop,
                "kind": self._kind,
                "source": self._source,
                "frame_idx": self._frame_idx,
                "current_frame_idx": self._current_frame_idx,
                "frame_count": self._frame_count if self._kind == "video" else 0,
                "display_timestamp": self._display_timestamp,
                "video_fps": (
                    self._video_fps if self._kind == "video"
                    else self._camera_fps if self._kind == "camera" else 0.0
                ),
                "inference_fps": self._inference_fps,
                "dropped_frames": self._dropped_frames,
                "source_skipped_frames": self._source_skipped_frames,
                "display_dropped_frames": self._display_dropped_frames,
                "realtime_sync": self._realtime_sync,
                "elapsed_play_sec": self._elapsed_locked(),
                "generation": self._generation,
                "reset_generation": self._reset_generation,
            }

    def close(self) -> None:
        self.stop()
        self._temp_dir.cleanup()


def _selection_from_payload(
    payload: dict[str, Any], *, weights_dir: Path, base_config_path: Path, plate_rules_path: Path,
) -> DemoSelectionConfig:
    allowed = {
        "mode", "provider", "view_mode", "m1_arch", "m1_model_path", "m1_conf",
        "m2_model_path", "m2_conf", "m3_arch", "m3_model_path",
        "max_plate_batch",
        "blur_plates", "single_image_mode", "full_frame_capture",
    }
    values = {key: payload[key] for key in allowed if key in payload}
    for key in ("m1_model_path", "m2_model_path", "m3_model_path"):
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
        "m3": "m3", "m3_ocr": "m3",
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
        "fps", "timing_ms", "summary_counts",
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
        rows = frame.get("vehicles", [])
        if not rows:
            writer.writerow(common)
        for item in rows:
            row = dict(common)
            row.update({key: item.get(key) for key in (
                "track_id", "vehicle_class", "class_conf", "plate_text", "plate_display",
                "plate_layout", "is_locked", "votes", "vote_score",
            )})
            row["vehicle_box_xyxy"] = json.dumps(item.get("vehicle_box_xyxy"), ensure_ascii=False)
            row["plate_box_xyxy"] = json.dumps(item.get("plate_box_xyxy"), ensure_ascii=False)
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
    capture_factory: Callable[[Any], Any] | None = None,
    captures_dir: Path = Path("runs/demo_captures"),
) -> FastAPI:
    """Create an independently configurable app instance (also used by tests)."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        import onnxruntime as ort

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            logging.getLogger("uvicorn.error").warning(
                "Demo đang dùng môi trường CPU. Hãy mở Web Demo bằng start_demo.ps1 để dùng .venv-yolo."
            )
        yield
        _app.state.inference_stop.set()
        _app.state.stream.stop()
        _app.state.stream.clear_pending_input()
        inference_thread = _app.state.inference_thread
        if inference_thread is not None:
            inference_thread.join(timeout=2.0)
        _app.state.stream.close()
        with _app.state.inference_lock:
            _app.state.engine.close()
        await asyncio.to_thread(_app.state.captures.close)

    app = FastAPI(
        title="VN-EdgeAlpr Monitor", docs_url=None, redoc_url=None,
        lifespan=lifespan,
    )
    app.state.weights_dir = Path(weights_dir).expanduser().resolve()
    app.state.samples_dir = Path(samples_dir).expanduser().resolve()
    app.state.base_config_path = Path(base_config_path).expanduser().resolve()
    app.state.plate_rules_path = Path(plate_rules_path).expanduser().resolve()
    app.state.engine = engine or DemoEngine()
    app.state.pipeline_factory = pipeline_factory
    app.state.session_info = None
    app.state.active_preset_id: str | None = None
    app.state.stream = MediaStreamController(capture_factory=capture_factory)
    app.state.pipeline_generation = 0
    app.state.pipeline_stream_generation = app.state.stream.state()["generation"]
    app.state.pipeline_dirty = False
    app.state.last_infer_sec = 0.0
    app.state.latest: dict[str, Any] | None = None
    app.state.latest_frame_result: DemoFrameOutput | None = None
    app.state.latest_frame_key = None
    app.state.displayed_frame_idx = None
    app.state.history: deque[dict[str, Any]] = deque(maxlen=5000)
    app.state.captures = CaptureHistory(Path(captures_dir))
    app.state.mjpeg_token: int = 0
    app.state.lock = threading.RLock()
    app.state.result_lock = threading.RLock()
    app.state.inference_lock = threading.RLock()
    app.state.inference_stop = threading.Event()
    app.state.inference_thread: threading.Thread | None = None
    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    def _clear_latest_result() -> None:
        with app.state.result_lock, app.state.lock:
            app.state.latest_frame_result = None
            app.state.latest_frame_key = None
            app.state.displayed_frame_idx = None
            app.state.latest = None

    def _reset_pipeline_for_stream_seek() -> None:
        """Reset temporal state after a seek without reopening model sessions."""
        with app.state.inference_lock:
            pipeline = app.state.engine.pipeline
            if pipeline is None:
                app.state.pipeline_dirty = False
                app.state.pipeline_stream_generation = app.state.stream.state()["generation"]
                return
            reset = getattr(pipeline, "reset", None)
            if callable(reset):
                reset()
                app.state.pipeline_dirty = False
                app.state.pipeline_stream_generation = app.state.stream.state()["generation"]
                return

            tracker = getattr(pipeline, "tracker", None)
            worker = getattr(pipeline, "worker", None)
            voter = getattr(pipeline, "voter", None)
            dispatcher = getattr(pipeline, "dispatcher", None)
            track_ids: set[int] = set()
            if tracker is not None:
                track_ids.update(int(tid) for tid in getattr(tracker, "tracks", {}))
            if worker is not None:
                track_ids.update(int(tid) for tid in getattr(worker, "pending_jobs", {}))
                track_ids.update(int(tid) for tid in worker.running_ids())
                track_ids.update(int(result.track_id) for result in getattr(worker, "completed_results", ()))
            if voter is not None:
                track_ids.update(int(tid) for tid in getattr(voter, "_tracks", {}))
                track_ids.update(int(tid) for tid in getattr(voter, "_locked_ids", ()))
            if dispatcher is not None:
                track_ids.update(int(tid) for tid in getattr(dispatcher, "plate_miss_streak", {}))
                track_ids.update(int(tid) for tid in getattr(dispatcher, "plate_cooldown_until", {}))
            for track_id in track_ids:
                if worker is not None:
                    worker.remove_track(track_id)
                if dispatcher is not None:
                    dispatcher.on_track_removed(track_id)
                if voter is not None:
                    voter.on_track_removed(track_id)
            if tracker is not None:
                for track_id in list(getattr(tracker, "_tracks", {})):
                    tracker._remove(track_id)
                tracker._frame_width = None
                tracker._kalman = None
            stabilizer = getattr(tracker, "class_stabilizer", None)
            if stabilizer is not None:
                getattr(stabilizer, "_scores", {}).clear()
                getattr(stabilizer, "_current_cls", {}).clear()
            for name in ("_plate_boxes", "_reread_boxes", "_last_request"):
                value = getattr(pipeline, name, None)
                if hasattr(value, "clear"):
                    value.clear()
            for name in ("_frame_idx", "_fps_ema"):
                if hasattr(pipeline, name):
                    setattr(pipeline, name, 0 if name == "_frame_idx" else 0.0)
            if hasattr(pipeline, "_last_ts"):
                pipeline._last_ts = None
            app.state.pipeline_dirty = False
            app.state.pipeline_stream_generation = app.state.stream.state()["generation"]

    def _sync_pipeline_generation(generation: int) -> None:
        """Reset temporal state once when a dirty pipeline crosses stream generations."""
        with app.state.inference_lock:
            if app.state.pipeline_stream_generation == generation:
                return
            if app.state.pipeline_dirty:
                _reset_pipeline_for_stream_seek()
            app.state.pipeline_stream_generation = generation

    def _publish_inference_result(output: DemoFrameOutput, frame: np.ndarray, scope, source_idx: int) -> None:
        app.state.captures.observe(scope, frame, output)
        metadata = output.to_json_dict()
        with app.state.result_lock, app.state.lock:
            metadata["source_frame_idx"] = source_idx
            app.state.latest_frame_key = (*scope, source_idx)
            app.state.latest_frame_result = output
            app.state.latest = metadata
            app.state.history.append(metadata)

    def _inference_loop() -> None:
        while not app.state.inference_stop.is_set():
            item = app.state.stream.wait_for_latest_input(app.state.inference_stop)
            if item is None:
                continue
            frame, timestamp, source_idx, generation = item
            try:
                with app.state.inference_lock:
                    stream = app.state.stream.state()
                    if generation != stream["generation"] or not stream["playing"]:
                        continue
                    key = app.state.latest_frame_key
                    if key and key[:2] == (app.state.pipeline_generation, generation) and source_idx <= key[2]:
                        continue  # A synchronous Step has already passed this pending input.
                    _sync_pipeline_generation(generation)
                    started = time.perf_counter()
                    app.state.pipeline_dirty = True
                    output = app.state.engine.process_frame(frame, timestamp, sync=False, render_annotated=False)
                    app.state.last_infer_sec = time.perf_counter() - started
                    stream = app.state.stream.state()
                    if generation == stream["generation"]:
                        app.state.stream.mark_inferred()
                        _publish_inference_result(output, frame, (app.state.pipeline_generation, generation), source_idx)
            except Exception as exc:
                app.state.latest_error = str(exc)

    def _ensure_inference_worker() -> None:
        thread = app.state.inference_thread
        if thread is not None and thread.is_alive():
            return
        app.state.inference_stop.clear()
        thread = threading.Thread(
            target=_inference_loop, name="edge-alpr-demo-inference", daemon=True
        )
        app.state.inference_thread = thread
        thread.start()

    app.state.start_inference_worker = _ensure_inference_worker

    def _stream_latest_payload() -> dict[str, Any]:
        with app.state.lock:
            latest = app.state.latest
        stream = app.state.stream.state()
        payload = dict(latest or {"ready": False})
        stream["displayed_frame_idx"] = app.state.displayed_frame_idx
        payload["stream"] = stream
        payload["stale_after_sec"] = max(0.75, min(2.5, app.state.last_infer_sec * 2.5))
        payload["history_revision"] = app.state.captures.revision
        return payload

    @app.get("/api/history")
    def history_list():
        return app.state.captures.snapshot()

    @app.get("/api/history/{capture_id}")
    def history_detail(capture_id: str):
        record = app.state.captures.get(capture_id)
        if record is None:
            raise HTTPException(404, "Bản ghi không còn trong lịch sử.")
        return record

    @app.delete("/api/history")
    def history_clear():
        app.state.captures.clear()
        return app.state.captures.snapshot()

    @app.get("/api/captures/{filename}")
    def capture_image(filename: str):
        path = app.state.captures.image_path(filename)
        if path is None:
            raise HTTPException(404, "Ảnh chụp không còn trong lịch sử.")
        try:
            return Response(path.read_bytes(), media_type="image/jpeg")
        except FileNotFoundError as exc:
            raise HTTPException(404, "Ảnh chụp đã được xóa.") from exc

    @app.get("/api/samples/preview")
    def sample_preview(path: str):
        sample = (app.state.samples_dir / path).resolve()
        if (not sample.is_relative_to(app.state.samples_dir) or not sample.is_file()
                or sample.suffix.lower() not in _VIDEO_EXTENSIONS):
            raise HTTPException(404, "Không tìm thấy video mẫu.")
        capture = cv2.VideoCapture(str(sample))
        try:
            ok, frame = capture.read()
            if not ok:
                raise HTTPException(422, "Không đọc được khung hình đầu tiên.")
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise HTTPException(422, "Không mã hóa được ảnh xem trước.")
            return Response(jpeg.tobytes(), media_type="image/jpeg")
        finally:
            capture.release()

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(static_dir / "index.html", media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-cache"})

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
        with app.state.lock:
            defaults = {
                "mode": "traffic", "provider": "auto", "view_mode": "both",
                "m1_arch": "yolo", "m1_conf": 0.35, "m2_conf": 0.40,
                "m3_arch": "ppocr", "max_plate_batch": None,
                "blur_plates": False,
            }
            if app.state.engine.selection is not None:
                defaults.update(_jsonable(asdict(app.state.engine.selection)))
            defaults["preset_id"] = app.state.active_preset_id
            session_info = app.state.session_info
            models = session_info.get("models", {}) if isinstance(session_info, dict) else {}
            if isinstance(models, dict):
                for module in ("m1", "m2", "m3"):
                    field = f"{module}_model_path"
                    if defaults.get(field) is None and models.get(module) is not None:
                        defaults[field] = str(models[module])
            session_payload = {
                "loaded": app.state.engine.pipeline is not None,
                "info": _jsonable(app.state.session_info),
            }
            latest_payload = app.state.latest
        return {
            "presets": [asdict(preset) for preset in PRESETS.values()],
            "architectures": {
                module: [asdict(item) for item in items]
                for module, items in ARCHITECTURES.items()
            },
            "weights": weights_payload,
            "config": defaults,
            "session": session_payload,
            "stream": app.state.stream.state(),
            "samples": _sample_videos(app.state.samples_dir),
            "latest": latest_payload,
        }

    async def _load_session(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            selection = _selection_from_payload(
                payload,
                weights_dir=app.state.weights_dir,
                base_config_path=app.state.base_config_path,
                plate_rules_path=app.state.plate_rules_path,
            )
            if not payload.get("keep_source", False):
                app.state.stream.stop()

            def _do_load() -> dict[str, Any]:
                with app.state.inference_lock:
                    info = app.state.engine.load(
                        selection, pipeline_factory=app.state.pipeline_factory
                    )
                    logging.getLogger("uvicorn.error").info("Demo %s | requested=%s | actual providers=%s",
                                                            selection.mode, selection.provider, info.get("model_providers"))
                    with app.state.result_lock, app.state.lock:
                        app.state.session_info = info
                        preset_id = payload.get("preset_id")
                        app.state.active_preset_id = (
                            str(preset_id) if isinstance(preset_id, str) and preset_id else None
                        )
                        app.state.pipeline_generation += 1
                        app.state.pipeline_stream_generation = app.state.stream.start_inference_session()
                        _clear_latest_result()
                        app.state.last_infer_sec = 0.0
                        app.state.pipeline_dirty = False
                        app.state.latest = None
                        app.state.history.clear()
                        return {
                            "ok": True,
                            "session": _jsonable(info),
                        }

            return await asyncio.to_thread(_do_load)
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

    @app.post("/api/session/privacy")
    async def session_privacy(request: Request) -> dict[str, Any]:
        try:
            payload = await request.json()
            with app.state.lock:
                app.state.engine.set_privacy(
                    blur_plates=payload.get("blur_plates"),
                )
                return {
                    "ok": True,
                    "blur_plates": app.state.engine.selection.blur_plates,
                }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể cập nhật quyền riêng tư: {exc}") from exc

    def _run_image(image: np.ndarray, include_crops: bool = True) -> dict[str, Any]:
        with app.state.inference_lock:
            if app.state.pipeline_dirty:
                _reset_pipeline_for_stream_seek()
            with app.state.lock:
                selection = app.state.engine.selection
                old_single_image_mode = selection.single_image_mode if selection is not None else False
                if selection is not None:
                    selection.single_image_mode = True
            try:
                output = app.state.engine.process_image(image, render_annotated=False)
            finally:
                app.state.pipeline_dirty = True
                if selection is not None:
                    with app.state.lock:
                        selection.single_image_mode = old_single_image_mode
            clean = _privacy_frame(image, output, output.blur_plates_active)
            output.annotated_bgr = clean
            output.timing_ms["render"] = 0.0
            app.state.captures.observe(uuid4().hex, image, output)
            if include_crops:  # Compatibility with existing still-image API clients.
                for record in output.vehicles:
                    record.vehicle_crop_bgr = _safe_crop(clean, record.vehicle_box_xyxy)
                    if not output.blur_plates_active:
                        record.plate_crop_bgr = _safe_crop(clean, record.plate_box_xyxy)
                payload = _output_payload(output)
            else:
                payload = output.to_json_dict()
                payload["annotated_image_base64"] = _encode_jpeg_base64(clean)
            app.state.pipeline_stream_generation = None
            history_row = output.to_json_dict()
            with app.state.lock:
                app.state.latest = history_row
                app.state.history.append(history_row)
            return payload

    app.state.run_image_pipeline = _run_image

    @app.post("/api/infer/image")
    async def infer_image(request: Request, include_crops: bool = True) -> dict[str, Any]:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Cần gửi ảnh trong trường file.")
        filename = str(getattr(upload, "filename", ""))
        if Path(filename).suffix.lower() not in _IMAGE_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Ảnh hỗ trợ .jpg, .png, .webp, .bmp.")
        content = await upload.read(_MAX_IMAGE_BYTES + 1)
        if not content or len(content) > _MAX_IMAGE_BYTES:
            raise HTTPException(status_code=400, detail="Ảnh rỗng hoặc vượt quá giới hạn 20 MB.")
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Không giải mã được ảnh tải lên.")
        if app.state.engine.pipeline is None:
            raise HTTPException(status_code=400, detail="Hãy nạp cấu hình mô hình trước.")

        try:
            return await asyncio.to_thread(_run_image, image, include_crops)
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
                realtime_sync = str(form.get("realtime_sync", "true")).lower() in {"1", "true", "yes", "on"}
            else:
                payload = await request.json()
                path = payload.get("path") or payload.get("sample")
                loop = bool(payload.get("loop", False))
                realtime_sync = payload.get("realtime_sync", True)
                if not isinstance(realtime_sync, bool):
                    raise ValueError("realtime_sync phải là boolean")
            if not path:
                raise ValueError("Cần tải video lên hoặc chọn một video trong samples/.")
            sample_root = None if uploaded else (app.state.samples_dir if Path(path).expanduser().is_absolute() else None)
            if not uploaded and sample_root is None:
                # Relative names are interpreted only under samples/.
                path = (app.state.samples_dir / str(path)).resolve()
                sample_root = app.state.samples_dir
            opened = app.state.stream.open_video(
                path, loop=loop, sample_root=sample_root, realtime_sync=realtime_sync
            )
            _clear_latest_result()
            _ensure_inference_worker()
            return opened
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể mở video: {exc}") from exc

    @app.post("/api/stream/camera")
    async def stream_camera(request: Request) -> dict[str, Any]:
        try:
            if app.state.engine.pipeline is None:
                raise ValueError("Hãy nạp cấu hình mô hình trước khi mở camera.")
            payload = await request.json()
            source = payload.get("source", payload.get("index", 0))
            opened = app.state.stream.open_camera(source)
            _clear_latest_result()
            _ensure_inference_worker()
            return opened
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể mở camera/RTSP: {exc}") from exc

    @app.post("/api/stream/control")
    async def stream_control(request: Request) -> dict[str, Any]:
        try:
            payload = await request.json()
            realtime_sync = payload.get("realtime_sync")
            if realtime_sync is not None and not isinstance(realtime_sync, bool):
                raise ValueError("realtime_sync phải là boolean")
            action = str(payload.get("action", "")).lower()
            if action == "step":
                state = app.state.stream.state()
                shown = app.state.displayed_frame_idx
                if (state["kind"] == "video" and shown is not None and state["current_frame_idx"] is not None
                        and shown < state["current_frame_idx"]):
                    app.state.stream.control("pause")
                    app.state.stream.control("seek", frame_idx=shown + 1)
            result = app.state.stream.control(
                payload.get("action", ""),
                loop=payload.get("loop"),
                frame_idx=payload.get("frame_idx"),
                realtime_sync=realtime_sync,
            )
            if action in {"restart", "seek", "stop"}:
                _clear_latest_result()
            return result
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Không thể điều khiển luồng: {exc}") from exc

    def _make_next_mjpeg_chunk(_initial_generation: int | None, boxes: bool = True) -> Callable[[], bytes | None]:
        last_sent = None
        playout = _MjpegPlayout()

        def _next_mjpeg_chunk() -> bytes | None:
            nonlocal last_sent
            packet = app.state.stream.read_display_packet()
            selection = app.state.engine.selection
            private = bool(selection and selection.mode in TRAFFIC_MODES and selection.blur_plates)
            stream = app.state.stream.state()
            scope = (app.state.pipeline_generation, stream["generation"])
            if playout.scope != scope or private:
                playout.reset(scope)
            output = None
            if packet is not None:
                frame, timestamp, decoupled, generation, source_idx = packet
                if scope[1] != generation:
                    return None
                if not decoupled:
                    playout.reset(scope)
                    with app.state.inference_lock:
                        if scope != (app.state.pipeline_generation, app.state.stream.state()["generation"]):
                            return None
                        _sync_pipeline_generation(generation)
                        app.state.pipeline_dirty = True
                        output = app.state.engine.process_frame(frame, timestamp, sync=True, render_annotated=False)
                        if scope != (app.state.pipeline_generation, app.state.stream.state()["generation"]):
                            return None
                        app.state.stream.mark_inferred()
                        _publish_inference_result(output, frame, scope, source_idx)
            buffered = bool(boxes and not private and ((packet and decoupled) or playout.frames))
            if buffered:
                now = time.monotonic()
                if packet:
                    # Playout runs behind the source by a bounded interval, independent
                    # of the worker. Frames skipped by AI keep their original pixels.
                    delay = min(1.5, max(.20, (app.state.last_infer_sec or .5) * 1.35 + .05))
                    playout.append(source_idx, frame, now + delay)
                with app.state.result_lock:
                    key, result = app.state.latest_frame_key, app.state.latest_frame_result
                if result is not None:
                    playout.annotate(key, result)
                if not packet and not (stream["playing"] or stream["eof"]):
                    return None
                due = playout.take_due(time.monotonic())
                if due is None:
                    return b"" if packet else None
                source_idx, data = due
            elif boxes or private or packet is None:
                # The worker keeps the original frame alive in annotated_bgr
                # (render_annotated=False). Never paint its boxes on a later frame.
                with app.state.result_lock:
                    key = app.state.latest_frame_key
                    output = app.state.latest_frame_result
                if key is None or key[:2] != scope or key == last_sent or output is None:
                    return b"" if packet is not None else None
                frame, source_idx = output.annotated_bgr, key[2]
            key = (*scope, source_idx)
            if last_sent and key[:2] == last_sent[:2] and source_idx <= last_sent[2]:
                return b"" if packet is not None else None
            if not buffered:
                display = _privacy_frame(frame, output, private)
                if boxes and output and (output.vehicles):
                    display = _annotate_stream_frame(display, output, private)
                data = _jpeg(display)
            if scope != (app.state.pipeline_generation, app.state.stream.state()["generation"]):
                return None
            if not private and selection and selection.mode in TRAFFIC_MODES and selection.blur_plates:
                return None
            last_sent = key
            app.state.displayed_frame_idx = source_idx
            header = (f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n"
                      f"X-Generation: {scope[1]}\r\nX-Frame-Id: {source_idx}\r\n\r\n")
            return header.encode("ascii") + data + b"\r\n"

        return _next_mjpeg_chunk

    app.state.make_next_mjpeg_chunk = _make_next_mjpeg_chunk

    @app.get("/api/stream/mjpeg")
    async def stream_mjpeg(request: Request, boxes: bool = True) -> StreamingResponse:
        with app.state.lock:
            app.state.mjpeg_token += 1
            token = app.state.mjpeg_token

        next_mjpeg_chunk = app.state.make_next_mjpeg_chunk(
            app.state.stream.state().get("generation"), boxes
        )

        async def mjpeg_frames() -> AsyncIterator[bytes]:
            while token == app.state.mjpeg_token:
                if await request.is_disconnected():
                    break
                if app.state.stream.state()["active"]:
                    try:
                        chunk = await asyncio.to_thread(next_mjpeg_chunk)
                    except Exception as exc:
                        error = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                        yield b"--frame\r\nContent-Type: application/json\r\n\r\n" + error + b"\r\n"
                        await asyncio.sleep(0.1)
                        continue
                    if token != app.state.mjpeg_token:
                        break
                    if chunk:
                        yield chunk
                    elif chunk is None:
                        await asyncio.sleep(0.01 if app.state.stream.state()["eof"] else 0.05)
                else:
                    await asyncio.sleep(0.2)

        return StreamingResponse(mjpeg_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/stream/latest")
    async def stream_latest() -> dict[str, Any]:
        return _stream_latest_payload()

    @app.get("/api/export/jsonl")
    async def export_jsonl() -> Response:
        with app.state.lock:
            rows = list(app.state.history)
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        return Response(
            text,
            media_type="application/x-ndjson",
            headers={"Content-Disposition": "attachment; filename=edge_alpr_results.jsonl"},
        )

    @app.get("/api/export/csv")
    async def export_csv() -> Response:
        with app.state.lock:
            rows = list(app.state.history)
        return Response(
            _history_csv(rows),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": "attachment; filename=edge_alpr_results.csv"},
        )

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
