"""Luồng thu khung hình (`queue_size = 1` cho nguồn trực tiếp; đọc mọi khung với video tệp) (§1.5, §4.2).

Hỗ trợ 5 loại nguồn:
  * Video file   : `.mp4`, `.avi`, `.mkv`, `.mov`, `.webm`
  * Ảnh đơn      : `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`
  * Webcam index  : chuỗi chỉ toàn số (``"0"``, ``"1"``)
  * RTSP / HTTP   : URL bắt đầu ``rtsp://`` hoặc ``http(s)://``
  * GStreamer      : chứa dấu ``!`` (pipeline element separator)
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Các phần mở rộng được nhận diện là ảnh đơn (§4.3)
_IMAGE_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Các phần mở rộng được nhận diện là video file
_VIDEO_EXTS: set[str] = {".mp4", ".avi", ".mkv", ".mov", ".webm"}

# Mã thoát CLI (§4.2)
EXIT_SOURCE_ERROR = 4


class SourceError(Exception):
    """Lỗi nguồn không mở được hoặc giải mã quá nhiều lần liên tiếp (mã thoát 4, §4.2)."""


@dataclass(slots=True)
class CapturedFrame:
    """Khung hình thu được kèm chỉ số và dấu thời gian chuẩn (§1.5)."""

    frame_idx: int
    timestamp_sec: float
    frame_bgr: np.ndarray


def _is_live_source(source: str) -> bool:
    """Nhận diện nguồn trực tiếp (webcam, RTSP, HTTP, GStreamer) — cần hàng đợi bỏ khung (§1.5)."""
    if source.isdigit():
        return True  # webcam index
    lower = source.lower()
    if lower.startswith(("rtsp://", "http://", "https://")):
        return True
    if "!" in source:
        return True  # GStreamer pipeline
    return False


def _is_single_image(source: str) -> bool:
    """Nhận diện chế độ ảnh đơn (.jpg/.png/...) (§4.3)."""
    _, ext = os.path.splitext(source)
    return ext.lower() in _IMAGE_EXTS


def _open_source(source: str) -> cv2.VideoCapture:
    """Mở nguồn video bằng OpenCV; trả ``VideoCapture`` đã kiểm tra.

    Raises ``SourceError`` nếu không mở được (mã thoát 4).
    """
    # Webcam index
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    # GStreamer pipeline
    elif "!" in source:
        cap = cv2.VideoCapture(source, cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise SourceError(f"Không mở được nguồn: {source}")
    return cap


# ---------------------------------------------------------------------------
# Luồng đọc nền cho nguồn trực tiếp
# ---------------------------------------------------------------------------

class _LiveReaderThread(threading.Thread):
    """Luồng đọc nền cho nguồn trực tiếp — hàng đợi ``queue_size = 1``, bỏ khung cũ nhất (§1.5)."""

    def __init__(self, cap: cv2.VideoCapture, q: queue.Queue[CapturedFrame | None]) -> None:
        super().__init__(daemon=True, name="capture-live")
        self._cap = cap
        self._q = q
        self._stop_event = threading.Event()
        self._frame_idx = 0
        self.dropped_frames = 0
        self.decode_errors_consecutive = 0
        self.max_decode_errors = 30

    def run(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self.decode_errors_consecutive += 1
                if self.decode_errors_consecutive >= self.max_decode_errors:
                    logger.error(
                        "decode_errors liên tiếp = %d >= max_decode_errors = %d, dừng thu khung",
                        self.decode_errors_consecutive,
                        self.max_decode_errors,
                    )
                    # Đẩy sentinel để vòng chính biết nguồn hết
                    self._q.put(None)
                    return
                continue

            self.decode_errors_consecutive = 0
            ts = time.monotonic()
            cf = CapturedFrame(frame_idx=self._frame_idx, timestamp_sec=ts, frame_bgr=frame)
            self._frame_idx += 1

            # Hàng đợi kích thước 1: bỏ khung cũ nhất khi đầy (§1.5)
            while True:
                try:
                    self._q.put_nowait(cf)
                    break
                except queue.Full:
                    try:
                        self._q.get_nowait()
                        self.dropped_frames += 1
                    except queue.Empty:
                        pass

        # Luồng bị yêu cầu dừng → gửi sentinel
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass

    def stop(self) -> None:
        self._stop_event.set()


# ---------------------------------------------------------------------------
# API công khai
# ---------------------------------------------------------------------------

class FrameCapture:
    """Trình đọc nguồn video/camera/ảnh với chính sách bỏ khung cũ ở nguồn trực tiếp (§1.5).

    Với **nguồn trực tiếp** (webcam, RTSP, HTTP, GStreamer):
        - Luồng nền liên tục đọc khung.
        - Hàng đợi ``queue_size = 1``, bỏ khung cũ nhất khi vòng chính chậm, tăng ``dropped_frames``.
        - Timestamp lấy ``time.monotonic()`` tại lúc thu khung.

    Với **nguồn file** (video):
        - Đọc tuần tự mọi khung, không bỏ.
        - Timestamp lấy ``frame_idx / fps_source``.

    Với **ảnh đơn** (``.jpg``/``.png``):
        - Đọc một lần, trả ``CapturedFrame`` duy nhất rồi ``None``.
    """

    def __init__(
        self,
        source: str,
        queue_size: int = 1,
        max_decode_errors: int = 30,
    ) -> None:
        self.source = source
        self.queue_size = max(1, queue_size)
        self.max_decode_errors = max_decode_errors
        self.dropped_frames: int = 0
        self.decode_errors: int = 0

        self._is_image = _is_single_image(source)
        self._is_live = _is_live_source(source)
        self._closed = False

        # Trạng thái nội bộ
        self._cap: cv2.VideoCapture | None = None
        self._reader_thread: _LiveReaderThread | None = None
        self._live_q: queue.Queue[CapturedFrame | None] | None = None
        self._file_frame_idx: int = 0
        self._file_fps: float = 30.0
        self._image_read: bool = False  # ảnh đơn chỉ đọc 1 lần
        self._source_error_raised: bool = False

        self._open()

    # --- Internal --------------------------------------------------------

    def _open(self) -> None:
        if self._is_image:
            # Ảnh đơn — đọc bằng imread, không dùng VideoCapture
            self._image_frame = cv2.imread(self.source, cv2.IMREAD_COLOR)
            if self._image_frame is None:
                raise SourceError(f"Không đọc được ảnh đơn: {self.source}")
            return

        self._cap = _open_source(self.source)

        if self._is_live:
            self._live_q = queue.Queue(maxsize=self.queue_size)
            self._reader_thread = _LiveReaderThread(self._cap, self._live_q)
            self._reader_thread.max_decode_errors = self.max_decode_errors
            self._reader_thread.start()
        else:
            fps = self._cap.get(cv2.CAP_PROP_FPS)
            self._file_fps = fps if fps > 0 else 30.0

    # --- Public API -------------------------------------------------------

    def is_single_image(self) -> bool:
        """Nhận diện chế độ ảnh đơn (.jpg/.png) (§4.3)."""
        return self._is_image

    def is_live(self) -> bool:
        """Nhận diện nguồn trực tiếp (§1.5)."""
        return self._is_live

    @property
    def fps_source(self) -> float:
        """Tốc độ khung danh nghĩa của nguồn."""
        if self._is_live or self._is_image:
            return 30.0
        return self._file_fps

    @property
    def frame_hw(self) -> tuple[int, int] | None:
        """``(H, W)`` của nguồn, ``None`` nếu chưa đọc được."""
        if self._is_image:
            if hasattr(self, "_image_frame") and self._image_frame is not None:
                return (self._image_frame.shape[0], self._image_frame.shape[1])
            return None
        if self._cap is not None and self._cap.isOpened():
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            if h > 0 and w > 0:
                return (h, w)
        return None

    def read(self) -> CapturedFrame | None:
        """Lấy khung hình kế tiếp hoặc ``None`` khi kết thúc nguồn (§1.5, §4.2).

        Raises ``SourceError`` khi ``decode_errors`` liên tiếp vượt ``max_decode_errors`` (mã 4).
        """
        if self._closed or self._source_error_raised:
            return None

        # --- Ảnh đơn ---
        if self._is_image:
            if self._image_read:
                return None
            self._image_read = True
            return CapturedFrame(
                frame_idx=0,
                timestamp_sec=0.0,
                frame_bgr=self._image_frame,
            )

        # --- Nguồn trực tiếp ---
        if self._is_live:
            assert self._live_q is not None
            assert self._reader_thread is not None
            cf = self._live_q.get()  # chặn chờ khung
            if cf is None:
                # Luồng nền đã kết thúc — kiểm tra lý do
                if self._reader_thread.decode_errors_consecutive >= self.max_decode_errors:
                    self._source_error_raised = True
                    raise SourceError(
                        f"Giải mã lỗi liên tiếp {self._reader_thread.decode_errors_consecutive} khung "
                        f">= max_decode_errors = {self.max_decode_errors} (mã thoát 4)"
                    )
                return None
            # Cập nhật bộ đếm tổng
            self.dropped_frames = self._reader_thread.dropped_frames
            self.decode_errors = self._reader_thread.decode_errors_consecutive
            return cf

        # --- Nguồn file ---
        assert self._cap is not None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self.decode_errors += 1
            if self.decode_errors >= self.max_decode_errors:
                self._source_error_raised = True
                raise SourceError(
                    f"Giải mã lỗi liên tiếp {self.decode_errors} khung "
                    f">= max_decode_errors = {self.max_decode_errors} (mã thoát 4)"
                )
            # File kết thúc bình thường
            return None

        self.decode_errors = 0
        ts = self._file_frame_idx / self._file_fps
        cf = CapturedFrame(
            frame_idx=self._file_frame_idx,
            timestamp_sec=ts,
            frame_bgr=frame,
        )
        self._file_frame_idx += 1
        return cf

    def close(self) -> None:
        """Đóng nguồn thu khung."""
        if self._closed:
            return
        self._closed = True
        if self._reader_thread is not None:
            self._reader_thread.stop()
            self._reader_thread.join(timeout=3.0)
            self._reader_thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> FrameCapture:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
