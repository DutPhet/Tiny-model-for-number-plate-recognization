"""Hợp đồng kiểu dữ liệu và hằng số cố định (Phụ lục A.1, §3.1A, §4.2, §5.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

# §3.1A: 4 lớp phương tiện theo đúng thứ tự chỉ số mô hình M1
VEHICLE_CLASSES: tuple[str, ...] = (
    "car",
    "motorcycle",
    "truck",
    "bus",
)
NO_PLATE_VEHICLE_CLASSES: tuple[str, ...] = ()

# §3.3: 2 lớp layout biển số theo đúng thứ tự chỉ số mô hình M2
PLATE_LAYOUTS: tuple[str, ...] = ("plate_1line", "plate_2line")

# §3.4A: Bộ ký tự M3 (31 ký tự có thứ tự; blank = chỉ số 0 -> 32 lớp)
PLATE_CHARSET: str = "0123456789ABCDEFGHKLMNPRSTUVXYZ"

# §4.2: Mã thoát chuẩn của CLI
EXIT_SUCCESS = 0
EXIT_BAD_ARGS = 2
EXIT_CONFIG_OR_CONTRACT_ERROR = 3
EXIT_SOURCE_ERROR = 4
EXIT_RUNTIME_INFERENCE_ERROR = 5

# §5.1: Khóa timing_ms cố định
MAIN_TIMING_KEYS: tuple[str, ...] = (
    "capture",
    "preprocess",
    "m1",
    "postprocess",
    "cmc",
    "tracker",
    "vote_apply",
    "render",
    "total",
)
WORKER_TIMING_KEYS: tuple[str, ...] = (
    "queue_wait",
    "m2",
    "unwrap",
    "m3",
    "worker_total",
)

PlateLayout = Literal["plate_1line", "plate_2line"]
RejectedReason = Literal[
    "no_plate",
    "center_outside_vehicle",
    "unsupported_format",
    "no_template",
    "province_unknown",
    "quality_gate",
    "dup_plate_box",
    "dup_locked_text",
]

# Tập hợp các lý do từ chối khiến tất cả trường biển phải là None (§5.1)
_NULL_PLATE_REASONS: frozenset[str] = frozenset({"no_plate", "center_outside_vehicle"})


def _to_jsonable(val: Any) -> Any:
    """Chuyển đổi đệ quy giá trị sang dạng JSON-serializable sạch.

    - numpy arrays -> list (nếu 1-D) hoặc None nếu trống
    - numpy scalars -> Python số nguyên/thực tương ứng
    - tuple -> list
    - None -> None
    """
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    if isinstance(val, (tuple, list)):
        return [_to_jsonable(v) for v in val]
    if isinstance(val, dict):
        return {k: _to_jsonable(v) for k, v in val.items()}
    return val


@dataclass(slots=True, init=False)
class LetterboxInfo:
    """Thông tin biến đổi letterbox để chiếu ngược tọa độ về ảnh gốc (§3.1B)."""

    scale: float
    pad_x: float
    pad_y: float
    orig_hw: tuple[int, int]
    target_hw: tuple[int, int]

    def __init__(
        self,
        scale: float,
        pad_x: float,
        pad_y: float,
        orig_hw: tuple[int, int] | None = None,
        target_hw: tuple[int, int] | None = None,
        *,
        src_hw: tuple[int, int] | None = None,
        dst_hw: tuple[int, int] | None = None,
    ) -> None:
        """Accept both the step-1 names and the original v3 aliases."""
        resolved_orig = orig_hw if orig_hw is not None else src_hw
        resolved_target = target_hw if target_hw is not None else dst_hw
        if resolved_orig is None or resolved_target is None:
            raise TypeError("orig_hw/target_hw are required")
        self.scale = float(scale)
        self.pad_x = float(pad_x)
        self.pad_y = float(pad_y)
        self.orig_hw = (int(resolved_orig[0]), int(resolved_orig[1]))
        self.target_hw = (int(resolved_target[0]), int(resolved_target[1]))

    @property
    def src_hw(self) -> tuple[int, int]:
        """Legacy alias for ``orig_hw``."""
        return self.orig_hw

    @property
    def dst_hw(self) -> tuple[int, int]:
        """Legacy alias for ``target_hw``."""
        return self.target_hw


@dataclass(slots=True, init=False)
class Detection:
    """Vehicle detection, accepting the step-1 and legacy v3 constructors."""

    box_xyxy: np.ndarray
    score: float
    cls_id: int
    y2_raw: float
    touched_bottom: bool

    def __init__(
        self,
        box_xyxy: np.ndarray | tuple[float, float, float, float],
        *args: Any,
        score: float | None = None,
        cls_id: int | None = None,
        y2_raw: float | None = None,
        touched_bottom: bool = False,
    ) -> None:
        """Support ``Detection(box, score, cls_id)`` and old five-field calls."""
        if len(args) == 2:
            if score is not None or cls_id is not None or y2_raw is not None:
                raise TypeError("Do not mix positional and keyword Detection fields")
            score, cls_id = float(args[0]), int(args[1])
        elif len(args) == 4:
            if score is not None or cls_id is not None or y2_raw is not None:
                raise TypeError("Do not mix positional and keyword Detection fields")
            y2_raw, score, cls_id, touched_bottom = (
                float(args[0]), float(args[1]), int(args[2]), bool(args[3])
            )
        elif args:
            raise TypeError("Detection accepts either 2 or 4 fields after box_xyxy")
        if score is None or cls_id is None:
            raise TypeError("score and cls_id are required")
        box = np.asarray(box_xyxy, dtype=np.float32)
        if box.shape != (4,):
            raise ValueError("box_xyxy phải có shape (4,)")
        self.box_xyxy = box
        self.score = float(score)
        self.cls_id = int(cls_id)
        self.y2_raw = float(box[3] if y2_raw is None else y2_raw)
        self.touched_bottom = bool(touched_bottom)


@dataclass(slots=True)
class PlateLockEvent:
    """Sự kiện khóa biển số cho một track (§3.4E, §5.1)."""

    track_id: int
    plate_text: str
    lock_ts: float
    lock_evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize sang dict JSON-serializable."""
        return {
            "track_id": self.track_id,
            "plate_text": self.plate_text,
            "lock_ts": self.lock_ts,
            "lock_evidence": _to_jsonable(self.lock_evidence),
        }


@dataclass(slots=True, init=False)
class RoiJob:
    """Reader worker job, including the step-1 task and frame metadata."""

    track_id: int
    ts: float
    s_prio: float
    tasks: set[str]
    roi_bgr: np.ndarray
    roi_origin: tuple[int, int]
    vehicle_box_xyxy: np.ndarray
    vehicle_y2_raw: float
    vehicle_class: str

    def __init__(
        self,
        track_id: int,
        ts: float,
        s_prio: float,
        *args: Any,
        tasks: set[str] | None = None,
        roi_bgr: np.ndarray | None = None,
        roi_origin: tuple[int, int] | None = None,
        vehicle_box_xyxy: np.ndarray | tuple[float, float, float, float] | None = None,
        vehicle_class: str = "",
        vehicle_y2_raw: float | None = None,
    ) -> None:
        """Accept the existing positional order or keyword worker-job fields."""
        if len(args) == 5:
            # Legacy positional order: roi, origin, vehicle box, y2, class.
            if any(value is not None for value in (roi_bgr, roi_origin, vehicle_box_xyxy, vehicle_y2_raw)):
                raise TypeError("Do not mix legacy positional and keyword RoiJob fields")
            roi_bgr, roi_origin, vehicle_box_xyxy, vehicle_y2_raw, vehicle_class = args
        elif args:
            raise TypeError("RoiJob expects five legacy fields after s_prio")
        if roi_bgr is None or roi_origin is None or vehicle_box_xyxy is None:
            raise TypeError("roi_bgr, roi_origin and vehicle_box_xyxy are required")
        box = np.asarray(vehicle_box_xyxy, dtype=np.float32)
        if box.shape != (4,):
            raise ValueError("vehicle_box_xyxy phải có shape (4,)")
        self.track_id = int(track_id)
        self.ts = float(ts)
        self.s_prio = float(s_prio)
        self.tasks = set(tasks or ())
        self.roi_bgr = np.asarray(roi_bgr)
        self.roi_origin = (int(roi_origin[0]), int(roi_origin[1]))
        self.vehicle_box_xyxy = box
        self.vehicle_y2_raw = float(box[3] if vehicle_y2_raw is None else vehicle_y2_raw)
        self.vehicle_class = str(vehicle_class)


@dataclass(slots=True)
class PlateObservation:
    """Kết quả M2 + M3 từ plate worker trả về vòng chính (§5.1).

    Quy ước None:
      - Khi ``rejected_reason in {"no_plate", "center_outside_vehicle"}``, các trường
        ``plate_box_xyxy``, ``plate_box_rel``, ``plate_det_conf``, ``plate_layout``,
        ``raw_text``, ``clean``, ``ocr_conf_mean``, ``ocr_conf_min``, ``sharpness``,
        ĐỀU phải là ``None``.
      - Khi các lý do từ chối khác, một số trường có thể có giá trị một phần.
    """

    track_id: int = 0
    ts: float = 0.0
    plate_box_xyxy: tuple[float, float, float, float] | np.ndarray | None = None
    plate_box_rel: tuple[float, float, float, float] | np.ndarray | None = None
    plate_det_conf: float | None = None
    plate_layout: PlateLayout | None = None
    raw_text: str | None = None
    clean: str | None = None
    clean_text: str | None = None
    ocr_conf_mean: float | None = None
    ocr_conf_min: float | None = None
    sharpness: float | None = None
    rejected_reason: RejectedReason | None = None
    timing_ms: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Kiểm tra bất biến: khi lý do từ chối là null-plate thì mọi trường biển = None (§5.1)."""
        if self.clean is None and self.clean_text is not None:
            self.clean = self.clean_text
        elif self.clean_text is None:
            self.clean_text = self.clean
        if self.rejected_reason in _NULL_PLATE_REASONS:
            null_fields = (
                "plate_box_xyxy",
                "plate_box_rel",
                "plate_det_conf",
                "plate_layout",
                "raw_text",
                "clean",
                "clean_text",
                "ocr_conf_mean",
                "ocr_conf_min",
                "sharpness",
            )
            for fname in null_fields:
                if getattr(self, fname) is not None:
                    raise ValueError(
                        f"PlateObservation.{fname} phải là None khi "
                        f"rejected_reason={self.rejected_reason!r} (§5.1)"
                    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize sang dict JSON-serializable."""
        return {
            "track_id": self.track_id,
            "ts": self.ts,
            "plate_box_xyxy": _to_jsonable(self.plate_box_xyxy),
            "plate_box_rel": _to_jsonable(self.plate_box_rel),
            "plate_det_conf": self.plate_det_conf,
            "plate_layout": self.plate_layout,
            "raw_text": self.raw_text,
            "clean": self.clean,
            "clean_text": self.clean_text,
            "ocr_conf_mean": self.ocr_conf_mean,
            "ocr_conf_min": self.ocr_conf_min,
            "sharpness": self.sharpness,
            "rejected_reason": self.rejected_reason,
            "timing_ms": dict(self.timing_ms),
        }


@dataclass(slots=True)
class TrackedPlateResult:
    """Trạng thái phương tiện & biển số ở từng khung hình (§5.1)."""

    track_id: int
    vehicle_box_xyxy: tuple[float, float, float, float]
    vehicle_y2_raw: float
    touched_bottom: bool
    is_coasting: bool
    time_since_update_sec: float
    vehicle_class: str
    class_conf: float
    class_raw: str
    plate_text: str | None
    plate_display: str | None
    is_locked: bool
    votes: int
    lock_evidence: dict[str, Any] | None
    plate_layout: PlateLayout | None
    unsupported_format: bool
    plate_box_xyxy: tuple[float, float, float, float] | None
    plate_box_is_estimated: bool
    plate_det_conf: float | None
    ocr_conf_mean: float | None
    ocr_conf_min: float | None
    sharpness: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize sang dict JSON-serializable."""
        return {
            "track_id": self.track_id,
            "vehicle_box_xyxy": _to_jsonable(self.vehicle_box_xyxy),
            "vehicle_y2_raw": self.vehicle_y2_raw,
            "touched_bottom": self.touched_bottom,
            "is_coasting": self.is_coasting,
            "time_since_update_sec": self.time_since_update_sec,
            "vehicle_class": self.vehicle_class,
            "class_conf": self.class_conf,
            "class_raw": self.class_raw,
            "plate_text": self.plate_text,
            "plate_display": self.plate_display,
            "is_locked": self.is_locked,
            "votes": self.votes,
            "lock_evidence": _to_jsonable(self.lock_evidence),
            "plate_layout": self.plate_layout,
            "unsupported_format": self.unsupported_format,
            "plate_box_xyxy": _to_jsonable(self.plate_box_xyxy),
            "plate_box_is_estimated": self.plate_box_is_estimated,
            "plate_det_conf": self.plate_det_conf,
            "ocr_conf_mean": self.ocr_conf_mean,
            "ocr_conf_min": self.ocr_conf_min,
            "sharpness": self.sharpness,
        }


@dataclass(slots=True)
class FrameAlprResult:
    """Bản ghi kết quả từng khung hình (xuất JSON Lines) (§5.1).

    Bộ đếm sự kiện hạ tầng:
      - ``dropped_frames``: Số khung bị bỏ qua do xử lý chậm.
      - ``cmc_fail_count``: Số lần CMC thất bại trong khung này.
      - ``same_track_replacements``: Số lần track cùng ID bị thay thế.
      - ``queue_evictions``: Số job bị đẩy ra khỏi hàng chờ do đầy.
      - ``queue_rejections``: Số job bị từ chối do priority thấp hơn job đang chờ.
      - ``worker_overruns`` (thuộc tính dẫn xuất §1.5): ``queue_evictions + queue_rejections``.
      - ``plate_obs_count``: Số quan sát biển trong khung này.

    Quy ước timing_ms (§5.1):
      - Khi ``plate_obs_count == 0`` → 5 khóa WORKER_TIMING_KEYS ĐỀU là ``None``.
      - Khi ``plate_obs_count >= 1`` → mỗi khóa worker = **giá trị lớn nhất** qua các quan sát.
    """

    frame_idx: int
    timestamp_sec: float
    vehicles: list[TrackedPlateResult] = field(default_factory=list)
    priority_track_ids: list[int] = field(default_factory=list)
    events: list[PlateLockEvent] = field(default_factory=list)
    single_shot: bool = False
    dropped_frames: int = 0
    cmc_fail_count: int = 0
    same_track_replacements: int = 0
    queue_evictions: int = 0
    queue_rejections: int = 0
    plate_obs_count: int = 0
    timing_ms: dict[str, float | None] = field(default_factory=dict)

    @property
    def worker_overruns(self) -> int:
        """Tổng sự kiện worker quá tải = queue_evictions + queue_rejections (§1.5)."""
        return self.queue_evictions + self.queue_rejections

    def to_dict(self) -> dict[str, Any]:
        """Serialize sang dict JSON-serializable (xuất JSON Lines §5.1)."""
        return {
            "frame_idx": self.frame_idx,
            "timestamp_sec": self.timestamp_sec,
            "vehicles": [v.to_dict() for v in self.vehicles],
            "priority_track_ids": list(self.priority_track_ids),
            "events": [e.to_dict() for e in self.events],
            "single_shot": self.single_shot,
            "dropped_frames": self.dropped_frames,
            "cmc_fail_count": self.cmc_fail_count,
            "same_track_replacements": self.same_track_replacements,
            "queue_evictions": self.queue_evictions,
            "queue_rejections": self.queue_rejections,
            "worker_overruns": self.worker_overruns,
            "plate_obs_count": self.plate_obs_count,
            "timing_ms": dict(self.timing_ms),
        }


@dataclass(slots=True)
class SecurityFaceBox:
    """Independent frame-level face track used for security-mode anonymization."""

    face_id: int
    face_box_xyxy: np.ndarray
    conf: float
    is_estimated: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize sang dict JSON-serializable."""
        return _to_jsonable({
            "face_id": self.face_id,
            "face_box_xyxy": self.face_box_xyxy,
            "conf": self.conf,
            "is_estimated": self.is_estimated,
        })


@dataclass(init=False)
class TrackResult:
    """Public traffic-mode per-vehicle result."""

    track_id: int
    in_zone: bool
    vehicle_box_xyxy: np.ndarray
    is_coasting: bool
    time_since_update_sec: float
    vehicle_class: str
    class_conf: float
    plate_expected: bool
    plate_text: str | None
    plate_display: str | None
    is_locked: bool
    votes: int
    vote_score: float
    plate_layout: str | None
    plate_box_xyxy: np.ndarray | None
    plate_box_is_estimated: bool

    def __init__(
        self,
        track_id: int,
        in_zone: bool,
        vehicle_box_xyxy: np.ndarray,
        is_coasting: bool,
        time_since_update_sec: float,
        vehicle_class: str,
        class_conf: float,
        plate_text: str | None,
        plate_display: str | None,
        is_locked: bool,
        votes: int,
        vote_score: float,
        plate_layout: str | None,
        plate_box_xyxy: np.ndarray | None,
        plate_box_is_estimated: bool,
        plate_expected: bool = True,
    ) -> None:
        self.track_id = int(track_id)
        self.in_zone = bool(in_zone)
        self.vehicle_box_xyxy = vehicle_box_xyxy
        self.is_coasting = bool(is_coasting)
        self.time_since_update_sec = float(time_since_update_sec)
        self.vehicle_class = str(vehicle_class)
        self.class_conf = float(class_conf)
        self.plate_text = plate_text
        self.plate_display = plate_display
        self.is_locked = bool(is_locked)
        self.votes = int(votes)
        self.vote_score = float(vote_score)
        self.plate_layout = plate_layout
        self.plate_box_xyxy = plate_box_xyxy
        self.plate_box_is_estimated = bool(plate_box_is_estimated)
        self.plate_expected = bool(plate_expected)

    def to_dict(self) -> dict[str, Any]:
        """Serialize đầy đủ kết quả track sang dict JSON-serializable."""
        return _to_jsonable({
            "track_id": self.track_id,
            "in_zone": self.in_zone,
            "vehicle_box_xyxy": self.vehicle_box_xyxy,
            "is_coasting": self.is_coasting,
            "time_since_update_sec": self.time_since_update_sec,
            "vehicle_class": self.vehicle_class,
            "class_conf": self.class_conf,
            "plate_expected": self.plate_expected,
            "plate_text": self.plate_text,
            "plate_display": self.plate_display,
            "is_locked": self.is_locked,
            "votes": self.votes,
            "vote_score": self.vote_score,
            "plate_layout": self.plate_layout,
            "plate_box_xyxy": self.plate_box_xyxy,
            "plate_box_is_estimated": self.plate_box_is_estimated,
        })


@dataclass(slots=True)
class ReadResult:
    """Result returned asynchronously by the reader worker."""

    track_id: int
    ts: float
    tasks_run: set[str]
    plate: PlateObservation | None


@dataclass(slots=True)
class FrameResult:
    """Top-level BTL result produced for a frame."""

    frame_idx: int
    timestamp_sec: float
    tracks: list[TrackResult]
    timing_ms: dict[str, float]
    mode: Literal["traffic", "security"] = "traffic"
    security_faces: list[SecurityFaceBox] = field(default_factory=list)
    fps: float = 0.0
    blur_faces_active: bool = False
    blur_plates_active: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize frame result and child contracts to JSON-serializable values."""
        return _to_jsonable({
            "mode": self.mode,
            "frame_idx": self.frame_idx,
            "timestamp_sec": self.timestamp_sec,
            "tracks": [track.to_dict() for track in self.tracks],
            "security_faces": [face.to_dict() for face in self.security_faces],
            "fps": self.fps,
            "blur_faces_active": self.blur_faces_active,
            "blur_plates_active": self.blur_plates_active,
            "timing_ms": self.timing_ms,
        })
