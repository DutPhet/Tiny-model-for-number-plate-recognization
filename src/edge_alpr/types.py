"""Hợp đồng kiểu dữ liệu và hằng số cố định (Phụ lục A.1, §3.1A, §4.2, §5.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

# §3.1A: 6 lớp phương tiện theo đúng thứ tự chỉ số mô hình M1
VEHICLE_CLASSES: tuple[str, ...] = (
    "motorcycle",
    "car",
    "van_pickup",
    "truck",
    "bus",
    "three_wheeler",
)

# §3.3: 2 lớp layout biển số theo đúng thứ tự chỉ số mô hình M2
PLATE_LAYOUTS: tuple[str, ...] = ("plate_1line", "plate_2line")

# §3.4A: Bộ ký tự M3 (31 ký tự có thứ tự; blank = chỉ số 0 -> 32 lớp)
PLATE_CHARSET: str = "0123456789ABCDEFGHKLMNPRSTUVXYZ"

# §3.3: Ánh xạ màu biển -> loại hình sử dụng (usage_category)
USAGE_CATEGORY_MAP: dict[str, str | None] = {
    "white": "DS",
    "yellow": "KD",
    "blue": "CQ",
    "red": "QD",
    "unknown": None,
}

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
PlateColor = Literal["white", "yellow", "blue", "red", "unknown"]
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


@dataclass(slots=True)
class LetterboxInfo:
    """Thông tin biến đổi letterbox để chiếu ngược tọa độ về ảnh gốc (§3.1B)."""

    scale: float
    pad_x: float
    pad_y: float
    src_hw: tuple[int, int]
    dst_hw: tuple[int, int]


@dataclass(slots=True)
class Detection:
    """Đầu ra M1 sau Guardrail (§3.1C)."""

    box_xyxy: tuple[float, float, float, float]
    y2_raw: float
    score: float
    cls_id: int
    touched_bottom: bool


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


@dataclass(slots=True)
class RoiJob:
    """Công việc gửi từ vòng chính tới plate worker (§1.5, §5.1)."""

    track_id: int
    ts: float
    s_prio: float
    roi_bgr: np.ndarray
    roi_origin: tuple[int, int]
    vehicle_box_xyxy: tuple[float, float, float, float]
    vehicle_y2_raw: float
    vehicle_class: str


@dataclass(slots=True)
class PlateObservation:
    """Kết quả M2 + M3 từ plate worker trả về vòng chính (§5.1).

    Quy ước None:
      - Khi ``rejected_reason in {"no_plate", "center_outside_vehicle"}``, các trường
        ``plate_box_xyxy``, ``plate_box_rel``, ``plate_det_conf``, ``plate_layout``,
        ``raw_text``, ``clean``, ``ocr_conf_mean``, ``ocr_conf_min``, ``sharpness``,
        ``plate_color`` ĐỀU phải là ``None``.
      - Khi các lý do từ chối khác, một số trường có thể có giá trị một phần.
    """

    track_id: int
    ts: float
    plate_box_xyxy: tuple[float, float, float, float] | None
    plate_box_rel: tuple[float, float, float, float] | None
    plate_det_conf: float | None
    plate_layout: PlateLayout | None
    raw_text: str | None
    clean: str | None
    ocr_conf_mean: float | None
    ocr_conf_min: float | None
    sharpness: float | None
    plate_color: PlateColor | None
    rejected_reason: RejectedReason | None
    timing_ms: dict[str, float]

    def __post_init__(self) -> None:
        """Kiểm tra bất biến: khi lý do từ chối là null-plate thì mọi trường biển = None (§5.1)."""
        if self.rejected_reason in _NULL_PLATE_REASONS:
            null_fields = (
                "plate_box_xyxy",
                "plate_box_rel",
                "plate_det_conf",
                "plate_layout",
                "raw_text",
                "clean",
                "ocr_conf_mean",
                "ocr_conf_min",
                "sharpness",
                "plate_color",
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
            "ocr_conf_mean": self.ocr_conf_mean,
            "ocr_conf_min": self.ocr_conf_min,
            "sharpness": self.sharpness,
            "plate_color": self.plate_color,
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
    plate_color: PlateColor
    usage_category: str | None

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
            "plate_color": self.plate_color,
            "usage_category": self.usage_category,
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
