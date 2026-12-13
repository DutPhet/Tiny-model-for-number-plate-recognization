"""Traffic cascade, full-frame plate scanning, traffic inference pipelines."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from pathlib import Path
from threading import Condition, Lock, Thread
import math
import time
from typing import Any

import numpy as np

from edge_alpr.config import FULLFRAME_DEFAULTS
from edge_alpr.detect.plate import PlateDetector, compute_plate_sharpness, crop_plate_from_roi
from edge_alpr.detect.vehicle import VehicleDetector
from edge_alpr.plate.ocr import OcrDecodeResult, PlateRecognizer
from edge_alpr.plate.rules import format_plate_display, normalize_plate_text, validate_vn_plate, validate_vn_plate_result
from edge_alpr.plate.voting import PlateVoteAggregator
from edge_alpr.model_paths import default_weight_path
from edge_alpr.tracking.dispatcher import BatchDispatcher
from edge_alpr.tracking.plate_tracker import FullFramePlateTracker, PlateSighting
from edge_alpr.tracking.tracker import VehicleTracker
from edge_alpr.types import (
    Detection, FrameResult, PlateObservation, ReadResult, RoiJob,
    TrackResult, PLATE_LAYOUTS,
)
from edge_alpr.zones import (
    extract_vehicle_roi, filter_vehicle_geometry,
    is_in_capture_zone, is_in_ignore_zones,
)


def apply_vehicle_guards(
    detections: Sequence[Detection],
    frame_hw: tuple[int, int],
    guard_cfg: Mapping[str, Any],
    ignore_polygons: list[list[list[float]]],
) -> list[Detection]:
    """Filter ignore zones and implausible M1 geometry."""
    kept: list[Detection] = []
    for detection in detections:
        box = np.asarray(detection.box_xyxy, dtype=np.float32)
        if is_in_ignore_zones(box, ignore_polygons, frame_hw):
            continue
        boxes, _, _ = filter_vehicle_geometry(
            box.reshape(1, 4), np.asarray([detection.score], dtype=np.float32),
            np.asarray([detection.cls_id], dtype=np.int64), frame_hw, guard_cfg,
        )
        if len(boxes):
            kept.append(detection)
    return kept


def _section(cfg: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = cfg.get(key, {})
    return dict(value) if isinstance(value, Mapping) else {}


def _provider_from_backend(model: Any, fallback: str) -> str:
    backend = getattr(model, "backend", None)
    providers: Any = getattr(backend, "providers", ()) if backend is not None else ()
    if callable(providers):
        providers = providers()
    if providers is None and backend is not None and getattr(backend, "session", None) is not None:
        session = backend.session
        providers = session.get_providers() if hasattr(session, "get_providers") else ()
    names = {str(name).lower() for name in providers} if isinstance(providers, Sequence) and not isinstance(providers, (str, bytes)) else set()
    if any("cudaexecutionprovider" in name for name in names):
        return "cuda"
    if any("cpuexecutionprovider" in name for name in names):
        return "cpu"
    return str(fallback or "auto")


def _box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    a, b = np.asarray(box_a, dtype=np.float64), np.asarray(box_b, dtype=np.float64)
    wh = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0.0)
    inter = float(wh[0] * wh[1])
    area_a = float(np.prod(np.maximum(a[2:] - a[:2], 0.0)))
    area_b = float(np.prod(np.maximum(b[2:] - b[:2], 0.0)))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class AsyncReaderWorker:
    """Batched M2/M3 reader with per-track latest-wins pending jobs."""

    def __init__(
        self, cfg: Mapping[str, Any], plate_detector: Any, plate_recognizer: Any,
        *, max_plate_batch: int | None = None, start: bool = False,
    ) -> None:
        self.cfg = cfg
        self.plate_detector = plate_detector
        self.plate_recognizer = plate_recognizer
        dispatch_cfg = _section(cfg, "dispatcher")
        self.max_plate_batch = int(max_plate_batch if max_plate_batch is not None else dispatch_cfg.get("max_plate_batch", 4) or 4)
        if not 1 <= self.max_plate_batch <= 16:
            raise ValueError("Batch budget phải thuộc [1, 16]")
        self.pending_jobs: dict[int, RoiJob] = {}
        self.completed_results: deque[ReadResult] = deque()
        self.cancelled_tracks: set[int] = set()
        self._running_ids: set[int] = set()
        self._error: BaseException | None = None
        self._stopping = False
        self._lock = Lock()
        self._condition = Condition(self._lock)
        self._thread: Thread | None = None
        self._started = False
        if start:
            self.start()

    def start(self) -> None:
        """Start the reader thread lazily when video async processing begins."""
        with self._condition:
            if self._started:
                return
            if self._stopping:
                raise RuntimeError("Reader worker đã shutdown")
            self._started = True
            self._thread = Thread(target=self._worker_loop, name="edge-alpr-reader", daemon=True)
            self._thread.start()

    def _trim_pending_locked(self) -> None:
        plate = sorted(self.pending_jobs.values(), key=lambda j: (-float(j.s_prio), int(j.track_id)))
        plate_keep = {int(j.track_id) for j in plate[:self.max_plate_batch]}
        for tid, job in list(self.pending_jobs.items()):
            job.tasks = {"plate"} if "plate" in job.tasks and tid in plate_keep else set()
            if not job.tasks:
                del self.pending_jobs[tid]

    def submit(self, jobs: Sequence[RoiJob]) -> None:
        """Queue jobs, merging same-track tasks and retaining newest metadata."""
        if not jobs:
            return
        with self._condition:
            if self._stopping:
                raise RuntimeError("Reader worker đã shutdown")
            for new in jobs:
                tid = int(new.track_id)
                self.cancelled_tracks.discard(tid)
                old = self.pending_jobs.get(tid)
                if old is None:
                    self.pending_jobs[tid] = new
                else:
                    self.pending_jobs[tid] = RoiJob(
                        track_id=tid, ts=new.ts, s_prio=new.s_prio,
                        tasks=set(old.tasks) | set(new.tasks), roi_bgr=new.roi_bgr,
                        roi_origin=new.roi_origin, vehicle_box_xyxy=new.vehicle_box_xyxy,
                        vehicle_y2_raw=new.vehicle_y2_raw, vehicle_class=new.vehicle_class,
                    )
            self._trim_pending_locked()
            self._condition.notify_all()

    def pop_results(self) -> list[ReadResult]:
        """Return results and propagate any background inference error."""
        with self._condition:
            if self._error is not None:
                error, self._error = self._error, None
                raise RuntimeError("Reader worker gặp lỗi suy luận") from error
            result = list(self.completed_results)
            self.completed_results.clear()
            return result

    def running_ids(self) -> set[int]:
        """Snapshot IDs currently running in the worker."""
        with self._condition:
            return set(self._running_ids)

    def remove_track(self, track_id: int) -> None:
        """Drop pending/completed work and suppress a result already in flight."""
        tid = int(track_id)
        with self._condition:
            self.pending_jobs.pop(tid, None)
            self.completed_results = deque(r for r in self.completed_results if r.track_id != tid)
            if tid in self._running_ids:
                self.cancelled_tracks.add(tid)
            else:
                self.cancelled_tracks.discard(tid)
            self._condition.notify_all()

    def _take_batch_locked(self) -> list[RoiJob]:
        batch = sorted(self.pending_jobs.values(), key=lambda j: (-float(j.s_prio), int(j.track_id)))
        self.pending_jobs.clear()
        return batch

    def _worker_loop(self) -> None:
        while True:
            with self._condition:
                while not self.pending_jobs and not self._stopping:
                    self._condition.wait()
                if self._stopping and not self.pending_jobs:
                    return
                batch = self._take_batch_locked()
                self._running_ids.update(int(j.track_id) for j in batch)
            self._execute_batch(batch)

    def _execute_batch(self, jobs: list[RoiJob]) -> None:
        try:
            results = self._infer_batch(jobs)
        except BaseException as exc:
            with self._condition:
                self._error = exc
                self._running_ids.difference_update(int(j.track_id) for j in jobs)
                self.cancelled_tracks.difference_update(int(j.track_id) for j in jobs)
                self._condition.notify_all()
            return
        with self._condition:
            for result in results:
                if result.track_id not in self.cancelled_tracks:
                    self.completed_results.append(result)
            self._running_ids.difference_update(int(j.track_id) for j in jobs)
            self.cancelled_tracks.difference_update(int(j.track_id) for j in jobs)
            self._condition.notify_all()

    def flush(self, timeout_sec: float = 2.0) -> None:
        """Wait for all queued and in-flight work to finish."""
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        if not self._started:
            while True:
                with self._condition:
                    batch = self._take_batch_locked()
                    if batch:
                        self._running_ids.update(int(j.track_id) for j in batch)
                if not batch:
                    with self._condition:
                        if self._error is not None:
                            error, self._error = self._error, None
                            raise RuntimeError("Reader worker gặp lỗi suy luận") from error
                    return
                self._execute_batch(batch)
                if time.monotonic() >= deadline:
                    raise TimeoutError("Reader worker flush quá thời hạn")
        with self._condition:
            while self.pending_jobs or self._running_ids:
                if self._error is not None:
                    error, self._error = self._error, None
                    raise RuntimeError("Reader worker gặp lỗi suy luận") from error
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError("Reader worker flush quá thời hạn")
                self._condition.wait(remaining)
            if self._error is not None:
                error, self._error = self._error, None
                raise RuntimeError("Reader worker gặp lỗi suy luận") from error

    def shutdown(self) -> None:
        """Drain work and stop the daemon thread if it was started."""
        if not self._started:
            self.flush()
            self._stopping = True
            return
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                raise TimeoutError("Reader worker không dừng được trong 2 giây")

    def infer_jobs(self, jobs: Sequence[RoiJob]) -> list[ReadResult]:
        """Infer synchronously without using queue or thread state."""
        return self._infer_batch(list(jobs))

    def _infer_batch(self, jobs: list[RoiJob]) -> list[ReadResult]:
        if not jobs:
            return []
        from edge_alpr.backend import to_relative_box

        output: dict[int, dict[str, Any]] = {
            int(job.track_id): {
                "track_id": int(job.track_id), "ts": float(job.ts),
                "tasks_run": set(job.tasks), "plate": None,
            }
            for job in jobs
        }

        plate_jobs = [job for job in jobs if "plate" in job.tasks]
        if plate_jobs:
            detections_by_roi = self.plate_detector.detect_batch([job.roi_bgr for job in plate_jobs])
            if len(detections_by_roi) != len(plate_jobs):
                raise ValueError("M2 output batch không khớp số ROI")
            m2 = _section(self.cfg, "m2")
            crop_pad = float(m2.get("crop_pad_ratio", 0.08))
            min_h, min_w = int(m2.get("min_crop_h_px", 8)), int(m2.get("min_crop_w_px", 16))
            sharp_h = int(m2.get("sharpness_norm_h", 48))
            ocr_inputs: list[tuple[np.ndarray, str]] = []
            ocr_jobs: list[tuple[RoiJob, Detection, np.ndarray, np.ndarray, float]] = []

            for job, candidates in zip(plate_jobs, detections_by_roi):
                tid, ts = int(job.track_id), float(job.ts)
                if not candidates:
                    output[tid]["plate"] = PlateObservation(
                        track_id=tid, ts=ts, rejected_reason="no_plate"
                    )
                    continue
                ox, oy = job.roi_origin
                offset = np.asarray([ox, oy, ox, oy], dtype=np.float32)
                vehicle_box = np.asarray(job.vehicle_box_xyxy, dtype=np.float32)
                for detection in sorted(candidates, key=lambda item: -item.score):
                    local_box = np.asarray(detection.box_xyxy, dtype=np.float32)
                    global_box = local_box + offset
                    center = (global_box[:2] + global_box[2:]) * 0.5
                    if np.all(center >= vehicle_box[:2]) and np.all(center <= vehicle_box[2:]):
                        break
                else:
                    output[tid]["plate"] = PlateObservation(
                        track_id=tid, ts=ts, rejected_reason="center_outside_vehicle"
                    )
                    continue

                ref_box = vehicle_box.copy()
                ref_box[3] = float(job.vehicle_y2_raw)
                relative = to_relative_box(global_box, ref_box)
                layout_id = int(detection.cls_id)
                layout = PLATE_LAYOUTS[layout_id] if 0 <= layout_id < len(PLATE_LAYOUTS) else None
                common = {
                    "track_id": tid, "ts": ts, "plate_box_xyxy": global_box,
                    "plate_box_rel": relative, "plate_det_conf": float(detection.score),
                    "plate_layout": layout,
                }
                if layout is None:
                    output[tid]["plate"] = PlateObservation(**common, rejected_reason="quality_gate")
                    continue
                crop = crop_plate_from_roi(job.roi_bgr, local_box, crop_pad)
                sharpness = compute_plate_sharpness(
                    crop, target_height=sharp_h, min_height=min_h, min_width=min_w
                )
                if crop.size == 0 or crop.shape[0] < min_h or crop.shape[1] < min_w:
                    output[tid]["plate"] = PlateObservation(
                        **common, sharpness=float(sharpness or 0.0), rejected_reason="quality_gate"
                    )
                    continue
                ocr_inputs.append((crop, layout))
                ocr_jobs.append((job, detection, global_box, relative, float(sharpness or 0.0)))

            if ocr_inputs:
                decoded = self.plate_recognizer.recognize_batch(ocr_inputs)
                if len(decoded) != len(ocr_inputs):
                    raise ValueError("M3 output batch không khớp số crop biển")
                rules = _section(self.cfg, "plate_rules")
                short_items: list[tuple[PlateObservation, np.ndarray, str]] = []
                read_rows = getattr(self.plate_recognizer, "read_two_line_rows", None)
                confirm_rows = getattr(self.plate_recognizer, "confirm_short_motorcycle_rows", None)
                check_short = (
                    (callable(read_rows) or callable(confirm_rows))
                    and bool(_section(self.cfg, "voting").get("verify_short_motorcycle_rows", True))
                )
                for context, (crop, layout), value in zip(ocr_jobs, ocr_inputs, decoded):
                    job, detection, global_box, relative, sharpness = context
                    if isinstance(value, OcrDecodeResult) or hasattr(value, "raw_text"):
                        raw = str(value.raw_text)
                        clean = str(value.clean_text)
                        conf_mean, conf_min = float(value.conf_mean), float(value.conf_min)
                    else:
                        raw, conf_mean, conf_min = value
                        raw = str(raw)
                        clean = normalize_plate_text(raw)
                    validation = validate_vn_plate(clean, rules, job.vehicle_class)
                    reason = None
                    if hasattr(validation, "valid") and not validation.valid:
                        reason = validation.rejected_reason or "no_template"
                    elif isinstance(validation, str):
                        reason = validation
                    observation = PlateObservation(
                        track_id=int(job.track_id), ts=float(job.ts),
                        plate_box_xyxy=global_box, plate_box_rel=relative,
                        plate_det_conf=float(detection.score),
                        plate_layout=PLATE_LAYOUTS[int(detection.cls_id)],
                        raw_text=raw, clean_text=clean,
                        ocr_conf_mean=float(conf_mean), ocr_conf_min=float(conf_min),
                        sharpness=sharpness, rejected_reason=reason,
                    )
                    output[int(job.track_id)]["plate"] = observation
                    is_short_2line = (
                        layout == "plate_2line"
                        and (
                            (job.vehicle_class == "motorcycle" and len(clean) <= 8)
                            or (job.vehicle_class == "car" and len(clean) <= 7)
                        )
                    )
                    if check_short and not reason and is_short_2line:
                        short_items.append((observation, crop, job.vehicle_class))

                if short_items:
                    crops = [item[1] for item in short_items]
                    if callable(read_rows):
                        row_pairs = read_rows(crops)
                        for (obs, _, v_cls), (top, bottom) in zip(short_items, row_pairs, strict=True):
                            if not (bottom.clean_text.isdigit() and len(bottom.clean_text) in (4, 5)):
                                obs.rejected_reason = "quality_gate"
                                continue
                            merged = top.clean_text + bottom.clean_text
                            if merged == obs.clean_text:
                                continue
                            recheck = validate_vn_plate(merged, rules, v_cls)
                            recheck_ok = (
                                recheck.valid if hasattr(recheck, "valid") else not isinstance(recheck, str)
                            )
                            if recheck_ok and len(merged) > len(obs.clean_text):
                                obs.raw_text = top.raw_text + bottom.raw_text
                                obs.clean_text = merged
                                obs.ocr_conf_mean = float(0.5 * (top.conf_mean + bottom.conf_mean))
                                obs.ocr_conf_min = float(min(top.conf_min, bottom.conf_min))
                            else:
                                obs.rejected_reason = "quality_gate"
                    elif callable(confirm_rows):
                        matches = confirm_rows(crops, [item[0].clean_text for item in short_items])
                        for (obs, _, _), matches_rows in zip(short_items, matches, strict=True):
                            if not matches_rows:
                                obs.rejected_reason = "quality_gate"

        return [ReadResult(**output[int(job.track_id)]) for job in jobs]


class _TrafficModels:
    """Model selection and lifetime shared by the two traffic pipelines."""

    uses_vehicle_detector = True

    def __init__(
        self, cfg: Mapping[str, Any], rules_cfg: Mapping[str, Any], *,
        vehicle_detector: Any | None = None, plate_detector: Any | None = None,
        plate_recognizer: Any | None = None,
        weights_dir: str | Path = "weights",
        m1_model_path: str | Path | None = None,
        m3_model_path: str | Path | None = None,
    ) -> None:
        self.cfg = deepcopy(dict(cfg))
        configured_m1_path = m1_model_path or _section(self.cfg, "m1").get("model_path")
        m1_arch = str(_section(self.cfg, "m1").get("arch", "auto"))
        if self.uses_vehicle_detector and vehicle_detector is None and m1_arch == "auto" and configured_m1_path:
            from edge_alpr.backend import ModelMeta

            sidecar = Path(configured_m1_path).with_suffix(".meta.json")
            if sidecar.is_file():
                m1_arch = ModelMeta.from_path(sidecar).arch
        if m1_arch == "dfine":
            from edge_alpr.model_paths import apply_dfine_runtime_overrides

            apply_dfine_runtime_overrides(
                self.cfg,
                score_floor=float(_section(self.cfg, "m1").get("score_floor", 0.35)),
            )
        self.rules_cfg = dict(rules_cfg)
        self.cfg["plate_rules"] = deepcopy(self.rules_cfg)
        weights = Path(weights_dir)
        if self.uses_vehicle_detector and vehicle_detector is None:
            resolved_m1_path = (
                Path(configured_m1_path) if configured_m1_path
                else default_weight_path(weights, "m1", "dfine" if m1_arch == "dfine" else "yolo")
            )
            # ByteTrack needs the low-score band for associating confirmed IDs.
            # Admission of a new ID is gated separately by the user's M1 threshold.
            m1_config = _section(self.cfg, "m1")
            floor = float(m1_config.get("score_floor", 0.25))
            low = float(m1_config.get(
                "track_floor", _section(self.cfg, "tracker").get("low_thresh", floor)
            ))
            detector_cfg = {
                **self.cfg,
                "m1": {**m1_config, "score_floor": min(low, floor), "track_floor": low},
            }
            vehicle_detector = VehicleDetector(detector_cfg, resolved_m1_path)
        if plate_detector is None:
            plate_detector = PlateDetector(
                self.cfg, default_weight_path(weights, "m2", "yolo")
            )
        if plate_recognizer is None:
            configured_m3_path = m3_model_path or _section(self.cfg, "m3").get("model_path")
            m3_arch = str(_section(self.cfg, "m3").get("arch", "auto"))
            resolved_m3_path = (
                Path(configured_m3_path) if configured_m3_path
                else default_weight_path(weights, "m3", m3_arch)
            )
            plate_recognizer = PlateRecognizer(self.cfg, resolved_m3_path)
        self.vehicle_detector = vehicle_detector if self.uses_vehicle_detector else None
        self.plate_detector = plate_detector
        self.plate_recognizer = plate_recognizer

    def _close_models(self) -> None:
        for model in (self.vehicle_detector, self.plate_detector, self.plate_recognizer):
            close = getattr(getattr(model, "backend", None), "close", None)
            if callable(close):
                close()


class TrafficPipeline(_TrafficModels):
    """M1 vehicle tracking plus asynchronous M2/M3 reader work."""

    def __init__(
        self, cfg: Mapping[str, Any], rules_cfg: Mapping[str, Any], *,
        vehicle_detector: Any | None = None, plate_detector: Any | None = None,
        plate_recognizer: Any | None = None,
        weights_dir: str | Path = "weights", enable_worker: bool = True,
        m1_model_path: str | Path | None = None, m3_model_path: str | Path | None = None,
    ) -> None:
        super().__init__(cfg, rules_cfg, vehicle_detector=vehicle_detector, plate_detector=plate_detector,
                         plate_recognizer=plate_recognizer, weights_dir=weights_dir,
                         m1_model_path=m1_model_path, m3_model_path=m3_model_path)
        self.voter = PlateVoteAggregator(_section(self.cfg, "voting"), self.rules_cfg)
        provider = _provider_from_backend(
            self.plate_detector, str(_section(self.cfg, "runtime").get("provider", "auto"))
        )
        self.dispatcher = BatchDispatcher(self.cfg, provider=provider)
        self.worker = AsyncReaderWorker(
            self.cfg, self.plate_detector, self.plate_recognizer,
            max_plate_batch=self.dispatcher.max_plate_batch,
        )
        self.enable_worker = bool(enable_worker)
        tracker_cfg = _section(self.cfg, "tracker")
        m1_cfg = _section(self.cfg, "m1")
        if m1_cfg.get("track_floor") is not None:
            tracker_cfg["low_thresh"] = float(m1_cfg["track_floor"])
        if isinstance(m1_cfg.get("per_class_high_thresh"), Mapping):
            tracker_cfg["per_class_high_thresh"] = dict(m1_cfg["per_class_high_thresh"])
        if isinstance(m1_cfg.get("per_class_track_floor"), Mapping):
            tracker_cfg["per_class_track_floor"] = dict(m1_cfg["per_class_track_floor"])
        tracker_cfg["high_thresh"] = max(
            float(m1_cfg.get("score_floor", tracker_cfg.get("high_thresh", 0.50))),
            float(tracker_cfg.get("high_thresh", 0.50)),
        )
        self.tracker = VehicleTracker(
            tracker_cfg, on_track_removed=self._on_track_removed,
            cfg_runtime=_section(self.cfg, "runtime"),
            cfg_stabilizer=_section(self.cfg, "stabilizer"),
        )
        self._plate_boxes: dict[int, tuple[np.ndarray, float]] = {}
        # One independent re-read of the leading candidate on fresh pixels.
        self._reread_boxes: dict[int, tuple[np.ndarray, float]] = {}
        self._last_request: dict[int, float] = {}
        self._frame_idx = 0
        self._last_ts: float | None = None
        self._fps_ema = 0.0
        self._shutdown = False

    def _on_track_removed(self, track_id: int) -> None:
        self.worker.remove_track(track_id)
        self.dispatcher.on_track_removed(track_id)
        self.voter.on_track_removed(track_id)
        self._plate_boxes.pop(int(track_id), None)
        self._last_request.pop(int(track_id), None)
        self._reread_boxes.pop(int(track_id), None)

    def _apply_read_results(
        self,
        results: Sequence[ReadResult],
        active_ids: set[int],
    ) -> None:
        plate_results = [
            (result, result.plate) for result in results
            if result.track_id in active_ids and result.plate is not None
            and "plate" in result.tasks_run
        ]
        winners: list[tuple[float, np.ndarray]] = []
        for result, observation in sorted(
            plate_results,
            key=lambda pair: (-float(pair[1].plate_det_conf or 0.0), int(pair[0].track_id)),
        ):
            if observation.plate_box_xyxy is None:
                continue
            box = np.asarray(observation.plate_box_xyxy, dtype=np.float32)
            if any(result.ts == ts and _box_iou(box, previous) >= 0.50 for ts, previous in winners):
                observation.rejected_reason = "dup_plate_box"
            else:
                winners.append((result.ts, box))

        for result in results:
            tid = int(result.track_id)
            if tid not in active_ids:
                continue
            obs = result.plate
            if obs is not None and "plate" in result.tasks_run:
                if obs.plate_box_xyxy is None or obs.rejected_reason == "dup_plate_box":
                    self._plate_boxes.pop(tid, None)
                if obs.plate_box_xyxy is not None and obs.plate_box_rel is not None and obs.rejected_reason != "dup_plate_box":
                    self._plate_boxes[tid] = (
                        np.asarray(obs.plate_box_rel, dtype=np.float32).copy(), float(result.ts)
                    )
                track_data = self.tracker.tracks.get(tid, {})
                vehicle_class = str(track_data.get("vehicle_class", ""))
                plate_expected = self.dispatcher.is_plate_expected(vehicle_class) and bool(
                    track_data.get("plate_expected", True)
                )
                if plate_expected:
                    status = self.voter.update(tid, obs, float(result.ts), vehicle_class)
                    if (vehicle_class == "motorcycle" and status.accepted and not status.is_locked
                            and obs.plate_box_rel is not None):
                        self._reread_boxes[tid] = (np.asarray(obs.plate_box_rel).copy(), float(result.ts))
                    # An associated plate with an uncertain reading still merits
                    # another OCR sample after the normal independent-vote gap.
                    located = obs.plate_box_xyxy is not None and obs.rejected_reason != "dup_plate_box"
                    if status.accepted or (located and status.rejected_reason != "dup_locked_text"):
                        self.dispatcher.record_plate_hit(tid)
                    else:
                        self.dispatcher.record_plate_miss(tid, float(result.ts))

    def _make_tracks(
        self, tracks: Sequence[Mapping[str, Any]], frame_hw: tuple[int, int],
        timestamp: float, *, single_shot: bool = False,
    ) -> list[TrackResult]:
        from edge_alpr.backend import from_relative_box

        display_cfg = _section(self.cfg, "display")
        out: list[TrackResult] = []
        for item in tracks:
            if item.get("is_coasting", False):
                continue
            tid, name = int(item["track_id"]), str(item["vehicle_class"])
            expected = self.dispatcher.is_plate_expected(name) and bool(item.get("plate_expected", True))
            status = self.voter.get_state(tid)
            text = status.plate_text if expected else None
            display = format_plate_display(
                text, name, self.rules_cfg.get("moto_old_display_classes", ("motorcycle",))
            ) if text else None
            vehicle_box = np.asarray(item["vehicle_box_xyxy"], dtype=np.float32)
            plate_box = None
            cached = self._plate_boxes.get(tid)
            if cached is not None and timestamp - cached[1] <= float(display_cfg.get("box_ttl_sec", 0.5)):
                ref_box = vehicle_box.copy()
                ref_box[3] = float(item.get("vehicle_y2_raw", vehicle_box[3]))
                plate_box = from_relative_box(cached[0], ref_box, frame_hw)
            out.append(TrackResult(
                track_id=tid,
                in_zone=is_in_capture_zone(
                    vehicle_box, _section(self.cfg, "camera").get("capture_polygon", []), frame_hw
                ),
                vehicle_box_xyxy=vehicle_box,
                is_coasting=bool(item.get("is_coasting", False)),
                time_since_update_sec=float(item.get("time_since_update_sec", 0.0)),
                vehicle_class=name, class_conf=float(item.get("class_conf", 0.0)),
                plate_expected=expected, plate_text=text, plate_display=display,
                raw_text=status.raw_text if expected else None,
                is_locked=bool(status.is_locked and expected),
                votes=int(status.votes if expected else 0),
                vote_score=float(status.vote_score if expected else 0.0),
                plate_layout=status.plate_layout if expected else None,
                plate_box_xyxy=plate_box, plate_box_is_estimated=False,
                provisional_ready=bool(status.provisional_ready and expected),
                provisional_score=float(status.provisional_score if expected else 0.0),
            ))
        return out

    def process_frame(
        self, frame_bgr: np.ndarray, ts: float | None = None, *, sync: bool = False,
    ) -> FrameResult:
        """Process one video frame, using the reader thread unless sync=True."""
        if self._shutdown:
            raise RuntimeError("TrafficPipeline đã shutdown")
        frame = np.asarray(frame_bgr)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] < 1 or frame.shape[1] < 1:
            raise ValueError("frame_bgr phải có shape (H, W, 3) và kích thước dương")
        timestamp = float(time.monotonic() if ts is None else ts)
        if not math.isfinite(timestamp):
            raise ValueError("ts phải hữu hạn")
        started = time.perf_counter()
        frame_hw = (int(frame.shape[0]), int(frame.shape[1]))
        dt = 1.0 / 30.0 if self._last_ts is None else float(np.clip(timestamp - self._last_ts, 0.001, 0.5))
        self._frame_idx += 1

        m1_start = time.perf_counter()
        detections = self.vehicle_detector.detect(frame)
        if getattr(self.vehicle_detector, "_legacy_api", False):
            detections = apply_vehicle_guards(
                detections, frame_hw, _section(self.cfg, "guard"),
                _section(self.cfg, "camera").get("ignore_polygons", []),
            )
        m1_ms = (time.perf_counter() - m1_start) * 1000.0
        tracker_start = time.perf_counter()
        frame_tracks = self.tracker.step(detections, dt, timestamp, frame_hw)
        tracker_ms = (time.perf_counter() - tracker_start) * 1000.0
        active_ids = set(self.tracker.tracks)

        self._apply_read_results(self.worker.pop_results(), active_ids)
        retry_gap = float(_section(self.cfg, "voting").get("vote_min_gap_sec", 0.10))
        throttled = {tid for tid, last in self._last_request.items() if 0 <= timestamp - last < retry_gap}
        decisions = self.dispatcher.select_jobs(
            frame_tracks,
            locked_tracks=self.voter.locked_ids,
            in_flight_track_ids=self.worker.running_ids() | throttled,
            now_ts=timestamp, frame_hw=frame_hw,
            capture_polygon=_section(self.cfg, "camera").get("capture_polygon", []),
            view_mode=str(_section(self.cfg, "camera").get("view_mode", "both")),
        )
        by_id = {int(track["track_id"]): track for track in frame_tracks}
        jobs: list[RoiJob] = []
        roi_pad = float(_section(self.cfg, "roi").get("pad_ratio", 0.08))
        plate_ttl = float(_section(self.cfg, "display").get("box_ttl_sec", 0.5))
        for decision in decisions:
            item = by_id[decision.track_id]
            box = np.asarray(item["vehicle_box_xyxy"], dtype=np.float32)
            roi, origin = extract_vehicle_roi(frame, box, roi_pad)
            target = self._reread_boxes.pop(decision.track_id, None)
            if target is not None and 0 <= timestamp - target[1] <= plate_ttl:
                from edge_alpr.backend import from_relative_box

                ref = box.copy()
                ref[3] = float(item.get("vehicle_y2_raw", box[3]))
                plate = from_relative_box(target[0], ref, frame_hw)
                center = (plate[:2] + plate[2:]) * 0.5
                radius = 3.0 * max(plate[2:] - plate[:2])
                # Intersect with the normal vehicle ROI. The worker still checks
                # the vehicle bounds and M2 must find the plate in this frame.
                lower = np.maximum(origin, center - radius)
                upper = np.minimum(np.asarray(origin) + roi.shape[1::-1], center + radius)
                if np.all(upper - lower >= 16):
                    roi, origin = extract_vehicle_roi(frame, np.r_[lower, upper], 0.0)
            if roi.size == 0:
                continue
            self._last_request[decision.track_id] = timestamp
            jobs.append(RoiJob(
                track_id=decision.track_id, ts=timestamp, s_prio=float(decision.s_prio),
                tasks=set(decision.tasks), roi_bgr=roi, roi_origin=origin,
                vehicle_box_xyxy=box,
                vehicle_y2_raw=float(item.get("vehicle_y2_raw", box[3])),
                vehicle_class=str(item["vehicle_class"]),
            ))

        if sync or not self.enable_worker:
            self._apply_read_results(self.worker.infer_jobs(jobs), active_ids)
        elif jobs:
            self.worker.start()
            self.worker.submit(jobs)

        tracks = self._make_tracks(frame_tracks, frame_hw, timestamp)
        if self._last_ts is not None and timestamp > self._last_ts:
            fps = 1.0 / (timestamp - self._last_ts)
            alpha = float(_section(self.cfg, "display").get("fps_ema_alpha", 0.1))
            self._fps_ema = fps if self._fps_ema <= 0.0 else alpha * fps + (1.0 - alpha) * self._fps_ema
        self._last_ts = timestamp
        total_ms = (time.perf_counter() - started) * 1000.0
        privacy = _section(self.cfg, "privacy")
        return FrameResult(
            frame_idx=self._frame_idx, timestamp_sec=timestamp, tracks=tracks,
            timing_ms={
                "m1": m1_ms, "tracker": tracker_ms,
                "reader": max(0.0, total_ms - m1_ms - tracker_ms), "total": total_ms,
            },
            mode="traffic", fps=float(self._fps_ema),
            blur_plates_active=bool(privacy.get("blur_plates", False)),
        )

    def process_image(self, frame_bgr: np.ndarray) -> FrameResult:
        """Run one synchronous image pass and remove all transient per-track state."""
        tracker_cfg, voting_cfg = self.tracker.cfg_tracker, self.voter.cfg
        old_hits = int(tracker_cfg.get("min_hits", 3))
        old_votes = int(voting_cfg.get("lock_min_votes", 3))
        tracker_cfg["min_hits"], voting_cfg["lock_min_votes"] = 1, 1
        try:
            return self.process_frame(frame_bgr, 0.0, sync=True)
        finally:
            for tid in list(self.tracker._tracks):
                self.tracker._remove(tid)
            tracker_cfg["min_hits"], voting_cfg["lock_min_votes"] = old_hits, old_votes
            self._last_ts = None

    def shutdown(self) -> None:
        """Drain the reader and close backend sessions."""
        if self._shutdown:
            return
        self._shutdown = True
        self.worker.shutdown()
        self._close_models()


def _tile_axis(length: int, count: int, overlap: float) -> list[tuple[int, int]]:
    count = min(count, length)
    size = math.ceil(length / (count - (count - 1) * overlap))
    starts = np.linspace(0, length - size, count).round().astype(int)
    return [(int(start), int(start) + size) for start in np.unique(starts)]


def _tile_boxes(frame_hw: tuple[int, int], cfg: Mapping[str, Any]) -> list[tuple[int, int, int, int]]:
    height, width = frame_hw
    y0 = int(height * cfg["y_start_ratio"])
    cols = _tile_axis(width, cfg["grid_cols"], cfg["tile_overlap"])
    rows = _tile_axis(height - y0, cfg["grid_rows"], cfg["tile_overlap"])
    return [(x1, y1 + y0, x2, y2 + y0) for y1, y2 in rows for x1, x2 in cols]

class FullFrameTrafficPipeline(_TrafficModels):
    """Detect and recognize original-frame plates with M2 and M3 only."""

    uses_vehicle_detector = False

    def __init__(self, cfg: Mapping[str, Any], rules_cfg: Mapping[str, Any], **models: Any) -> None:
        tiled_cfg = dict(cfg)
        tiled_cfg["m2"] = {**_section(cfg, "m2"), "top_k": 5, "score_thresh": 0.35}
        injected = models.get("plate_detector")
        if injected is not None and isinstance(injected, PlateDetector):
            # Share the loaded session but keep cascade and tiled decode settings independent.
            detector = copy(injected)
            detector.cfg = {**injected.cfg, "m2": tiled_cfg["m2"]}
            models["plate_detector"] = detector
        models.pop("enable_worker", None)  # The tiled reader finishes each scheduled scan inline.
        super().__init__(tiled_cfg, rules_cfg, **models)
        self.fullframe = {**FULLFRAME_DEFAULTS, **_section(cfg, "fullframe")}
        provider = _provider_from_backend(self.plate_detector, _section(cfg, "runtime").get("provider", "auto"))
        self.max_plate_batch = BatchDispatcher(cfg, provider=provider).max_plate_batch
        if provider.lower() in {"cuda", "cudaexecutionprovider"} and _section(cfg, "dispatcher").get("max_plate_batch") in (None, "auto"):
            self.max_plate_batch = min(16, self.fullframe["grid_cols"] * self.fullframe["grid_rows"])
        self.tracker = FullFramePlateTracker(self.fullframe, rules_cfg)
        self._shutdown = False
        self.reset()

    def reset(self) -> None:
        self.tracker.reset()
        self._frame_idx = 0
        self._last_ts = None
        self._fps_ema = 0.0

    def _detect_plates(self, frame: np.ndarray) -> list[Detection]:
        tiles = _tile_boxes(frame.shape[:2], self.fullframe)
        detections = []
        # Equal-size batches avoid alternating cuDNN convolution shapes on each scan.
        batches = math.ceil(len(tiles) / self.max_plate_batch)
        batch_size = math.ceil(len(tiles) / batches)
        for start in range(0, len(tiles), batch_size):
            chunk = tiles[start:start + batch_size]
            crops = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in chunk]
            batch = self.plate_detector.detect_batch(crops)
            if len(batch) != len(chunk):
                raise ValueError("M2 output batch không khớp số ô lưới")
            for (x1, y1, x2, y2), local in zip(chunk, batch):
                for plate in sorted(local, key=lambda det: -det.score)[:5]:
                    if plate.score < 0.35 or plate.cls_id not in (0, 1):
                        continue
                    bounds = [x2 - x1, y2 - y1] * 2
                    box = np.clip(plate.box_xyxy, 0, bounds) + [x1, y1, x1, y1]
                    if np.all(box[2:] > box[:2]):
                        detections.append(Detection(box, plate.score, plate.cls_id))
        kept = []
        for plate in sorted(detections, key=lambda det: -det.score):
            if all(_box_iou(plate.box_xyxy, other.box_xyxy) < self.fullframe["nms_iou"] for other in kept):
                kept.append(plate)
        return kept

    def _scan(self, frame: np.ndarray, timestamp: float) -> list[PlateSighting]:
        cfg = self.cfg["m2"]
        pending = []
        sightings = []
        for plate in self._detect_plates(frame):
            box = plate.box_xyxy
            if box[2] - box[0] < self.fullframe["min_ocr_width_px"]:
                sightings.append(PlateSighting(plate, None, 0.0, 0.0, 0.0))
                continue
            nearby = [t for t in self.tracker.tracks.values()
                      if timestamp - t.last_seen <= 0.18 and _box_iou(t.sighting.plate.box_xyxy, box) >= 0.70]
            if len(nearby) == 1 and nearby[0].is_locked and timestamp - nearby[0].last_ocr_ts < 0.18:
                sightings.append(PlateSighting(plate, None, 0.0, 0.0, 0.0))
                continue
            crop = crop_plate_from_roi(frame, plate.box_xyxy, cfg.get("crop_pad_ratio", 0.04))
            sharpness = compute_plate_sharpness(crop, target_height=cfg.get("sharpness_norm_h", 48),
                                                min_height=cfg.get("min_crop_h_px", 8),
                                                min_width=cfg.get("min_crop_w_px", 16))
            if sharpness is not None and sharpness >= self.fullframe["min_sharpness"]:
                pending.append((plate, crop, sharpness))
            else:
                sightings.append(PlateSighting(plate, None, 0.0, 0.0, 0.0))

        for start in range(0, len(pending), self.max_plate_batch):
            chunk = pending[start:start + self.max_plate_batch]
            inputs = [(crop, PLATE_LAYOUTS[plate.cls_id]) for plate, crop, _ in chunk]
            results = self.plate_recognizer.recognize_batch(inputs)
            if len(results) != len(chunk):
                raise ValueError("M3 output batch không khớp số crop biển")
            for (plate, _, sharpness), result in zip(chunk, results):
                if hasattr(result, "clean_text"):
                    text, conf = result.clean_text, result.conf_mean
                    conf_min = getattr(result, "conf_min", 0.0)
                else:
                    text, conf, conf_min = result
                reading = validate_vn_plate_result(text, self.rules_cfg)
                sightings.append(PlateSighting(plate, reading, float(conf), sharpness,
                                               float(conf_min), getattr(result, "raw_text", text)))
        return sightings

    def process_frame(self, frame_bgr: np.ndarray, ts: float | None = None, *, sync: bool = False) -> FrameResult:
        if self._shutdown:
            raise RuntimeError("FullFrameTrafficPipeline đã shutdown")
        frame = np.asarray(frame_bgr)
        if frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 1:
            raise ValueError("frame_bgr phải có shape (H, W, 3) và kích thước dương")
        timestamp = time.monotonic() if ts is None else float(ts)
        if not math.isfinite(timestamp):
            raise ValueError("ts phải hữu hạn")
        start = time.perf_counter()
        camera = _section(self.cfg, "camera")
        idx = self._frame_idx + 1
        private = bool(_section(self.cfg, "privacy").get("blur_plates", False))
        scan = private or sync or idx == 1 or idx % self.fullframe["scan_interval"] == 0
        sightings = self._scan(frame, timestamp) if scan else []
        reader_end = time.perf_counter()
        tracks = self.tracker.update(sightings, timestamp, frame.shape[:2], camera.get("capture_polygon"))
        if self._last_ts is not None and timestamp > self._last_ts:
            fps = 1 / (timestamp - self._last_ts)
            alpha = _section(self.cfg, "display").get("fps_ema_alpha", 0.1)
            self._fps_ema = fps if self._fps_ema == 0 else alpha * fps + (1 - alpha) * self._fps_ema
        self._frame_idx, self._last_ts = idx, timestamp
        end = time.perf_counter()
        return FrameResult(
            frame_idx=idx, timestamp_sec=timestamp, tracks=tracks, mode="traffic_fullframe", fps=self._fps_ema,
            timing_ms={"reader": (reader_end - start) * 1000, "tracker": (end - reader_end) * 1000,
                       "total": (end - start) * 1000},
            blur_plates_active=private,
        )

    def process_image(self, frame_bgr: np.ndarray) -> FrameResult:
        self.reset()
        try:
            return self.process_frame(frame_bgr, 0.0, sync=True)
        finally:
            self.reset()

    def shutdown(self) -> None:
        if not self._shutdown:
            self._shutdown = True
            self._close_models()


def create_pipeline(
    cfg: Mapping[str, Any], rules_cfg: Mapping[str, Any], **kwargs: Any,
) -> TrafficPipeline | FullFrameTrafficPipeline:
    """Construct the pipeline selected by app.mode."""
    mode = str(_section(cfg, "app").get("mode", "traffic")).lower()
    if mode == "traffic":
        return TrafficPipeline(cfg, rules_cfg, **kwargs)
    if mode == "traffic_fullframe":
        return FullFrameTrafficPipeline(cfg, rules_cfg, **kwargs)
    raise ValueError("app.mode phải là traffic, traffic_fullframe")


EdgeAlprPipeline = TrafficPipeline

__all__ = [
    "AsyncReaderWorker", "TrafficPipeline", "FullFrameTrafficPipeline",
    "EdgeAlprPipeline", "create_pipeline", "apply_vehicle_guards",
]
