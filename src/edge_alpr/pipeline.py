"""Version 5.0 traffic and security inference pipelines."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from threading import Condition, Lock, Thread
import math
import time
from typing import Any

import numpy as np

from edge_alpr.detect.face import FaceDetector
from edge_alpr.detect.plate import PlateDetector, compute_plate_sharpness, crop_plate_from_roi
from edge_alpr.detect.vehicle import VehicleDetector
from edge_alpr.plate.ocr import OcrDecodeResult, PlateRecognizer
from edge_alpr.plate.rules import format_plate_display, normalize_plate_text, validate_vn_plate
from edge_alpr.plate.voting import PlateVoteAggregator
from edge_alpr.tracking.dispatcher import BatchDispatcher
from edge_alpr.tracking.security_face import SecurityFaceTracker
from edge_alpr.tracking.tracker import VehicleTracker
from edge_alpr.types import (
    Detection, FrameResult, PlateObservation, ReadResult, RoiJob,
    SecurityFaceBox, TrackResult, PLATE_LAYOUTS,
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
            crop_pad = float(m2.get("crop_pad_ratio", 0.04))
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
                detection = max(candidates, key=lambda item: float(item.score))
                local_box = np.asarray(detection.box_xyxy, dtype=np.float32)
                ox, oy = job.roi_origin
                global_box = local_box + np.asarray([ox, oy, ox, oy], dtype=np.float32)
                vehicle_box = np.asarray(job.vehicle_box_xyxy, dtype=np.float32)
                center = (global_box[:2] + global_box[2:]) * 0.5
                if not (vehicle_box[0] <= center[0] <= vehicle_box[2] and
                        vehicle_box[1] <= center[1] <= vehicle_box[3]):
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
                for context, value in zip(ocr_jobs, decoded):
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
                    output[int(job.track_id)]["plate"] = PlateObservation(
                        track_id=int(job.track_id), ts=float(job.ts),
                        plate_box_xyxy=global_box, plate_box_rel=relative,
                        plate_det_conf=float(detection.score),
                        plate_layout=PLATE_LAYOUTS[int(detection.cls_id)],
                        raw_text=raw, clean_text=clean,
                        ocr_conf_mean=float(conf_mean), ocr_conf_min=float(conf_min),
                        sharpness=sharpness, rejected_reason=reason,
                    )

        return [ReadResult(**output[int(job.track_id)]) for job in jobs]


class TrafficPipeline:
    """M1 vehicle tracking plus asynchronous M2/M3 reader work."""

    def __init__(
        self, cfg: Mapping[str, Any], rules_cfg: Mapping[str, Any], *,
        vehicle_detector: Any | None = None, plate_detector: Any | None = None,
        plate_recognizer: Any | None = None,
        weights_dir: str | Path = "weights", enable_worker: bool = True,
        m1_model_path: str | Path | None = None,
        m3_model_path: str | Path | None = None,
    ) -> None:
        self.cfg = deepcopy(dict(cfg))
        self.rules_cfg = dict(rules_cfg)
        self.cfg["plate_rules"] = deepcopy(self.rules_cfg)
        weights = Path(weights_dir)
        if vehicle_detector is None:
            configured_m1_path = m1_model_path or _section(self.cfg, "m1").get("model_path")
            m1_arch = str(_section(self.cfg, "m1").get("arch", "auto"))
            fallback_m1_name = (
                "vehicle_dfine_n.onnx" if m1_arch == "dfine"
                else "vehicle_yolo11n.onnx"
            )
            resolved_m1_path = Path(configured_m1_path) if configured_m1_path else weights / fallback_m1_name
            vehicle_detector = VehicleDetector(self.cfg, resolved_m1_path)
        if plate_detector is None:
            plate_detector = PlateDetector(self.cfg, weights / "plate_yolo11n.onnx")
        if plate_recognizer is None:
            configured_m3_path = m3_model_path or _section(self.cfg, "m3").get("model_path")
            m3_arch = str(_section(self.cfg, "m3").get("arch", "auto"))
            fallback_m3_name = (
                "plate_rec_lprnet.onnx" if m3_arch == "lprnet"
                else "plate_rec_ppocrv5.onnx"
            )
            resolved_m3_path = Path(configured_m3_path) if configured_m3_path else weights / fallback_m3_name
            plate_recognizer = PlateRecognizer(self.cfg, resolved_m3_path)
        self.vehicle_detector = vehicle_detector
        self.plate_detector = plate_detector
        self.plate_recognizer = plate_recognizer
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
        self.tracker = VehicleTracker(
            _section(self.cfg, "tracker"), on_track_removed=self._on_track_removed,
            cfg_runtime=_section(self.cfg, "runtime"),
            cfg_stabilizer=_section(self.cfg, "stabilizer"),
        )
        self._plate_boxes: dict[int, tuple[np.ndarray, float]] = {}
        self._frame_idx = 0
        self._last_ts: float | None = None
        self._fps_ema = 0.0
        self._shutdown = False

    def _on_track_removed(self, track_id: int) -> None:
        self.worker.remove_track(track_id)
        self.dispatcher.on_track_removed(track_id)
        self.voter.on_track_removed(track_id)
        self._plate_boxes.pop(int(track_id), None)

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
        winners: list[tuple[int, np.ndarray]] = []
        for result, observation in sorted(
            plate_results,
            key=lambda pair: (-float(pair[1].plate_det_conf or 0.0), int(pair[0].track_id)),
        ):
            if observation.plate_box_xyxy is None:
                continue
            box = np.asarray(observation.plate_box_xyxy, dtype=np.float32)
            if any(_box_iou(box, previous) >= 0.50 for _, previous in winners):
                observation.rejected_reason = "dup_plate_box"
            else:
                winners.append((result.track_id, box))

        for result in results:
            tid = int(result.track_id)
            if tid not in active_ids:
                continue
            obs = result.plate
            if obs is not None and "plate" in result.tasks_run:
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
                    if status.accepted:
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
                plate_box = from_relative_box(cached[0], vehicle_box, frame_hw)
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
                is_locked=bool(status.is_locked and expected),
                votes=int(status.votes if expected else 0),
                vote_score=float(status.vote_score if expected else 0.0),
                plate_layout=status.plate_layout if expected else None,
                plate_box_xyxy=plate_box, plate_box_is_estimated=False,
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
        decisions = self.dispatcher.select_jobs(
            frame_tracks,
            locked_tracks=self.voter.locked_ids,
            in_flight_track_ids=self.worker.running_ids(),
            now_ts=timestamp, frame_hw=frame_hw,
            capture_polygon=_section(self.cfg, "camera").get("capture_polygon", []),
            view_mode=str(_section(self.cfg, "camera").get("view_mode", "front")),
        )
        by_id = {int(track["track_id"]): track for track in frame_tracks}
        jobs: list[RoiJob] = []
        roi_pad = float(_section(self.cfg, "roi").get("pad_ratio", 0.08))
        for decision in decisions:
            item = by_id[decision.track_id]
            box = np.asarray(item["vehicle_box_xyxy"], dtype=np.float32)
            roi, origin = extract_vehicle_roi(frame, box, roi_pad)
            if roi.size == 0:
                continue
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
            mode="traffic", security_faces=[], fps=float(self._fps_ema),
            blur_faces_active=False, blur_plates_active=bool(privacy.get("blur_plates", False)),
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
        for model in (self.vehicle_detector, self.plate_detector, self.plate_recognizer):
            backend = getattr(model, "backend", None)
            close = getattr(backend, "close", None)
            if callable(close):
                close()


class SecurityFacePipeline:
    """Full-frame M4-only detection and TTL face tracking for privacy monitoring."""

    def __init__(
        self, cfg: Mapping[str, Any], rules_cfg: Mapping[str, Any] | None = None, *,
        face_detector: Any | None = None, weights_dir: str | Path = "weights",
    ) -> None:
        del rules_cfg
        self.cfg = deepcopy(dict(cfg))
        if face_detector is None:
            face_detector = FaceDetector(self.cfg, Path(weights_dir) / "face_yolo11n.onnx")
        self.face_detector = face_detector
        self.face_tracker = SecurityFaceTracker(_section(self.cfg, "m4"))
        self._frame_idx = 0
        self._last_ts: float | None = None
        self._fps_ema = 0.0
        self._shutdown = False

    def process_frame(self, frame_bgr: np.ndarray, ts: float | None = None) -> FrameResult:
        """Run one batch=1 M4 full-frame pass, then update face IDs and TTL."""
        if self._shutdown:
            raise RuntimeError("SecurityFacePipeline đã shutdown")
        frame = np.asarray(frame_bgr)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] < 1 or frame.shape[1] < 1:
            raise ValueError("frame_bgr phải có shape (H, W, 3) và kích thước dương")
        timestamp = float(time.monotonic() if ts is None else ts)
        if not math.isfinite(timestamp):
            raise ValueError("ts phải hữu hạn")
        start = time.perf_counter()
        self._frame_idx += 1
        detections = self.face_detector.detect_frame(
            frame,
            monitor_polygon=_section(self.cfg, "security").get("monitor_polygon") or None,
            ignore_polygons=_section(self.cfg, "camera").get("ignore_polygons", []),
        )
        faces = self.face_tracker.update(detections, timestamp, (frame.shape[0], frame.shape[1]))
        if self._last_ts is not None and timestamp > self._last_ts:
            current_fps = 1.0 / (timestamp - self._last_ts)
            alpha = float(_section(self.cfg, "display").get("fps_ema_alpha", 0.1))
            self._fps_ema = current_fps if self._fps_ema <= 0.0 else alpha * current_fps + (1.0 - alpha) * self._fps_ema
        self._last_ts = timestamp
        elapsed = (time.perf_counter() - start) * 1000.0
        return FrameResult(
            frame_idx=self._frame_idx, timestamp_sec=timestamp, tracks=[],
            timing_ms={"m4": elapsed, "total": elapsed}, mode="security",
            security_faces=faces, fps=float(self._fps_ema),
            blur_faces_active=bool(_section(self.cfg, "privacy").get("blur_faces", False)),
            blur_plates_active=False,
        )

    def process_image(self, frame_bgr: np.ndarray) -> FrameResult:
        """Run a synchronous still-image face pass."""
        return self.process_frame(frame_bgr, 0.0)

    def shutdown(self) -> None:
        """Close M4's backend; security mode creates no background thread."""
        if self._shutdown:
            return
        self._shutdown = True
        backend = getattr(self.face_detector, "backend", None)
        close = getattr(backend, "close", None)
        if callable(close):
            close()


def create_pipeline(
    cfg: Mapping[str, Any], rules_cfg: Mapping[str, Any], **kwargs: Any,
) -> TrafficPipeline | SecurityFacePipeline:
    """Construct the pipeline selected by app.mode."""
    mode = str(_section(cfg, "app").get("mode", "traffic")).lower()
    if mode == "traffic":
        return TrafficPipeline(cfg, rules_cfg, **kwargs)
    if mode == "security":
        return SecurityFacePipeline(cfg, rules_cfg, **kwargs)
    raise ValueError("app.mode phải là traffic hoặc security")


EdgeAlprPipeline = TrafficPipeline

__all__ = [
    "AsyncReaderWorker", "TrafficPipeline", "SecurityFacePipeline",
    "EdgeAlprPipeline", "create_pipeline", "apply_vehicle_guards",
]
