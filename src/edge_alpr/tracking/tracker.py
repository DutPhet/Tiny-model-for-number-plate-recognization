"""Two-stage ByteTrack-style vehicle tracker with BIoU, OCM and time aging (§3.2C)."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import Any, Callable

import numpy as np

from edge_alpr.assignment import linear_sum_assignment
from edge_alpr.tracking.kalman import KalmanFilter8D
from edge_alpr.tracking.stabilizer import ClassStabilizer
from edge_alpr.types import Detection, VEHICLE_CLASSES

DEFAULT_CLASS_PENALTY_PAIRS: dict[str, float] = {
    "truck|bus": -0.05,
    "car|truck": -0.10,
    "car|bus": -0.10,
}


@dataclass(slots=True)
class _Track:
    track_id: int
    mean: np.ndarray
    cov: np.ndarray
    last_obs: np.ndarray
    obs_history: list[np.ndarray]
    last_update_ts: float
    hits: int
    confirmed: bool
    score: float
    raw_cls_id: int
    stable_cls_id: int
    class_conf: float
    y2_raw_offset: float
    touched_bottom: bool
    fresh_detection: bool = True


class VehicleTracker:
    """2-stage assignment for high/low scores; all lifecycle times are seconds."""

    def __init__(
        self,
        cfg_tracker: dict[str, Any],
        on_track_removed: Callable[[int], None] | None = None,
        class_stabilizer: ClassStabilizer | None = None,
        *,
        cfg_runtime: dict[str, Any] | None = None,
        cfg_stabilizer: dict[str, Any] | None = None,
        kalman_conf_scale_squared: bool = False,
    ) -> None:
        self.cfg_tracker = cfg_tracker
        self.cfg_runtime = dict(cfg_runtime or {})
        self.on_track_removed = on_track_removed
        stabilizer_cfg = cfg_stabilizer or cfg_tracker.get("stabilizer", {})
        self.class_stabilizer = class_stabilizer or ClassStabilizer(stabilizer_cfg)
        self.kalman_conf_scale_squared = bool(kalman_conf_scale_squared)
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._frame_width: int | None = None
        self._kalman: KalmanFilter8D | None = None
        self._class_penalty_lut = self._build_class_penalty_lut()

    def _build_class_penalty_lut(self) -> np.ndarray:
        cfg_value = self.cfg_tracker.get("class_penalty", {})
        cfg = cfg_value if isinstance(cfg_value, Mapping) else {}
        pairs_value = cfg.get("pairs", {})
        pairs = pairs_value if isinstance(pairs_value, Mapping) else {}
        same = float(cfg.get("same", 0.0))
        default = float(cfg.get("default", -0.60))
        table = np.full((len(VEHICLE_CLASSES), len(VEHICLE_CLASSES)), default, dtype=np.float64)
        for left, left_name in enumerate(VEHICLE_CLASSES):
            for right, right_name in enumerate(VEHICLE_CLASSES):
                if left == right:
                    table[left, right] = same
                    continue
                pair = frozenset((left_name, right_name))
                configured = next(
                    (float(value) for key, value in pairs.items()
                     if len(str(key).split("|")) == 2 and frozenset(str(key).split("|")) == pair),
                    None,
                )
                if configured is not None:
                    table[left, right] = configured
                    continue
                table[left, right] = next(
                    (value for key, value in DEFAULT_CLASS_PENALTY_PAIRS.items()
                     if frozenset(key.split("|")) == pair),
                    default,
                )
        return table

    @property
    def tracks(self) -> dict[int, dict[str, Any]]:
        """A snapshot of active track state, useful for diagnostics/other stages."""
        return {track_id: self._track_dict(t, None, 0.0) for track_id, t in self._tracks.items()}

    def _ensure_kalman(self, frame_width: int) -> KalmanFilter8D:
        if self._kalman is None or self._frame_width != frame_width:
            self._frame_width = frame_width
            self._kalman = KalmanFilter8D(
                self.cfg_tracker,
                frame_width,
                runtime_cfg=self.cfg_runtime,
            )
        return self._kalman

    @staticmethod
    def _xyxy_to_measurement(box: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = np.asarray(box, dtype=np.float64)
        return np.asarray([(x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1], dtype=np.float64)

    @staticmethod
    def _mean_to_box(mean: np.ndarray) -> np.ndarray:
        cx, cy, width, height = np.asarray(mean[:4], dtype=np.float64)
        width, height = max(0.0, width), max(0.0, height)
        return np.asarray(
            [cx - width * 0.5, cy - height * 0.5, cx + width * 0.5, cy + height * 0.5],
            dtype=np.float64,
        )

    @staticmethod
    def _transform_box(box: np.ndarray, transform: np.ndarray) -> np.ndarray:
        affine = np.asarray(transform, dtype=np.float64)
        if affine.shape == (3, 3):
            affine = affine[:2]
        if affine.shape != (2, 3):
            raise ValueError("cmc_matrix phải có shape 2x3 hoặc 3x3")
        x1, y1, x2, y2 = np.asarray(box, dtype=np.float64)
        corners = np.asarray([[x1, y1, 1.0], [x1, y2, 1.0], [x2, y1, 1.0], [x2, y2, 1.0]])
        mapped = corners @ affine.T
        return np.asarray(
            [mapped[:, 0].min(), mapped[:, 1].min(), mapped[:, 0].max(), mapped[:, 1].max()],
            dtype=np.float64,
        )

    def _b_iou(self, a: np.ndarray, b: np.ndarray, beta: float) -> float:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        aw, ah = max(0.0, a[2] - a[0]), max(0.0, a[3] - a[1])
        bw, bh = max(0.0, b[2] - b[0]), max(0.0, b[3] - b[1])
        ea = np.asarray([a[0] - beta * aw, a[1] - beta * ah,
                         a[2] + beta * aw, a[3] + beta * ah])
        eb = np.asarray([b[0] - beta * bw, b[1] - beta * bh,
                         b[2] + beta * bw, b[3] + beta * bh])
        x1, y1 = max(ea[0], eb[0]), max(ea[1], eb[1])
        x2, y2 = min(ea[2], eb[2]), min(ea[3], eb[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, ea[2] - ea[0]) * max(0.0, ea[3] - ea[1])
        area_b = max(0.0, eb[2] - eb[0]) * max(0.0, eb[3] - eb[1])
        union = area_a + area_b - inter
        return float(inter / union) if union > 0.0 else 0.0

    def _class_penalty(self, track_cls: int, detection_cls: int) -> float:
        cfg_cls_value = self.cfg_tracker.get("class_penalty", {})
        cfg_cls = cfg_cls_value if isinstance(cfg_cls_value, Mapping) else {}
        if track_cls == detection_cls:
            return float(cfg_cls.get("same", 0.0))
        pair = frozenset((VEHICLE_CLASSES[track_cls], VEHICLE_CLASSES[detection_cls]))
        pairs_cfg = cfg_cls.get("pairs", {})
        if isinstance(pairs_cfg, Mapping):
            for key, value in pairs_cfg.items():
                parts = str(key).split("|")
                if len(parts) == 2 and frozenset(parts) == pair:
                    return float(value)
        for key, value in DEFAULT_CLASS_PENALTY_PAIRS.items():
            if frozenset(key.split("|")) == pair:
                return value
        return float(cfg_cls.get("default", -0.60))

    def _geometry_penalty(self, track_box: np.ndarray, det_box: np.ndarray) -> float:
        cfg = self.cfg_tracker
        tw, th = max(1e-9, track_box[2] - track_box[0]), max(1e-9, track_box[3] - track_box[1])
        dw, dh = max(1e-9, det_box[2] - det_box[0]), max(1e-9, det_box[3] - det_box[1])
        at, ad = tw * th, dw * dh
        ratio = max(at / ad, ad / at)
        penalty = 0.0
        if ratio > float(cfg.get("area_ratio_hard", 4.0)):
            penalty -= float(cfg.get("area_penalty_hard", 5.0))
        elif ratio > float(cfg.get("area_ratio_soft", 2.5)):
            penalty -= float(cfg.get("area_penalty_soft_coef", 0.15)) * ratio
        if abs(tw / th - dw / dh) > float(cfg.get("aspect_diff_max", 1.6)):
            penalty -= float(cfg.get("aspect_penalty", 3.0))
        return penalty

    def _ocm(self, track: _Track, det_box: np.ndarray, frame_width: int) -> float:
        delta = int(self.cfg_tracker.get("ocm_delta_t", 3))
        if len(track.obs_history) < 2:
            return 0.0
        last_center = (track.last_obs[:2] + track.last_obs[2:]) * 0.5
        old_idx = max(0, len(track.obs_history) - 1 - delta)
        old_box = track.obs_history[old_idx]
        old_center = (old_box[:2] + old_box[2:]) * 0.5
        det_center = (det_box[:2] + det_box[2:]) * 0.5
        trajectory = last_center - old_center
        detection = det_center - last_center
        threshold = float(self.cfg_tracker.get("ocm_min_motion_ratio", 0.002)) * frame_width
        n_trajectory, n_detection = float(np.linalg.norm(trajectory)), float(np.linalg.norm(detection))
        if n_trajectory < threshold or n_detection < threshold:
            return 0.0
        return float(np.dot(trajectory, detection) / (n_trajectory * n_detection))

    def _score_pair(
        self, track: _Track, detection: Detection, det_box: np.ndarray, frame_width: int, stage: int
    ) -> tuple[float, float]:
        predicted_box = self._mean_to_box(track.mean)
        cfg = self.cfg_tracker
        if stage == 1:
            beta = float(cfg.get("buffer_ratio", 0.18))
            biou_kf = self._b_iou(predicted_box, det_box, beta)
            biou_obs = self._b_iou(
                track.last_obs, det_box,
                beta * float(cfg.get("biou_obs_buffer_mult", 1.15)),
            )
            base = max(biou_kf, float(cfg.get("biou_obs_weight", 0.88)) * biou_obs)
            ocm = self._ocm(track, det_box, frame_width)
            score = (
                base
                + float(cfg.get("ocm_weight", 0.15)) * ocm
                + self._geometry_penalty(predicted_box, det_box)
                + self._class_penalty(track.stable_cls_id, int(detection.cls_id))
            )
            return score, base
        beta = float(cfg.get("buffer_ratio", 0.18)) * float(cfg.get("stage2_buffer_mult", 0.8))
        score = (
            self._b_iou(predicted_box, det_box, beta)
            + self._geometry_penalty(predicted_box, det_box)
            + self._class_penalty(track.stable_cls_id, int(detection.cls_id))
        )
        return score, 0.0

    @staticmethod
    def _hungarian(scores: np.ndarray) -> list[tuple[int, int]]:
        value = np.asarray(scores, dtype=np.float64)
        if value.size == 0 or value.shape[0] == 0 or value.shape[1] == 0:
            return []
        rows, cols = linear_sum_assignment(-value)
        return list(zip(rows.tolist(), cols.tolist()))

    def _associate(
        self,
        track_ids: list[int],
        det_indices: list[int],
        detections: list[Detection],
        boxes: list[np.ndarray],
        frame_width: int,
        stage: int,
    ) -> list[tuple[int, int]]:
        if not track_ids or not det_indices:
            return []
        scores, bases = self._score_matrices(
            track_ids, det_indices, detections, boxes, frame_width, stage
        )
        # Run Hungarian on the full score matrix, then discard invalid pairs;
        # invalid edges are deliberately not pre-masked per §3.2C.
        assignments = self._hungarian(scores)
        accepted: list[tuple[int, int]] = []
        if stage == 1:
            base_min = float(self.cfg_tracker.get("base_min", 0.15))
            score_min = float(self.cfg_tracker.get("match_thresh", 0.25))
            for row, col in assignments:
                if bases[row, col] >= base_min and scores[row, col] >= score_min:
                    accepted.append((track_ids[row], det_indices[col]))
        else:
            score_min = float(self.cfg_tracker.get("stage2_match_thresh", 0.25))
            for row, col in assignments:
                if scores[row, col] >= score_min:
                    accepted.append((track_ids[row], det_indices[col]))
        return accepted

    def _score_matrices(
        self,
        track_ids: list[int],
        det_indices: list[int],
        detections: list[Detection],
        boxes: list[np.ndarray],
        frame_width: int,
        stage: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized equivalent of ``_score_pair`` for a track/detection matrix."""
        tracks = [self._tracks[track_id] for track_id in track_ids]
        means = np.asarray([track.mean[:4] for track in tracks], dtype=np.float64)
        widths = np.maximum(0.0, means[:, 2])
        heights = np.maximum(0.0, means[:, 3])
        predicted = np.column_stack((
            means[:, 0] - widths * 0.5,
            means[:, 1] - heights * 0.5,
            means[:, 0] + widths * 0.5,
            means[:, 1] + heights * 0.5,
        ))
        observed = np.asarray([track.last_obs for track in tracks], dtype=np.float64)
        det_boxes = np.asarray([boxes[index] for index in det_indices], dtype=np.float64)
        det_classes = np.asarray([int(detections[index].cls_id) for index in det_indices], dtype=np.int64)
        track_classes = np.asarray([int(track.stable_cls_id) for track in tracks], dtype=np.int64)
        class_penalty = self._class_penalty_lut[track_classes[:, None], det_classes[None, :]]

        def pairwise_biou(track_boxes: np.ndarray, detection_boxes: np.ndarray, beta: float) -> np.ndarray:
            track_wh = np.maximum(0.0, track_boxes[:, 2:4] - track_boxes[:, 0:2])
            det_wh = np.maximum(0.0, detection_boxes[:, 2:4] - detection_boxes[:, 0:2])
            t_exp = np.concatenate((track_boxes[:, :2] - beta * track_wh,
                                    track_boxes[:, 2:] + beta * track_wh), axis=1)
            d_exp = np.concatenate((detection_boxes[:, :2] - beta * det_wh,
                                    detection_boxes[:, 2:] + beta * det_wh), axis=1)
            tl = np.maximum(t_exp[:, None, :2], d_exp[None, :, :2])
            br = np.minimum(t_exp[:, None, 2:], d_exp[None, :, 2:])
            inter_wh = np.maximum(0.0, br - tl)
            inter = inter_wh[:, :, 0] * inter_wh[:, :, 1]
            t_area = np.maximum(0.0, t_exp[:, 2] - t_exp[:, 0]) * np.maximum(0.0, t_exp[:, 3] - t_exp[:, 1])
            d_area = np.maximum(0.0, d_exp[:, 2] - d_exp[:, 0]) * np.maximum(0.0, d_exp[:, 3] - d_exp[:, 1])
            union = t_area[:, None] + d_area[None, :] - inter
            return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)

        def pairwise_geometry(track_boxes: np.ndarray, detection_boxes: np.ndarray) -> np.ndarray:
            tw = np.maximum(1e-9, track_boxes[:, 2] - track_boxes[:, 0])
            th = np.maximum(1e-9, track_boxes[:, 3] - track_boxes[:, 1])
            dw = np.maximum(1e-9, detection_boxes[:, 2] - detection_boxes[:, 0])
            dh = np.maximum(1e-9, detection_boxes[:, 3] - detection_boxes[:, 1])
            ta, da = tw * th, dw * dh
            ratio = np.maximum(ta[:, None] / da[None, :], da[None, :] / ta[:, None])
            cfg = self.cfg_tracker
            penalty = np.zeros_like(ratio)
            hard = ratio > float(cfg.get("area_ratio_hard", 4.0))
            soft = (~hard) & (ratio > float(cfg.get("area_ratio_soft", 2.5)))
            penalty[hard] -= float(cfg.get("area_penalty_hard", 5.0))
            penalty[soft] -= float(cfg.get("area_penalty_soft_coef", 0.15)) * ratio[soft]
            aspect = np.abs(tw[:, None] / th[:, None] - dw[None, :] / dh[None, :])
            penalty[aspect > float(cfg.get("aspect_diff_max", 1.6))] -= float(cfg.get("aspect_penalty", 3.0))
            return penalty

        geometry = pairwise_geometry(predicted, det_boxes)
        bases = np.zeros((len(tracks), len(det_indices)), dtype=np.float64)
        cfg = self.cfg_tracker
        if stage == 1:
            beta = float(cfg.get("buffer_ratio", 0.18))
            biou_kf = pairwise_biou(predicted, det_boxes, beta)
            biou_obs = pairwise_biou(
                observed, det_boxes, beta * float(cfg.get("biou_obs_buffer_mult", 1.15))
            )
            bases = np.maximum(biou_kf, float(cfg.get("biou_obs_weight", 0.88)) * biou_obs)

            trajectories = np.zeros((len(tracks), 2), dtype=np.float64)
            has_history = np.zeros(len(tracks), dtype=bool)
            delta = int(cfg.get("ocm_delta_t", 3))
            for index, track in enumerate(tracks):
                if len(track.obs_history) >= 2:
                    old_index = max(0, len(track.obs_history) - 1 - delta)
                    old_box = track.obs_history[old_index]
                    last_center = (track.last_obs[:2] + track.last_obs[2:]) * 0.5
                    old_center = (old_box[:2] + old_box[2:]) * 0.5
                    trajectories[index] = last_center - old_center
                    has_history[index] = True
            detection_centers = (det_boxes[:, :2] + det_boxes[:, 2:]) * 0.5
            last_centers = (observed[:, :2] + observed[:, 2:]) * 0.5
            detections_motion = detection_centers[None, :, :] - last_centers[:, None, :]
            trajectory_norm = np.linalg.norm(trajectories, axis=1)
            detection_norm = np.linalg.norm(detections_motion, axis=2)
            threshold = float(cfg.get("ocm_min_motion_ratio", 0.002)) * frame_width
            valid_motion = (
                has_history[:, None]
                & (trajectory_norm[:, None] >= threshold)
                & (detection_norm >= threshold)
            )
            dot = np.sum(trajectories[:, None, :] * detections_motion, axis=2)
            denom = trajectory_norm[:, None] * detection_norm
            ocm = np.divide(dot, denom, out=np.zeros_like(dot), where=valid_motion & (denom > 0.0))
            scores = bases + float(cfg.get("ocm_weight", 0.15)) * ocm + geometry + class_penalty
        else:
            beta = float(cfg.get("buffer_ratio", 0.18)) * float(cfg.get("stage2_buffer_mult", 0.8))
            scores = pairwise_biou(predicted, det_boxes, beta) + geometry + class_penalty
        return scores, bases

    def _remove(self, track_id: int) -> None:
        if self._tracks.pop(track_id, None) is None:
            return
        remove_class_state = getattr(self.class_stabilizer, "remove", None)
        if callable(remove_class_state):
            remove_class_state(track_id)
        else:
            self.class_stabilizer.on_track_removed(track_id)
        if self.on_track_removed is not None:
            self.on_track_removed(track_id)

    def _update_track(
        self,
        track: _Track,
        detection: Detection,
        box: np.ndarray,
        timestamp_sec: float,
        frame_hw: tuple[int, int],
    ) -> None:
        assert self._kalman is not None
        track.mean, track.cov = self._kalman.update(
            track.mean, track.cov, box, detection.score
        )
        track.last_obs = box.copy()
        track.obs_history.append(box.copy())
        history_limit = int(self.cfg_tracker.get("ocm_delta_t", 3)) + 1
        if len(track.obs_history) > history_limit:
            track.obs_history = track.obs_history[-history_limit:]
        track.last_update_ts = float(timestamp_sec)
        track.hits += 1
        track.confirmed = track.confirmed or track.hits >= int(self.cfg_tracker.get("min_hits", 3))
        track.score = float(detection.score)
        track.raw_cls_id = int(detection.cls_id)
        stable_name, track.class_conf = self.class_stabilizer.update(
            track.track_id, track.raw_cls_id, track.score, box, frame_hw
        )
        track.stable_cls_id = VEHICLE_CLASSES.index(stable_name)
        track.y2_raw_offset = float(detection.y2_raw - box[3])
        track.touched_bottom = bool(detection.touched_bottom)
        track.fresh_detection = True

    def _start_track(
        self,
        detection: Detection,
        box: np.ndarray,
        timestamp_sec: float,
        frame_hw: tuple[int, int],
    ) -> None:
        assert self._kalman is not None
        mean, cov = self._kalman.initiate(box)
        track_id = self._next_id
        self._next_id += 1
        stable_name, class_conf = self.class_stabilizer.update(
            track_id, int(detection.cls_id), float(detection.score), box, frame_hw
        )
        stable_cls = VEHICLE_CLASSES.index(stable_name)
        self._tracks[track_id] = _Track(
            track_id=track_id,
            mean=mean,
            cov=cov,
            last_obs=box.copy(),
            obs_history=[box.copy()],
            last_update_ts=float(timestamp_sec),
            hits=1,
            confirmed=int(self.cfg_tracker.get("min_hits", 3)) <= 1,
            score=float(detection.score),
            raw_cls_id=int(detection.cls_id),
            stable_cls_id=stable_cls,
            class_conf=class_conf,
            y2_raw_offset=float(detection.y2_raw - box[3]),
            touched_bottom=bool(detection.touched_bottom),
        )

    def _track_dict(self, track: _Track, frame_shape_hw: tuple[int, int] | None, timestamp_sec: float) -> dict[str, Any]:
        box = self._mean_to_box(track.mean)
        if frame_shape_hw is not None:
            h, w = frame_shape_hw
            box[[0, 2]] = np.clip(box[[0, 2]], 0.0, float(w))
            box[[1, 3]] = np.clip(box[[1, 3]], 0.0, float(h))
        y2_raw = float(box[3] + track.y2_raw_offset)
        since = max(0.0, float(timestamp_sec - track.last_update_ts))
        stable_name = VEHICLE_CLASSES[track.stable_cls_id]
        raw_name = VEHICLE_CLASSES[track.raw_cls_id]
        return {
            "track_id": track.track_id,
            "box_xyxy": tuple(float(v) for v in box),
            "vehicle_box_xyxy": tuple(float(v) for v in box),
            "y2_raw": y2_raw,
            "vehicle_y2_raw": y2_raw,
            "y2_raw_offset": track.y2_raw_offset,
            "touched_bottom": track.touched_bottom,
            "score": track.score,
            "cls_id": track.raw_cls_id,
            "class_raw": raw_name,
            "stable_cls_id": track.stable_cls_id,
            "vehicle_class": stable_name,
            "class_conf": track.class_conf,
            "confirmed": track.confirmed,
            "is_coasting": not track.fresh_detection,
            "fresh_detection": track.fresh_detection,
            "is_fresh": track.fresh_detection,
            "time_since_update_sec": since,
            "hits": track.hits,
        }

    def step(
        self,
        detections: list[Detection] | None,
        dt_sec: float,
        timestamp_sec: float,
        frame_shape_hw: tuple[int, int],
        cmc_matrix: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Predict each frame; `detections=None` means M1 was skipped by stride."""
        h, w = (int(v) for v in frame_shape_hw)
        if h <= 0 or w <= 0:
            raise ValueError("frame_shape_hw phải có kích thước dương")
        timestamp_sec = float(timestamp_sec)
        if not np.isfinite(timestamp_sec):
            raise ValueError("timestamp_sec phải hữu hạn")
        kf = self._ensure_kalman(w)
        transform: np.ndarray | None = None
        if cmc_matrix is not None:
            transform = np.asarray(cmc_matrix, dtype=np.float64)
            if transform.shape == (3, 3):
                transform = transform[:2]
            if transform.shape != (2, 3):
                raise ValueError("cmc_matrix phải là affine 2x3 hoặc 3x3")

        # Camera-fixed deployments predict directly; CMC only transforms state
        # and observations when the caller explicitly supplies a matrix.
        for track in self._tracks.values():
            if transform is not None:
                track.mean, track.cov = kf.apply_cmc(track.mean, track.cov, transform)
                track.last_obs = self._transform_box(track.last_obs, transform)
                track.obs_history = [self._transform_box(box, transform) for box in track.obs_history]
            track.mean, track.cov = kf.predict(track.mean, track.cov, dt_sec, frame_width=w)
            track.fresh_detection = False
            
        if detections is not None:
            frame_hw = (h, w)
            frame_area = float(h * w)
            min_area_ratio = float(
                self.cfg_tracker.get("min_area_ratio", self.cfg_tracker.get("min_det_area_ratio", 0.0020))
            )
            high_thresh = float(self.cfg_tracker.get("high_thresh", 0.50))
            low_thresh = float(self.cfg_tracker.get("low_thresh", 0.25))
            per_class_high = self.cfg_tracker.get("per_class_high_thresh", {})
            per_class_floor = self.cfg_tracker.get("per_class_track_floor", {})
            has_per_class_gates = (
                isinstance(per_class_high, Mapping) and bool(per_class_high)
            ) or (
                isinstance(per_class_floor, Mapping) and bool(per_class_floor)
            )
            valid_dets: list[Detection] = []
            valid_boxes: list[np.ndarray] = []
            for detection in detections:
                box = np.asarray(detection.box_xyxy, dtype=np.float64)
                bw, bh = box[2] - box[0], box[3] - box[1]
                area_rel = bw * bh / frame_area
                class_name = (
                    VEHICLE_CLASSES[int(detection.cls_id)]
                    if 0 <= int(detection.cls_id) < len(VEHICLE_CLASSES)
                    else None
                )
                class_high_thresh = (
                    float(per_class_high.get(class_name, high_thresh))
                    if isinstance(per_class_high, Mapping) and class_name is not None
                    else high_thresh
                )
                class_track_floor = (
                    float(per_class_floor.get(class_name, low_thresh))
                    if isinstance(per_class_floor, Mapping) and class_name is not None
                    else low_thresh
                )
                # Retain a detection if it qualifies as a high-score track even
                # when the low-score association floor is higher than m1_conf.
                admission_floor = (
                    min(low_thresh, class_track_floor, class_high_thresh)
                    if has_per_class_gates else low_thresh
                )
                if (
                    not np.isfinite(box).all()
                    or not np.isfinite(detection.score)
                    or int(detection.cls_id) < 0
                    or int(detection.cls_id) >= len(VEHICLE_CLASSES)
                    or bw <= 0.0
                    or bh <= 0.0
                    or area_rel < min_area_ratio
                    or float(detection.score) < admission_floor
                ):
                    continue
                valid_dets.append(detection)
                valid_boxes.append(box)

            if has_per_class_gates:
                class_thresholds = {
                    name: float(per_class_high.get(name, high_thresh))
                    for name in VEHICLE_CLASSES
                }
                class_floors = {
                    name: max(low_thresh, float(per_class_floor.get(name, low_thresh)))
                    if isinstance(per_class_floor, Mapping)
                    else low_thresh
                    for name in VEHICLE_CLASSES
                }
                high = [
                    i for i, detection in enumerate(valid_dets)
                    if float(detection.score) >= class_thresholds[VEHICLE_CLASSES[int(detection.cls_id)]]
                ]
                low = [
                    i for i, detection in enumerate(valid_dets)
                    if class_floors[VEHICLE_CLASSES[int(detection.cls_id)]] <= float(detection.score)
                    < class_thresholds[VEHICLE_CLASSES[int(detection.cls_id)]]
                ]
            else:
                high = [i for i, d in enumerate(valid_dets) if float(d.score) >= high_thresh]
                low = [
                    i for i, d in enumerate(valid_dets)
                    if low_thresh <= float(d.score) < high_thresh
                ]
            all_track_ids = list(self._tracks)
            stage1 = self._associate(all_track_ids, high, valid_dets, valid_boxes, w, stage=1)
            matched_tracks = {track_id for track_id, _ in stage1}
            matched_dets = {det_index for _, det_index in stage1}
            for track_id, det_index in stage1:
                self._update_track(
                    self._tracks[track_id], valid_dets[det_index], valid_boxes[det_index], timestamp_sec, frame_hw
                )

            unmatched_confirmed = [
                track_id for track_id, track in self._tracks.items()
                if track.confirmed and track_id not in matched_tracks
            ]
            unmatched_low = [i for i in low if i not in matched_dets]
            stage2 = self._associate(
                unmatched_confirmed, unmatched_low, valid_dets, valid_boxes, w, stage=2
            )
            for track_id, det_index in stage2:
                matched_tracks.add(track_id)
                matched_dets.add(det_index)
                self._update_track(
                    self._tracks[track_id], valid_dets[det_index], valid_boxes[det_index], timestamp_sec, frame_hw
                )

            # An unmatched unconfirmed track is discarded on an M1 frame. Low
            # detections cannot create IDs; only unmatched high detections do.
            for track_id, track in list(self._tracks.items()):
                if not track.confirmed and track_id not in matched_tracks:
                    self._remove(track_id)
            for det_index in high:
                if det_index not in matched_dets:
                    self._start_track(valid_dets[det_index], valid_boxes[det_index], timestamp_sec, frame_hw)

        # Age is measured from the last fresh detection, including M1-skipped
        # frames. Unconfirmed tracks survive skipped-M1 frames but not a miss.
        for track_id, track in list(self._tracks.items()):
            age = max(0.0, timestamp_sec - track.last_update_ts)
            if track.confirmed and age > float(self.cfg_tracker.get("max_lost_sec", 1.0)):
                self._remove(track_id)

        max_coast = float(self.cfg_tracker.get("max_coast_sec", 0.85))
        visible = [
            self._track_dict(track, (h, w), timestamp_sec)
            for track in self._tracks.values()
            if track.confirmed and max(0.0, timestamp_sec - track.last_update_ts) <= max_coast
        ]
        return sorted(visible, key=lambda item: item["track_id"])
