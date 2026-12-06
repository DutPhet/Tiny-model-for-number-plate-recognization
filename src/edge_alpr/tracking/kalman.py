"""8D constant-velocity Kalman filter in pixels and pixels/second (§3.2A)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def xyxy_to_cxcywh(box_xyxy: np.ndarray) -> np.ndarray:
    """Convert a pixel ``xyxy`` box into ``[cx, cy, w, h]`` as float64."""
    box = np.asarray(box_xyxy, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError("box_xyxy phải là vector hữu hạn shape (4,)")
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    if width <= 0.0 or height <= 0.0:
        raise ValueError("box_xyxy phải có chiều rộng và chiều cao dương")
    return np.asarray([(x1 + x2) * 0.5, (y1 + y2) * 0.5, width, height], dtype=np.float64)


def state_to_xyxy(mean: np.ndarray) -> np.ndarray:
    """Convert an 8D Kalman state into a pixel ``xyxy`` box."""
    state = np.asarray(mean, dtype=np.float64).reshape(-1)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("mean phải là vector 8D hữu hạn")
    cx, cy = state[:2]
    width, height = max(float(state[2]), 1.0), max(float(state[3]), 1.0)
    return np.asarray(
        [cx - width * 0.5, cy - height * 0.5, cx + width * 0.5, cy + height * 0.5],
        dtype=np.float64,
    )


class KalmanFilter8D:
    """State ``[cx, cy, w, h, vx, vy, vw, vh]`` with float64 arithmetic."""

    ndim = 4
    state_dim = 8

    def __init__(
        self,
        cfg_tracker: Mapping[str, Any] | None = None,
        frame_width: int | Mapping[str, Any] | None = None,
        *,
        runtime_cfg: Mapping[str, Any] | None = None,
        cfg_runtime: Mapping[str, Any] | None = None,
        dt_min_sec: float | None = None,
        dt_max_sec: float | None = None,
        conf_scale_squared: bool = False,
    ) -> None:
        """Read Kalman parameters from tracker/runtime config, with spec defaults.

        ``conf_scale_squared`` is accepted for compatibility with the previous
        constructor; v4.1 always uses ``1 / max(score, conf_floor)`` directly.
        """
        if isinstance(frame_width, Mapping):
            if runtime_cfg is not None or cfg_runtime is not None:
                raise ValueError("runtime config chỉ được truyền một lần")
            runtime_cfg = frame_width
            frame_width = None
        if cfg_runtime is not None:
            if runtime_cfg is not None:
                raise ValueError("chỉ truyền một trong runtime_cfg và cfg_runtime")
            runtime_cfg = cfg_runtime
        tracker = dict(cfg_tracker or {})
        nested = tracker.pop("kalman", None)
        if isinstance(nested, Mapping):
            tracker.update(nested)
        self.cfg_tracker = tracker
        self.runtime_cfg = dict(runtime_cfg or {})
        self.frame_width = int(frame_width) if frame_width is not None else None
        self.conf_scale_squared = bool(conf_scale_squared)
        self.dt_ref_sec = self._tracker_param("dt_ref_sec", 1.0 / 30.0)
        self.sigma_pos = self._tracker_param("sigma_pos", 1.0 / 20.0)
        self.sigma_vel = self._tracker_param("sigma_vel", 1.0 / 160.0)
        self.p0_pos_mult = self._tracker_param("p0_pos_mult", 2.0)
        self.p0_vel_mult = self._tracker_param("p0_vel_mult", 10.0)
        self.vel_deadzone_w_per_sec = self._tracker_param("vel_deadzone_w_per_sec", 0.00625)
        self.conf_floor = self._tracker_param("conf_floor", 0.15)
        self.dt_min_sec = float(
            dt_min_sec if dt_min_sec is not None else self.runtime_cfg.get("dt_min_sec", 0.001)
        )
        self.dt_max_sec = float(
            dt_max_sec if dt_max_sec is not None else self.runtime_cfg.get("dt_max_sec", 0.5)
        )
        if self.dt_ref_sec <= 0.0 or self.sigma_pos <= 0.0 or self.sigma_vel <= 0.0:
            raise ValueError("dt_ref_sec, sigma_pos và sigma_vel phải dương")
        if self.p0_pos_mult <= 0.0 or self.p0_vel_mult <= 0.0 or self.conf_floor <= 0.0:
            raise ValueError("p0 multipliers và conf_floor phải dương")
        if self.vel_deadzone_w_per_sec < 0.0:
            raise ValueError("vel_deadzone_w_per_sec không được âm")
        if self.dt_min_sec <= 0.0 or self.dt_max_sec < self.dt_min_sec:
            raise ValueError("Khoảng dt phải thỏa 0 < dt_min_sec <= dt_max_sec")
        if self.frame_width is not None and self.frame_width <= 0:
            raise ValueError("frame_width phải dương")

    def _tracker_param(self, name: str, default: float) -> float:
        return float(self.cfg_tracker.get(name, default))

    @staticmethod
    def xyxy_to_cxcywh(box_xyxy: np.ndarray) -> np.ndarray:
        return xyxy_to_cxcywh(box_xyxy)

    @staticmethod
    def state_to_xyxy(mean: np.ndarray) -> np.ndarray:
        return state_to_xyxy(mean)

    @staticmethod
    def _covariance(value: np.ndarray) -> np.ndarray:
        covariance = np.asarray(value, dtype=np.float64)
        if covariance.shape != (8, 8) or not np.isfinite(covariance).all():
            raise ValueError("covariance phải là ma trận hữu hạn shape (8, 8)")
        return covariance.copy()

    @staticmethod
    def _mean(value: np.ndarray) -> np.ndarray:
        mean = np.asarray(value, dtype=np.float64).reshape(-1)
        if mean.shape != (8,) or not np.isfinite(mean).all():
            raise ValueError("mean phải là vector hữu hạn 8D")
        return mean.copy()

    def _size_scale(self, width: float, height: float) -> np.ndarray:
        return np.asarray(
            [max(float(width), 1.0), max(float(height), 1.0)] * 2,
            dtype=np.float64,
        )

    def _process_noise(self, mean: np.ndarray, dt_sec: float) -> np.ndarray:
        size = self._size_scale(mean[2], mean[3])
        std = np.concatenate(
            (self.sigma_pos * size, self.sigma_vel * size / self.dt_ref_sec)
        ).astype(np.float64, copy=False)
        return np.diag((dt_sec / self.dt_ref_sec) * np.square(std)).astype(np.float64, copy=False)

    def _resolve_frame_width(self, frame_width: int | None) -> int:
        width = int(frame_width) if frame_width is not None else self.frame_width
        if width is None or width <= 0:
            raise ValueError("frame_width phải dương (truyền vào predict hoặc constructor)")
        self.frame_width = width
        return width

    def _apply_velocity_deadzone(self, mean: np.ndarray, frame_width: int) -> None:
        threshold = self.vel_deadzone_w_per_sec * float(frame_width)
        if abs(float(mean[4])) < threshold:
            mean[4] = 0.0
        if abs(float(mean[5])) < threshold:
            mean[5] = 0.0

    def initiate(self, box_xyxy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Initialize ``[cx,cy,w,h,0,0,0,0]`` and its size-scaled covariance."""
        measurement = xyxy_to_cxcywh(box_xyxy)
        mean = np.zeros((8,), dtype=np.float64)
        mean[:4] = measurement
        size = self._size_scale(measurement[2], measurement[3])
        std = np.concatenate(
            (
                self.p0_pos_mult * self.sigma_pos * size,
                self.p0_vel_mult * self.sigma_vel * size / self.dt_ref_sec,
            )
        ).astype(np.float64, copy=False)
        covariance = np.diag(np.square(std)).astype(np.float64, copy=False)
        return mean, covariance

    def predict(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        dt_sec: float,
        frame_width: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict with a clamped time step, process noise, and stop-light deadzone."""
        x = self._mean(mean)
        p = self._covariance(covariance)
        width = self._resolve_frame_width(frame_width)
        dt_value = float(dt_sec)
        if not np.isfinite(dt_value):
            raise ValueError("dt_sec phải hữu hạn")
        dt = float(np.clip(dt_value, self.dt_min_sec, self.dt_max_sec))
        # Remove residual stop-light jitter before applying F as well as after
        # it: otherwise a sub-deadzone velocity would still move the box once
        # during this coast step before being zeroed.
        self._apply_velocity_deadzone(x, width)
        transition = np.eye(8, dtype=np.float64)
        transition[:4, 4:] = np.eye(4, dtype=np.float64) * dt
        x = transition @ x
        x[2] = max(float(x[2]), 1.0)
        x[3] = max(float(x[3]), 1.0)
        self._apply_velocity_deadzone(x, width)
        p = transition @ p @ transition.T + self._process_noise(x, dt)
        p = (p + p.T) * 0.5
        return x.astype(np.float64, copy=False), p.astype(np.float64, copy=False)

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        box_xyxy: np.ndarray,
        score: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Correct from an ``xyxy`` observation using a solve-based Kalman gain."""
        x = self._mean(mean)
        p = self._covariance(covariance)
        measurement = xyxy_to_cxcywh(box_xyxy)
        confidence = float(score)
        if not np.isfinite(confidence):
            raise ValueError("score phải hữu hạn")

        observation = np.zeros((4, 8), dtype=np.float64)
        observation[:, :4] = np.eye(4, dtype=np.float64)
        size = self._size_scale(measurement[2], measurement[3])
        conf_scale = 1.0 / max(confidence, self.conf_floor)
        measurement_std = self.sigma_pos * size
        noise = np.diag(conf_scale * np.square(measurement_std)).astype(np.float64, copy=False)

        innovation = measurement - observation @ x
        innovation_cov = observation @ p @ observation.T + noise
        gain = np.linalg.solve(innovation_cov, observation @ p).T
        corrected_mean = x + gain @ innovation
        identity_minus_kh = np.eye(8, dtype=np.float64) - gain @ observation
        corrected_covariance = (
            identity_minus_kh @ p @ identity_minus_kh.T + gain @ noise @ gain.T
        )
        corrected_mean[2] = max(float(corrected_mean[2]), 1.0)
        corrected_mean[3] = max(float(corrected_mean[3]), 1.0)
        corrected_covariance = (corrected_covariance + corrected_covariance.T) * 0.5
        return (
            corrected_mean.astype(np.float64, copy=False),
            corrected_covariance.astype(np.float64, copy=False),
        )

    def apply_cmc(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        transform: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply affine camera-motion compensation to state and covariance."""
        x = self._mean(mean)
        p = self._covariance(covariance)
        affine = np.asarray(transform, dtype=np.float64)
        if affine.shape == (3, 3):
            affine = affine[:2, :]
        if affine.shape != (2, 3) or not np.isfinite(affine).all():
            raise ValueError("CMC transform phải là ma trận affine hữu hạn 2x3 hoặc 3x3")

        a, b = affine[:, :2], affine[:, 2]
        jacobian = np.asarray(
            [
                [a[0, 0], a[0, 1], 0.0, 0.0],
                [a[1, 0], a[1, 1], 0.0, 0.0],
                [0.0, 0.0, abs(a[0, 0]), abs(a[0, 1])],
                [0.0, 0.0, abs(a[1, 0]), abs(a[1, 1])],
            ],
            dtype=np.float64,
        )
        xywh = x[:4].copy()
        x[:2] = a @ xywh[:2] + b
        x[2] = abs(a[0, 0]) * xywh[2] + abs(a[0, 1]) * xywh[3]
        x[3] = abs(a[1, 0]) * xywh[2] + abs(a[1, 1]) * xywh[3]
        x[4:] = jacobian @ x[4:]
        jacobian_8d = np.zeros((8, 8), dtype=np.float64)
        jacobian_8d[:4, :4] = jacobian
        jacobian_8d[4:, 4:] = jacobian
        p = jacobian_8d @ p @ jacobian_8d.T
        return x.astype(np.float64, copy=False), ((p + p.T) * 0.5).astype(np.float64, copy=False)

