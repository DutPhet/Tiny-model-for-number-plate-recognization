"""8D constant-velocity Kalman filter in pixel and pixel/second units (§3.2B)."""

from __future__ import annotations

from typing import Any

import numpy as np


class KalmanFilter8D:
    """State `[cx, cy, w, h, vx, vy, vw, vh]` with float64 arithmetic."""

    ndim = 4
    state_dim = 8

    def __init__(
        self,
        cfg_kalman: dict[str, Any],
        frame_width: int,
        *,
        dt_min_sec: float = 0.001,
        dt_max_sec: float = 0.5,
        conf_scale_squared: bool = False,
    ) -> None:
        self.cfg_kalman = cfg_kalman
        self.frame_width = int(frame_width)
        self.dt_min_sec = float(dt_min_sec)
        self.dt_max_sec = float(dt_max_sec)
        self.conf_scale_squared = bool(conf_scale_squared)
        if self.frame_width <= 0 or self.dt_min_sec <= 0 or self.dt_max_sec < self.dt_min_sec:
            raise ValueError("frame_width và khoảng dt của Kalman không hợp lệ")

    def _param(self, name: str, default: float) -> float:
        return float(self.cfg_kalman.get(name, default))

    def _size_scale(self, mean: np.ndarray) -> np.ndarray:
        # Width/height are kept positive for covariance scaling even if a
        # transient affine estimate puts a degenerate size near zero.
        return np.maximum(np.asarray([mean[2], mean[3], mean[2], mean[3]], dtype=np.float64), 1e-6)

    def _process_noise(self, mean: np.ndarray, dt_sec: float) -> np.ndarray:
        dt_ref = self._param("dt_ref_sec", 1.0 / 30.0)
        sigma_pos = self._param("sigma_pos", 1.0 / 20.0)
        sigma_vel = self._param("sigma_vel", 1.0 / 160.0)
        size = self._size_scale(mean)
        base_std = np.concatenate((sigma_pos * size, sigma_vel * size / dt_ref))
        return np.diag((dt_sec / dt_ref) * np.square(base_std)).astype(np.float64, copy=False)

    def _deadzone(self, mean: np.ndarray) -> None:
        epsilon = self._param("vel_deadzone_w_per_sec", 0.00625) * self.frame_width
        if abs(mean[4]) < epsilon:
            mean[4] = 0.0
        if abs(mean[5]) < epsilon:
            mean[5] = 0.0

    def initiate(self, measurement_cxcywh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Khởi tạo mean và P0 theo §3.2B, với vận tốc ban đầu bằng 0."""
        z = np.asarray(measurement_cxcywh, dtype=np.float64).reshape(-1)
        if z.shape != (4,) or not np.isfinite(z).all() or z[2] <= 0.0 or z[3] <= 0.0:
            raise ValueError("measurement_cxcywh phải là [cx,cy,w,h] hữu hạn với w,h dương")
        mean = np.zeros((8,), dtype=np.float64)
        mean[:4] = z
        dt_ref = self._param("dt_ref_sec", 1.0 / 30.0)
        sigma_pos = self._param("sigma_pos", 1.0 / 20.0)
        sigma_vel = self._param("sigma_vel", 1.0 / 160.0)
        p_pos = self._param("p0_pos_mult", 2.0)
        p_vel = self._param("p0_vel_mult", 10.0)
        size = np.maximum(np.asarray([z[2], z[3], z[2], z[3]], dtype=np.float64), 1e-6)
        std = np.concatenate((p_pos * sigma_pos * size, p_vel * sigma_vel * size / dt_ref))
        covariance = np.diag(np.square(std)).astype(np.float64, copy=False)
        return mean, covariance

    def predict(
        self, mean: np.ndarray, cov: np.ndarray, dt_sec: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Dự đoán state/covariance, với `Q(dt)` và dt bị kẹp `[0.001,0.5]`."""
        x = np.asarray(mean, dtype=np.float64).reshape(8).copy()
        p = np.asarray(cov, dtype=np.float64).reshape(8, 8)
        dt = float(np.clip(float(dt_sec), self.dt_min_sec, self.dt_max_sec))
        transition = np.eye(8, dtype=np.float64)
        transition[:4, 4:] = np.eye(4, dtype=np.float64) * dt
        x = transition @ x
        self._deadzone(x)
        p = transition @ p @ transition.T + self._process_noise(x, dt)
        p = (p + p.T) * 0.5
        return x, p.astype(np.float64, copy=False)

    def update(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        measurement_cxcywh: np.ndarray,
        score: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cập nhật đo với R theo confidence; phép giải dùng `np.linalg.solve`."""
        x = np.asarray(mean, dtype=np.float64).reshape(8).copy()
        p = np.asarray(cov, dtype=np.float64).reshape(8, 8)
        z = np.asarray(measurement_cxcywh, dtype=np.float64).reshape(4)
        if not np.isfinite(z).all() or z[2] <= 0.0 or z[3] <= 0.0:
            raise ValueError("measurement_cxcywh phải hữu hạn và có w,h dương")
        h_mat = np.zeros((4, 8), dtype=np.float64)
        h_mat[:, :4] = np.eye(4, dtype=np.float64)

        sigma_pos = self._param("sigma_pos", 1.0 / 20.0)
        conf_floor = self._param("conf_floor", 0.15)
        conf_scale = 1.0 / max(float(score), conf_floor)
        if self.conf_scale_squared:
            conf_scale = conf_scale**2
        size = self._size_scale(x)
        r = np.diag(conf_scale * np.square(sigma_pos * size)).astype(np.float64, copy=False)

        innovation = z - h_mat @ x
        innovation_cov = h_mat @ p @ h_mat.T + r
        # K = P H^T S^-1, computed through a linear solve (never explicit inverse).
        gain = np.linalg.solve(innovation_cov, h_mat @ p).T
        x = x + gain @ innovation

        # Joseph form preserves symmetry/positive semidefiniteness better in
        # float64 than `(I-KH)P` under long-running stream updates.
        identity_minus_kh = np.eye(8, dtype=np.float64) - gain @ h_mat
        p = identity_minus_kh @ p @ identity_minus_kh.T + gain @ r @ gain.T
        p = (p + p.T) * 0.5
        self._deadzone(x)
        return x, p.astype(np.float64, copy=False)

    def apply_cmc(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        transform: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Áp affine CMC lên tâm, kích thước, vận tốc và covariance 8D.

        Box axis-aligned sau affine được xấp xỉ bằng trị tuyệt đối của các hệ
        số tuyến tính. Jacobian tương ứng được dùng để biến đổi `P`.
        """
        x = np.asarray(mean, dtype=np.float64).reshape(8).copy()
        p = np.asarray(cov, dtype=np.float64).reshape(8, 8)
        affine = np.asarray(transform, dtype=np.float64)
        if affine.shape == (3, 3):
            affine = affine[:2, :]
        if affine.shape != (2, 3) or not np.isfinite(affine).all():
            raise ValueError("CMC transform phải là ma trận affine hữu hạn 2x3 hoặc 3x3")

        a = affine[:, :2]
        b = affine[:, 2]
        jac4 = np.asarray(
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
        x[4:] = jac4 @ x[4:]
        jac8 = np.zeros((8, 8), dtype=np.float64)
        jac8[:4, :4] = jac4
        jac8[4:, 4:] = jac4
        p = jac8 @ p @ jac8.T
        return x, ((p + p.T) * 0.5).astype(np.float64, copy=False)
