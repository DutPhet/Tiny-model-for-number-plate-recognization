"""Focused tests for the v4.1 Kalman filter and class stabilizer."""

from __future__ import annotations

import numpy as np
import pytest

from edge_alpr.config import load_config
from edge_alpr.tracking.kalman import (
    KalmanFilter8D,
    state_to_xyxy,
    xyxy_to_cxcywh,
)
from edge_alpr.tracking.stabilizer import ClassStabilizer
from edge_alpr.types import VEHICLE_CLASSES


def _kalman_config() -> tuple[dict, dict]:
    config = load_config("configs/config.yaml", "configs/plate_rules.yaml").inference
    return config["tracker"], config["runtime"]


def _trajectory_result(fps: int) -> np.ndarray:
    tracker_cfg, runtime_cfg = _kalman_config()
    frame_width = 640
    kf = KalmanFilter8D(tracker_cfg, frame_width, runtime_cfg=runtime_cfg)
    initial_box = np.asarray([100.0, 120.0, 140.0, 150.0], dtype=np.float64)
    mean, covariance = kf.initiate(initial_box)
    dt = 1.0 / fps
    for frame in range(1, fps + 1):
        timestamp = frame * dt
        mean, covariance = kf.predict(mean, covariance, dt, frame_width)
        shift_x = 120.0 * timestamp
        observed = np.asarray(
            [100.0 + shift_x, 120.0, 140.0 + shift_x, 150.0], dtype=np.float64
        )
        mean, covariance = kf.update(mean, covariance, observed, 0.95)
    return mean


def test_kalman_converges_to_px_per_second_and_predicts_position() -> None:
    tracker_cfg, runtime_cfg = _kalman_config()
    kf = KalmanFilter8D(tracker_cfg, frame_width=640, runtime_cfg=runtime_cfg)
    box = np.asarray([100.0, 100.0, 140.0, 120.0], dtype=np.float64)
    mean, covariance = kf.initiate(box)
    assert mean.dtype == covariance.dtype == np.float64
    np.testing.assert_allclose(mean, [120.0, 110.0, 40.0, 20.0, 0.0, 0.0, 0.0, 0.0])

    dt = 1.0 / 30.0
    for frame in range(1, 61):
        mean, covariance = kf.predict(mean, covariance, dt, 640)
        shift_x = 120.0 * frame * dt
        observed = np.asarray([100.0 + shift_x, 100.0, 140.0 + shift_x, 120.0])
        mean, covariance = kf.update(mean, covariance, observed, 0.95)
    assert mean[4] == pytest.approx(120.0, abs=2.0)
    predicted, predicted_covariance = kf.predict(mean, covariance, 0.2, 640)
    assert predicted[0] - mean[0] == pytest.approx(24.0, abs=0.5)
    assert predicted.dtype == predicted_covariance.dtype == np.float64
    assert np.allclose(predicted_covariance, predicted_covariance.T, atol=1e-10)


def test_kalman_stationary_pixel_jitter_is_removed_during_coast() -> None:
    tracker_cfg, runtime_cfg = _kalman_config()
    kf = KalmanFilter8D(tracker_cfg, frame_width=640, runtime_cfg=runtime_cfg)
    mean, covariance = kf.initiate(np.asarray([200.0, 200.0, 280.0, 260.0]))
    offsets = (0.0, 1.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0)
    for frame, offset in enumerate(offsets, start=1):
        mean, covariance = kf.predict(mean, covariance, 1.0 / 30.0, 640)
        observed = np.asarray(
            [200.0 + offset, 200.0, 280.0 + offset, 260.0], dtype=np.float64
        )
        mean, covariance = kf.update(mean, covariance, observed, 0.9)
    before_coast = mean.copy()
    coasted, _ = kf.predict(mean, covariance, 0.5, 640)
    assert coasted[4] == 0.0
    assert coasted[0] == pytest.approx(before_coast[0], abs=1e-9)
    assert coasted[5] == 0.0
    assert coasted[1] == pytest.approx(before_coast[1], abs=1e-9)


def test_kalman_position_is_consistent_between_15_and_30_fps() -> None:
    at_15_fps = _trajectory_result(15)
    at_30_fps = _trajectory_result(30)
    assert abs(float(at_15_fps[0] - at_30_fps[0])) < 3.0


def test_class_stabilizer_hysteresis_area_weight_and_removal() -> None:
    stabilizer = ClassStabilizer(lambda_ema=0.8, switch_ratio=1.3)
    assert stabilizer.class_names == VEHICLE_CLASSES
    frame_hw = (1000, 1000)
    large_box = np.asarray([100.0, 100.0, 300.0, 200.0])
    small_box = np.asarray([100.0, 100.0, 150.0, 125.0])

    assert stabilizer.update(10, 0, 0.9, large_box, frame_hw)[0] == "car"
    assert stabilizer.update(10, 2, 0.9, large_box, frame_hw)[0] == "car"
    assert stabilizer.update(10, 2, 0.9, large_box, frame_hw)[0] == "car"
    assert stabilizer.get(10)[0] == "car"
    assert stabilizer.update(10, 2, 0.9, large_box, frame_hw)[0] == "car"
    assert stabilizer.update(10, 2, 0.9, large_box, frame_hw)[0] == "truck"

    stabilizer.update(11, 0, 0.9, large_box, frame_hw)
    stabilizer.update(12, 0, 0.9, small_box, frame_hw)
    large_scores = stabilizer.scores_for(11)
    small_scores = stabilizer.scores_for(12)
    assert large_scores is not None and small_scores is not None
    assert large_scores[0] > small_scores[0]
    assert stabilizer.get(11)[1] == pytest.approx(1.0)

    stabilizer.remove(10)
    with pytest.raises(KeyError):
        stabilizer.get(10)
    assert stabilizer.update(10, 2, 0.9, small_box, frame_hw) == ("truck", 1.0)


def test_kalman_box_conversion_helpers() -> None:
    box = np.asarray([10.0, 20.0, 30.0, 60.0], dtype=np.float64)
    measurement = xyxy_to_cxcywh(box)
    np.testing.assert_allclose(measurement, [20.0, 40.0, 20.0, 40.0])
    mean = np.r_[measurement, np.zeros(4, dtype=np.float64)]
    np.testing.assert_allclose(state_to_xyxy(mean), box)


def test_kalman_reads_positional_config_and_clamps_dt() -> None:
    tracker_cfg, runtime_cfg = _kalman_config()
    kf = KalmanFilter8D(tracker_cfg, runtime_cfg)
    mean, covariance = kf.initiate(np.asarray([10.0, 10.0, 50.0, 40.0]))
    mean[4] = 20.0

    min_step, _ = kf.predict(mean, covariance, 0.0, frame_width=640)
    max_step, _ = kf.predict(mean, covariance, 2.0, frame_width=640)
    assert min_step[0] - mean[0] == pytest.approx(20.0 * runtime_cfg["dt_min_sec"])
    assert max_step[0] - mean[0] == pytest.approx(20.0 * runtime_cfg["dt_max_sec"])
