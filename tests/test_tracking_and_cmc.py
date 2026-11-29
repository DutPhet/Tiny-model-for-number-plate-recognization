"""Fast synthetic tests for tracking, camera motion and ROI priority."""

from __future__ import annotations

import numpy as np
import pytest

from edge_alpr.config import load_config
from edge_alpr.tracking.class_stabilizer import ClassStabilizer
from edge_alpr.tracking.cmc import CameraMotionCompensator
from edge_alpr.tracking.priority import PrioritySelector
from edge_alpr.tracking.tracker import VehicleTracker
from edge_alpr.types import Detection, LetterboxInfo


def _tracker_cfg(**updates):
    cfg = {
        "min_det_area_ratio": 0.0025,
        "high_thresh": 0.50,
        "low_thresh": 0.25,
        "match_thresh": 0.25,
        "base_min": 0.15,
        "stage2_match_thresh": 0.25,
        "buffer_ratio": 0.18,
        "stage2_buffer_mult": 0.8,
        "biou_obs_weight": 0.88,
        "biou_obs_buffer_mult": 1.15,
        "ocm_weight": 0.15,
        "ocm_delta_t": 3,
        "ocm_min_motion_ratio": 0.002,
        "area_ratio_hard": 4.0,
        "area_penalty_hard": 5.0,
        "area_ratio_soft": 2.5,
        "area_penalty_soft_coef": 0.15,
        "aspect_diff_max": 1.6,
        "aspect_penalty": 3.0,
        "class_penalty": {
            "same": 0.0,
            "default": -0.60,
            "pairs": {
                "car|van_pickup": -0.05,
                "truck|bus": -0.05,
                "van_pickup|truck": -0.10,
                "motorcycle|three_wheeler": -0.15,
            },
        },
        "min_hits": 3,
        "max_lost_sec": 1.0,
        "max_coast_sec": 0.85,
        "kalman": {
            "vel_deadzone_w_per_sec": 0.00625,
            "conf_floor": 0.15,
            "sigma_pos": 0.05,
            "sigma_vel": 0.00625,
            "dt_ref_sec": 1.0 / 30.0,
            "p0_pos_mult": 2.0,
            "p0_vel_mult": 10.0,
        },
    }
    cfg.update(updates)
    return cfg


def _det(cx: float, *, cls: int = 1, score: float = 0.9, width: float = 80.0, height: float = 60.0):
    box = (cx - width / 2.0, 180.0 - height / 2.0, cx + width / 2.0, 180.0 + height / 2.0)
    return Detection(box, box[3], score, cls, False)


def test_class_stabilizer_suppresses_single_frame_class_flicker_and_hysteresis():
    stabilizer = ClassStabilizer({"lambda": 0.8, "switch_ratio": 1.3})
    assert stabilizer.update(11, 1, 0.9, 0.04)[0] == 1
    assert stabilizer.update(11, 2, 0.9, 0.04)[0] == 1  # One noisy van frame cannot flip a car.
    assert stabilizer.update(11, 1, 0.9, 0.04)[0] == 1
    stable_cls, _ = stabilizer.update(11, 2, 0.9, 0.04)
    assert stable_cls == 1
    q_before_switch = stabilizer.scores_for(11)
    assert q_before_switch[2] < 1.3 * q_before_switch[1]
    stable_cls, class_conf = stabilizer.update(11, 2, 0.9, 0.04)
    assert stable_cls == 2
    q = stabilizer.scores_for(11)
    assert q is not None
    assert class_conf == pytest.approx(q.max() / q.sum())


def test_tracker_keeps_id_through_small_detection_jitter():
    tracker = VehicleTracker(_tracker_cfg())
    frame_hw = (360, 640)
    outputs = []
    for idx, center in enumerate((200, 203, 198, 202, 199)):
        outputs = tracker.step([_det(center)], 1 / 30, idx / 30, frame_hw)
    assert [item["track_id"] for item in outputs] == [1]
    assert tracker._tracks[1].hits == 5


def test_two_same_class_vehicles_cross_without_swapping_ids():
    tracker = VehicleTracker(_tracker_cfg())
    frame_hw = (360, 1000)
    trajectory = [(200, 800)] * 3 + [
        (200 + 25 * step, 800 - 25 * step) for step in range(1, 17)
    ]
    for idx, (left_to_right, right_to_left) in enumerate(trajectory):
        # Reverse detection order after the tracks have been initialized.
        centers = [left_to_right, right_to_left] if idx % 2 == 0 else [right_to_left, left_to_right]
        tracker.step([_det(cx) for cx in centers], 0.1, idx * 0.1, frame_hw)
    id1_center = float((tracker._tracks[1].last_obs[0] + tracker._tracks[1].last_obs[2]) / 2.0)
    id2_center = float((tracker._tracks[2].last_obs[0] + tracker._tracks[2].last_obs[2]) / 2.0)
    assert id1_center == pytest.approx(600.0)
    assert id2_center == pytest.approx(400.0)


def test_class_penalty_keeps_car_and_motorcycle_id_assignments_when_boxes_overlap():
    tracker = VehicleTracker(_tracker_cfg())
    frame_hw = (360, 800)
    # Two detections occupy the same box. Class-aware pair scores must keep
    # the existing car/motorcycle IDs even when detector order is reversed.
    tracker.step([_det(400, cls=1), _det(400, cls=0)], 0.1, 0.0, frame_hw)
    tracker.step([_det(400, cls=0), _det(400, cls=1)], 0.1, 0.1, frame_hw)
    tracker.step([_det(400, cls=1), _det(400, cls=0)], 0.1, 0.2, frame_hw)
    assert tracker._tracks[1].stable_cls_id == 1
    assert tracker._tracks[1].raw_cls_id == 1
    assert tracker._tracks[2].stable_cls_id == 0
    assert tracker._tracks[2].raw_cls_id == 0


def test_base_min_rejects_an_ocm_supported_but_weak_overlap_pair():
    tracker = VehicleTracker(_tracker_cfg(base_min=0.15, match_thresh=0.24, min_hits=3))
    tracker.step([_det(200)], 0.1, 0.0, (360, 640))
    tracker._b_iou = lambda *_args: 0.10
    tracker._ocm = lambda *_args: 1.0
    tracker.step([_det(200)], 0.1, 0.1, (360, 640))
    # Pair score is 0.10 + 0.15*1.0 = 0.25, enough by match_thresh,
    # while its base overlap remains below base_min. The tentative ID dies.
    assert 1 not in tracker._tracks
    assert list(tracker._tracks) == [2]


@pytest.mark.parametrize("fps", [10, 15, 30])
def test_confirmed_track_destruction_uses_elapsed_seconds_at_all_fps(fps):
    tracker = VehicleTracker(_tracker_cfg())
    frame_hw = (360, 640)
    for idx in range(3):
        tracker.step([_det(200)], 1 / fps, idx / fps, frame_hw)
    assert tracker._tracks[1].confirmed

    killed_at = None
    for idx in range(3, fps + 5):
        tracker.step([], 1 / fps, idx / fps, frame_hw)
        if 1 not in tracker._tracks:
            killed_at = idx
            break
    assert killed_at is not None
    age_at_kill = (killed_at - 2) / fps
    assert 1.0 < age_at_kill <= 1.0 + 1.0 / fps


def test_unconfirmed_track_is_removed_on_first_m1_miss_and_stride_skip_is_not_a_miss():
    tracker = VehicleTracker(_tracker_cfg())
    tracker.step([_det(200)], 1 / 30, 0.0, (360, 640))
    tracker.step(None, 1 / 30, 1 / 30, (360, 640))
    assert 1 in tracker._tracks
    assert tracker._tracks[1].hits == 1
    assert not tracker._tracks[1].fresh_detection
    tracker.step([_det(201)], 1 / 30, 2 / 30, (360, 640))
    assert list(tracker._tracks) == [1]
    assert tracker._tracks[1].hits == 2
    tracker.step([], 1 / 30, 3 / 30, (360, 640))
    assert 1 not in tracker._tracks


def _patch_flow(monkeypatch, *, delta=(4.0, -2.0)):
    points = np.asarray(
        [[[20, 20]], [[40, 20]], [[60, 20]], [[80, 20]], [[20, 40]], [[40, 40]],
         [[60, 40]], [[80, 40]], [[20, 60]], [[40, 60]], [[60, 60]], [[80, 60]],
         [[100, 20]], [[100, 40]], [[100, 60]], [[120, 20]]],
        dtype=np.float32,
    )
    monkeypatch.setattr(
        "edge_alpr.tracking.cmc.cv2.goodFeaturesToTrack",
        lambda *_args, **_kwargs: points.copy(),
    )
    monkeypatch.setattr(
        "edge_alpr.tracking.cmc.cv2.calcOpticalFlowPyrLK",
        lambda _prev, _curr, prev_pts, *_args, **_kwargs: (
            prev_pts + np.asarray(delta, dtype=np.float32),
            np.ones((len(prev_pts), 1), dtype=np.uint8),
            None,
        ),
    )


@pytest.mark.parametrize("mode", ["off", "translation", "similarity"])
def test_cmc_supports_all_modes_with_synthetic_flow(monkeypatch, mode):
    if mode != "off":
        _patch_flow(monkeypatch)
    if mode == "similarity":
        monkeypatch.setattr(
            "edge_alpr.tracking.cmc.cv2.estimateAffinePartial2D",
            lambda *_args, **_kwargs: (
                np.asarray([[1.02, 0.0, 4.0], [0.0, 1.02, -2.0]], dtype=np.float32),
                np.ones((16, 1), dtype=np.uint8),
            ),
        )
    cmc = CameraMotionCompensator({"mode": mode, "max_width": 480}, hood_cutoff_ratio=0.9)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    assert np.allclose(cmc.estimate(frame, []), np.eye(2, 3))
    transform = cmc.estimate(frame, [])
    if mode == "off":
        assert np.allclose(transform, np.eye(2, 3))
    elif mode == "translation":
        assert np.allclose(transform, [[1.0, 0.0, 4.0], [0.0, 1.0, -2.0]])
    else:
        assert np.allclose(transform, [[1.02, 0.0, 4.0], [0.0, 1.02, -2.0]])
    assert cmc.cmc_fail_count == 0


def test_cmc_failure_returns_identity_increments_counter_and_masks_hood_and_vehicles(monkeypatch):
    cmc = CameraMotionCompensator({"mode": "translation", "max_width": 480}, hood_cutoff_ratio=0.7)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    cmc.estimate(frame, [])
    monkeypatch.setattr("edge_alpr.tracking.cmc.cv2.goodFeaturesToTrack", lambda *_a, **_k: None)
    transform = cmc.estimate(frame, [])
    assert transform == pytest.approx(np.eye(2, 3))
    assert cmc.cmc_fail_count == 1

    mask = cmc._background_mask((100, 200), (100, 200), [(50.0, 20.0, 100.0, 60.0)])
    assert mask[10, 10] == 255
    assert np.all(mask[70:, :] == 0)
    assert mask[30, 60] == 0  # Vehicle box expanded by 8% is excluded.
    assert mask[30, 45] == 255


def _priority_track(track_id, *, vehicle_class="car", y2=800.0, fresh=True, miss_streak=0):
    return {
        "track_id": track_id,
        "box_xyxy": (400.0, 200.0, 600.0, 700.0),
        "vehicle_class": vehicle_class,
        "fresh_detection": fresh,
        "time_since_update_sec": 0.0 if fresh else 0.1,
        "y2_raw": y2,
        "miss_streak": miss_streak,
    }


def test_priority_uses_raw_bottom_skips_coast_and_applies_class_specific_cooldown():
    selector = PrioritySelector({
        "k": 2,
        "min_box_w_ratio": 0.08,
        "min_box_h_ratio": 0.08,
        "max_consecutive_misses": {"motorcycle": 6, "car": 10},
        "retry_cooldown_sec": 1.0,
        "miss_streak_decay": 0.5,
        "weights": {"y2": 0.5, "area": 0.35, "center": 0.15},
    })
    raw_bottom = _priority_track(1, y2=900.0)
    low_bottom = _priority_track(2, y2=700.0)
    coast = _priority_track(3, y2=1000.0, fresh=False)
    selected = selector.select_top_k([raw_bottom, low_bottom, coast], set(), set(), 0.0, (1000, 1000))
    assert [track["track_id"] for track, _ in selected] == [1, 2]
    expected = 0.5 * 0.9 + 0.35 * np.sqrt(0.1) + 0.15 * 1.0
    assert selected[0][1] == pytest.approx(expected)
    assert all(track["track_id"] != 3 for track, _ in selected)

    motorcycle = _priority_track(4, vehicle_class="motorcycle", miss_streak=6)
    car = _priority_track(5, vehicle_class="car", miss_streak=6)
    selected = selector.select_top_k([motorcycle, car], set(), set(), 2.0, (1000, 1000))
    assert [track["track_id"] for track, _ in selected] == [5]
    assert motorcycle["miss_streak"] == 3  # Decayed on cooldown entry.
    assert selector.select_top_k([motorcycle], set(), set(), 2.5, (1000, 1000)) == []


def test_roi_job_records_priority_computed_from_y2_raw(config_dir):
    from edge_alpr.runtime.pipeline import AlprPipeline

    config = load_config(config_dir)
    pipeline = AlprPipeline(config)
    frame = np.zeros((500, 500, 3), dtype=np.uint8)
    detection = Detection((100.0, 100.0, 300.0, 350.0), 450.0, 0.9, 1, False)

    class Detector:
        def preprocess(self, image):
            return np.zeros((1, 3, 384, 640), dtype=np.float32), LetterboxInfo(
                384.0 / image.shape[0], 128.0, 0.0, image.shape[:2], (384, 640)
            )

        def decode(self, raw, lb):
            return [detection]

    class Backend:
        def run(self, tensor):
            return np.zeros((1,), dtype=np.float32)

    class Processor:
        def __init__(self):
            self.jobs = []

        def process_batch(self, jobs):
            self.jobs = list(jobs)
            return []

    processor = Processor()
    pipeline.set_components(detector=Detector(), m1_backend=Backend(), plate_processor=processor)
    pipeline.run_single_image(frame)
    assert len(processor.jobs) == 1
    job = processor.jobs[0]
    expected = 0.5 * 0.9 + 0.35 * np.sqrt((200.0 * 250.0) / (500.0 * 500.0)) + 0.15 * 0.8
    assert job.s_prio == pytest.approx(expected)
    assert job.vehicle_y2_raw == 450.0
