from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from edge_alpr.config import ConfigError, load_config
from edge_alpr.pipeline import FullFrameTrafficPipeline, _tile_boxes, create_pipeline
from edge_alpr.plate.rules import correct_vn_ocr_confusion, validate_vn_plate
from edge_alpr.plate.voting import PlateVoteAggregator
from edge_alpr.tracking.plate_tracker import FullFramePlateTracker, PlateSighting
from edge_alpr.types import Detection, PlateObservation


def test_old_config_defaults_and_case_insensitive_mode(tmp_path):
    cfg = load_config().inference
    defaults = cfg.pop("fullframe")
    path = tmp_path / "old.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf8")
    loaded = load_config(path, "configs/plate_rules.yaml", cli_overrides={"app": {"mode": "TRAFFIC_FULLFRAME"}})
    assert loaded.inference["app"]["mode"] == "traffic_fullframe"
    assert loaded.inference["fullframe"] == defaults


@pytest.mark.parametrize("key,value", [
    ("grid_cols", 0), ("grid_rows", True), ("tile_overlap", 0.8), ("y_start_ratio", 0.9),
    ("scan_interval", 0), ("lock_min_votes", 1.5),
])
def test_fullframe_config_bounds(key, value):
    with pytest.raises(ConfigError, match=key):
        load_config(cli_overrides={"fullframe": {key: value}})


@pytest.mark.parametrize("text,expected,corrected", [
    ("505189780", "50S189780", True), ("S0A12O45", "50A12045", True),
    ("50BD12O45", "50BD12045", True), ("50A12345", "50A12345", False),
    ("80NG44102", "80NG44102", False), ("8D441NG02", "8D441NG02", False),
    ("300XQ", "300XQ", False),
])
def test_positional_correction(text, expected, corrected):
    assert correct_vn_ocr_confusion(text) == (expected, corrected)


def test_correction_gates_and_cascade_vote_weight():
    rules = load_config().plate_rules
    assert not validate_vn_plate("505189780", {**rules, "ocr_confusion_correction": {"enabled": False}}).valid
    assert not validate_vn_plate("105189780", rules).valid  # Unknown corrected province.
    voter = PlateVoteAggregator({}, {**rules, "ocr_confusion_correction": {"enabled": True, "mult": 0.6}})
    def vote(text, ts):
        obs = PlateObservation(clean_text=text, ocr_conf_mean=1.0, ocr_conf_min=1.0, sharpness=100)
        return voter.update(1, obs, ts, "motorcycle")
    assert vote("505189780", 0.0).vote_score == pytest.approx(0.6)
    status = vote("50S189780", 0.5)
    assert (status.plate_text, status.votes, status.vote_score) == ("50S189780", 2, 1.6)


def test_tiles_cover_only_monitored_band_and_overlap():
    cfg = load_config().inference["fullframe"]
    coverage = np.zeros((101, 203), dtype=int)
    tiles = _tile_boxes(coverage.shape, cfg)
    assert len(tiles) == 12
    for x1, y1, x2, y2 in tiles:
        coverage[y1:y2, x1:x2] += 1
    assert not coverage[:14].any() and coverage[14:].min() == 1 and coverage.max() > 1


def test_tracker_matches_one_to_one_and_ranks_text_by_accumulated_weight():
    config = load_config()
    tracker = FullFramePlateTracker(config.inference["fullframe"], config.plate_rules)
    def sighting(x, text, sharpness):
        box = Detection((x, 8, x + 20, 20), 0.9, 0)
        return PlateSighting(box, validate_vn_plate(text, config.plate_rules), 1.0, sharpness)
    left = sighting(1, "50A12345", 10)
    right = sighting(70, "50B12345", 500)
    first, second = tracker.update([left, right], 0, (40, 120))
    assert first.vote_score == 0.5 and second.vote_score == 2.0
    # Reverse detector order, and switch the left reading to a higher-weight candidate.
    left = sighting(2, "50C12345", 150)
    first2, second2 = tracker.update([right, left], 0.2, (40, 120))
    assert (first2.track_id, first2.plate_text, first2.votes) == (first.track_id, "50C12345", 1)
    assert (second2.track_id, second2.votes, second2.is_locked) == (second.track_id, 2, True)
    assert not first2.is_locked


def _sighting(box, text="50A12345", confidence=1.0):
    detection = Detection(box, 0.9, 0)
    return PlateSighting(detection, validate_vn_plate(text), confidence, 100.0)


@pytest.mark.parametrize("box", [(4, 8, 4, 20), (4, 8, 24, 8), (4, 8, 4, 8)])
def test_degenerate_plate_matching_has_finite_cost(box):
    config = load_config()
    tracker = FullFramePlateTracker(config.inference["fullframe"], config.plate_rules)
    with np.errstate(divide="raise", invalid="raise"):
        first, = tracker.update([_sighting(box)], 0.0, (50, 120))
        again, = tracker.update([_sighting(box)], 0.1, (50, 120))
    assert again.track_id == first.track_id and again.votes == 2


@pytest.mark.parametrize("shift,same_id", [(90, True), (91, False)])
def test_plate_center_distance_gate_for_small_boxes(shift, same_id):
    config = load_config()
    tracker = FullFramePlateTracker(config.inference["fullframe"], config.plate_rules)
    # 16 x 12 has a diagonal of 20. Both translations have zero overlap.
    first, = tracker.update([_sighting((0, 8, 16, 20))], 0, (50, 120))
    tracks = tracker.update([_sighting((shift, 8, shift + 16, 20))], 0.5, (50, 120))
    fresh, = [track for track in tracks if not track.is_coasting]
    assert (fresh.track_id == first.track_id) == same_id


@pytest.mark.parametrize("overrides,threshold", [({}, 0.50), ({"min_ocr_conf_mean": 0.8}, 0.8)])
def test_ocr_quality_gate_discards_low_confidence_votes(overrides, threshold):
    config = load_config()
    cfg = {**config.inference["fullframe"], "lock_min_avg_score": 0.4, **overrides}
    tracker = FullFramePlateTracker(cfg, config.plate_rules)
    box = (10, 5, 30, 15)
    for ts, conf in enumerate([threshold - 0.01, threshold - 0.01, threshold, threshold]):
        track, = tracker.update([_sighting(box, confidence=conf)], ts, (50, 120))
        candidate = tracker.tracks[track.track_id].candidates.get("50A12345")
        assert (candidate.count if candidate else 0) == max(0, ts - 1)
        if ts == 3:
            assert track.votes == 2
        assert track.is_locked == (ts == 3)


@pytest.mark.parametrize("overrides,expected_lock", [({}, 4), ({"lock_margin_ratio": 1.8}, 5)])
def test_close_candidates_require_a_weight_margin(overrides, expected_lock):
    config = load_config()
    cfg = {**config.inference["fullframe"], "lock_min_avg_score": 0.55, **overrides}
    tracker = FullFramePlateTracker(cfg, config.plate_rules)
    box = (10, 5, 30, 15)
    # A reaches 1.2 points. B then goes from 1.5 to 2 to 2.5 points.
    votes = [("A", .7), ("B", 1.), ("A", .5), ("B", .5), ("B", .5), ("B", .5)]
    for i, (series, confidence) in enumerate(votes):
        track, = tracker.update([_sighting(box, f"50{series}12345", confidence)], i, (50, 120))
        assert track.is_locked == (i >= expected_lock)
    assert track.plate_text == "50B12345"


def test_min_ocr_width_preserves_small_detection_and_skips_its_crop(monkeypatch):
    loaded = load_config(cli_overrides={"app": {"mode": "traffic_fullframe"}})
    supplied = []
    def recognize(crops):
        supplied.extend(crops)
        return [("50A12345", .95, .9) for _ in crops]
    pipeline = create_pipeline(loaded.inference, loaded.plate_rules, plate_detector=SimpleNamespace(),
                               plate_recognizer=SimpleNamespace(recognize_batch=recognize))
    dets = [Detection((10, 4, 69, 22), .9, 0), Detection((90, 5, 150, 25), .9, 0)]
    monkeypatch.setattr(pipeline, "_detect_plates", lambda frame: dets)
    monkeypatch.setattr("edge_alpr.pipeline.compute_plate_sharpness", lambda *a, **kw: 100)
    frame = np.zeros((64, 180, 3), np.uint8)
    observations = pipeline._scan(frame, 0)
    assert len(supplied) == 1 and len(observations) == 2
    assert observations[0].reading is None and observations[1].reading.valid
    pipeline.shutdown()


def test_tiled_pipeline_without_m1_scan_interval_fast_lock_and_ttl(monkeypatch):
    loaded = load_config(cli_overrides={
        "app": {"mode": "traffic_fullframe"}, "dispatcher": {"max_plate_batch": 1},
        "fullframe": {"grid_cols": 2, "grid_rows": 1, "tile_overlap": 0.35, "min_ocr_width_px": 16,
                      "y_start_ratio": 0.2, "scan_interval": 4, "lock_min_avg_score": 0.8},
    })
    frame = np.zeros((100, 200, 3), np.uint8)
    frame[..., 0] = np.arange(200)  # Let the M2 stub read tile origin in source pixels.
    frame[..., 1] = np.arange(100)[:, None]
    tile_calls, ocr_calls = [], []
    dx, layout, sharpness, text = 0, 1, 100, "505189780"

    def detect_tiles(rois):
        assert len(rois) == 1
        x, y = map(int, rois[0][0, 0, :2])
        tile_calls.append((x, y))
        return [[Detection((86 + dx - x, 48 - y, 106 + dx - x, 56 - y), 0.8, layout)]]

    def read(crops):
        ocr_calls.append(crops[0][1])
        return [SimpleNamespace(clean_text=text, raw_text=text, conf_mean=.95, conf_min=.8)]

    monkeypatch.setattr("edge_alpr.pipeline.VehicleDetector", lambda *a: pytest.fail("loaded M1"))
    monkeypatch.setattr("edge_alpr.pipeline.compute_plate_sharpness", lambda *a, **kw: sharpness)
    pipeline = create_pipeline(
        loaded.inference, loaded.plate_rules, plate_detector=SimpleNamespace(detect_batch=detect_tiles),
        plate_recognizer=SimpleNamespace(recognize_batch=read),
    )
    assert isinstance(pipeline, FullFrameTrafficPipeline) and pipeline.vehicle_detector is None
    first = pipeline.process_frame(frame, 0)
    assert set(first.timing_ms) == {"reader", "tracker", "total"}
    track, = first.tracks
    assert track.vehicle_class == "motorcycle" and track.vehicle_box_xyxy is None
    assert (track.votes, track.is_locked, track.plate_text) == (1, True, "50S189780")
    np.testing.assert_array_equal(track.plate_box_xyxy, [86, 48, 106, 56])
    assert len(tile_calls) == 2 and len(ocr_calls) == 1
    assert pipeline.process_frame(frame, 0.1).tracks == []
    dx = 2
    second, = pipeline.process_frame(frame, 0.2, sync=True).tracks
    assert second.track_id == track.track_id and second.votes == 2
    np.testing.assert_allclose(second.plate_box_xyxy, [87.3, 48, 107.3, 56])
    pipeline.process_frame(frame, 0.3)
    assert not pipeline.process_frame(frame, 3.0).tracks and not pipeline.tracker.tracks
    layout, text = 0, "50A12345"
    single, = pipeline.process_image(frame).tracks
    assert single.vehicle_class == "car" and single.is_locked
    sharpness = 24
    unread, = pipeline.process_image(frame).tracks
    assert unread.vehicle_class == "unknown" and not unread.is_locked
    pipeline.shutdown()
    with pytest.raises(RuntimeError, match="shutdown"):
        pipeline.process_frame(frame)


@pytest.mark.parametrize("text,layout,mean,minimum,sharp,locked,display", [
    ("59D1956", 1, .99, .99, 100, False, None),
    ("50L2058", 1, .99, .99, 100, False, None),
    ("50S189780", 1, .70, .63, 100, False, "50S189780"),
    ("50S189780", 1, .85, .69, 100, False, "50S189780"),
    ("50S189780", 1, .84, .71, 100, False, "50S189780"),
    ("50S189780", 1, .85, .70, 24, False, "50S189780"),
    ("50S189780", 1, .85, .70, 25, True, "50S189780"),
    ("59D1956", 0, .95, .80, 100, True, "59D1956"),
])
def test_layout_and_first_vote_gates(text, layout, mean, minimum, sharp, locked, display):
    cfg = load_config()
    tracker = FullFramePlateTracker(cfg.inference["fullframe"], cfg.plate_rules)
    plate = Detection((0, 0, 30, 15), .9, layout)
    sighting = PlateSighting(plate, validate_vn_plate(text), mean, sharp, minimum)
    track, = tracker.update([sighting], 0, (100, 100))
    assert (track.is_locked, track.plate_text) == (locked, display)
    if display is None:
        for ts in (1, 2, 3):
            track, = tracker.update([sighting], ts, (100, 100))
            assert not track.is_locked and track.votes == 0


def test_prediction_preserves_ids_through_crossing_and_missed_scan():
    cfg = load_config()
    tracker = FullFramePlateTracker(cfg.inference["fullframe"], cfg.plate_rules)
    def observation(x):
        return _sighting((x, 5, x + 16, 15), text="")
    first, second = tracker.update([observation(10), observation(210)], 0, (50, 300))
    tracker.update([observation(65), observation(155)], .5, (50, 300))
    assert tracker.update([], 1, (50, 300)) == []
    tracks = tracker.update([observation(45), observation(175)], 1.5, (50, 300))
    assert [(t.track_id, t.observed_plate_box_xyxy[0]) for t in tracks] == [
        (first.track_id, 175), (second.track_id, 45)]


def test_square_layout_revokes_incompatible_earlier_lock():
    cfg = load_config()
    tracker = FullFramePlateTracker(cfg.inference["fullframe"], cfg.plate_rules)
    box = (20, 10, 40, 18)
    reading = validate_vn_plate("59D1956")
    one = PlateSighting(Detection(box, .9, 0), reading, .95, 100, .92)
    two = PlateSighting(Detection(box, .9, 1), reading, .95, 100, .92)
    first, = tracker.update([one], 0.0, (50, 120))
    second, = tracker.update([two], 0.1, (50, 120))
    assert first.is_locked and second.track_id == first.track_id
    assert not second.is_locked and second.plate_text is None


def test_two_line_ppocr_has_ten_gray_columns_between_rows():
    from edge_alpr.plate.unwrap import unwrap_two_line_plate

    crop = np.zeros((40, 80, 3), dtype=np.uint8)
    crop[20:] = 255
    image, _ = unwrap_two_line_plate(crop)
    assert image.shape == (48, 224, 3)
    np.testing.assert_array_equal(image[:, 107:117], np.full((48, 10, 3), 114, np.uint8))
    assert not np.all(image[:, 106] == 114) and not np.all(image[:, 117] == 114)
    lpr, _ = unwrap_two_line_plate(crop, target_hw=(24, 94))
    assert lpr.shape == (24, 94, 3) and not np.all(lpr[:, 47] == 114)


def test_fullframe_higher_quality_reading_corrects_first_lock():
    cfg = load_config()
    tracker = FullFramePlateTracker(cfg.inference["fullframe"], cfg.plate_rules)
    plate = Detection((10, 5, 35, 25), .94, 1)
    def scan(text, sharpness, timestamp):
        reading = PlateSighting(plate, validate_vn_plate(text), .90, sharpness, .80)
        result, = tracker.update([reading], timestamp, (50, 120))
        return result

    first = scan("50S189780", 60, 0)
    weak = scan("50S189781", 61, .1)
    better = scan("50S189781", 120, .2)
    assert first.is_locked and weak.plate_text == first.plate_text and weak.snapshot_score is None
    assert better.track_id == first.track_id and better.is_locked
    assert better.plate_text == "50S189781" and better.snapshot_score > first.snapshot_score
