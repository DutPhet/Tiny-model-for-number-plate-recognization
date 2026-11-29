"""Focused unit tests for the five plate pipeline modules (§7.2, §3.4)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from edge_alpr.plate.color import PlateColorEstimator, usage_category_from_color
from edge_alpr.plate.ocr import (
    decode_ctc_beam_regex,
    decode_ctc_greedy,
    prepare_ctc_probs,
)
from edge_alpr.plate.ocr_preprocess import _find_split_y, ocr_preprocess
from edge_alpr.plate.rules import (
    TEMPLATE_T1_RE,
    TEMPLATE_T2_RE,
    format_plate_display,
    is_valid_vn_plate,
    normalize_plate_text,
    validate_vn_plate,
)
from edge_alpr.plate.voting import PlateVoteAggregator
from edge_alpr.types import PlateObservation, PLATE_CHARSET


@pytest.fixture
def plate_rules(config_dir: Path) -> dict:
    rules = json.loads((config_dir / "plate_rules.json").read_text(encoding="utf-8"))
    rules["province_check"] = "off"
    return rules


def _probs_for_text(text: str, *, confidence: float = 0.99, steps: int = 1) -> np.ndarray:
    """Make a CTC distribution with a stable, blank-separated target text."""
    classes = len(PLATE_CHARSET) + 1
    rows: list[np.ndarray] = []
    for char in text:
        row = np.full(classes, (1.0 - confidence) / (classes - 1), dtype=np.float32)
        row[PLATE_CHARSET.index(char) + 1] = confidence
        rows.extend([row.copy() for _ in range(steps)])
        blank = np.full(classes, (1.0 - confidence) / (classes - 1), dtype=np.float32)
        blank[0] = confidence
        rows.append(blank)
    return np.stack(rows, axis=0)[None, ...]


def _obs(
    track_id: int,
    ts: float,
    clean: str = "30K12345",
    *,
    mean: float = 0.95,
    minimum: float = 0.90,
    sharpness: float = 100.0,
) -> PlateObservation:
    return PlateObservation(
        track_id=track_id,
        ts=ts,
        plate_box_xyxy=(10.0, 10.0, 80.0, 30.0),
        plate_box_rel=(0.1, 0.2, 0.8, 0.5),
        plate_det_conf=0.95,
        plate_layout="plate_1line",
        raw_text=clean,
        clean=clean,
        ocr_conf_mean=mean,
        ocr_conf_min=minimum,
        sharpness=sharpness,
        plate_color="white",
        rejected_reason=None,
        timing_ms={"queue_wait": 0.1, "m2": 1.0, "unwrap": 0.2, "m3": 1.1, "worker_total": 3.0},
    )


def _voter_config(**overrides) -> dict:
    cfg = {
        "min_len": 6,
        "min_ocr_conf_mean": 0.50,
        "min_sharpness": 35.0,
        "sharp_weight_norm": 100.0,
        "sharp_weight_cap": 2.5,
        "prior_mismatch_mult": 0.5,
        "vote_min_gap_sec": 0.10,
        "max_candidates_per_track": 8,
        "lock_min_votes": 3,
        "lock_avg_mean_thresh": 0.85,
        "lock_avg_min_thresh": 0.70,
        "lock_margin_ratio": 1.5,
        "display_switch_ratio": 1.2,
        "audit_interval_sec": 0.0,
        "audit_unlock_min_votes": 3,
    }
    cfg.update(overrides)
    return cfg


def _vote_n(voter: PlateVoteAggregator, tid: int, plate: str, count: int, *, start: float = 0.0,
            mean: float = 0.95, minimum: float = 0.90, sharpness: float = 100.0):
    event = None
    for i in range(count):
        event = voter.update(
            _obs(tid, start + i * 0.11, plate, mean=mean, minimum=minimum, sharpness=sharpness),
            "car",
        )
    return event


# ---- ocr_preprocess.py -----------------------------------------------------

def test_preprocess_1line_resizes_and_zero_pads_after_normalization():
    crop = np.full((24, 48, 3), 123, dtype=np.uint8)
    prepared = ocr_preprocess(crop, "plate_1line", rec_image_hw=(48, 224))
    assert prepared.shape == (48, 224, 3)
    # Keep-aspect width is 96; the remaining right side is exact zero padding.
    assert np.all(prepared[:, 96:] == 0)
    assert np.all(prepared[:, :96] == 123)


def test_preprocess_2line_uses_sobel_split_band_and_horizontal_join():
    h, w = 60, 120
    gray = np.empty((h, w), dtype=np.uint8)
    stripe = np.tile(np.array([0, 0, 1, 1], dtype=np.uint8), w // 4)
    for y in range(h):
        if 29 <= y <= 31:
            gray[y] = 100
        else:
            base = 170 if y < 29 else 50
            gray[y] = base + (stripe.astype(np.int16) * 2 - 1) * 50
    crop = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    split_y = _find_split_y(crop, 0.40, 0.62)
    assert 24 <= split_y <= 37
    assert abs(split_y - 30) <= 2
    prepared = ocr_preprocess(
        crop, "plate_2line", rec_image_hw=(48, 224), split_band=(0.40, 0.62), split_overlap_px=2
    )
    assert prepared.shape == (48, 224, 3)
    assert prepared.dtype == crop.dtype
    assert prepared[:, :112].mean() > prepared[:, 112:].mean()


# ---- ocr.py ---------------------------------------------------------------

def test_ctc_probs_layout_is_used_directly_and_decodes_greedy():
    probs = _probs_for_text("22K30", steps=2)
    prepared = prepare_ctc_probs(probs, "ctc_probs_NTC")
    assert prepared.dtype == np.float32
    np.testing.assert_array_equal(prepared, probs)
    decoded = decode_ctc_greedy(prepared)
    assert decoded[0][0] == "22K30"
    assert decoded[0][1] == pytest.approx(0.99)
    assert decoded[0][2] == pytest.approx(0.99)


def test_ctc_logits_tnc_transposes_and_softmaxes_in_fp32():
    t, classes = 5, len(PLATE_CHARSET) + 1
    logits = np.full((t, 1, classes), -8.0, dtype=np.float16)
    for step, char in enumerate("30K12"):
        logits[step, 0, PLATE_CHARSET.index(char) + 1] = 8.0
    probs = prepare_ctc_probs(logits, "ctc_logits_TNC")
    assert probs.shape == (1, t, classes)
    assert probs.dtype == np.float32
    np.testing.assert_allclose(probs.sum(axis=-1), 1.0, atol=1e-6)
    assert decode_ctc_greedy(probs)[0][0] == "30K12"


def test_ctc_beam_regex_can_choose_valid_path_below_greedy_argmax():
    # Greedy picks A, while the regex admits only the alternate path B.
    probs = np.zeros((1, 1, 3), dtype=np.float32)
    probs[0, 0] = [0.01, 0.60, 0.39]
    greedy = decode_ctc_greedy(probs, charset="AB")
    beam = decode_ctc_beam_regex(
        probs, charset="AB", beam_width=5, is_valid_fn=lambda text: text == "B"
    )
    assert greedy[0][0] == "A"
    assert beam[0][0] == "B"


# ---- color.py -------------------------------------------------------------

def _hsv_crop(h: int, s: int, v: int, size: tuple[int, int] = (30, 60)) -> np.ndarray:
    hsv = np.full((size[0], size[1], 3), (h, s, v), dtype=np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def test_color_day_classes_and_usage_categories():
    estimator = PlateColorEstimator({})
    assert estimator.estimate_crop(_hsv_crop(0, 0, 220)) == "white"
    assert estimator.estimate_crop(_hsv_crop(25, 220, 220)) == "yellow"
    assert estimator.estimate_crop(_hsv_crop(110, 220, 220)) == "blue"
    assert usage_category_from_color("white") == "DS"
    assert usage_category_from_color("yellow") == "KD"
    assert usage_category_from_color("blue") == "CQ"
    assert usage_category_from_color("red") == "QD"
    assert usage_category_from_color("unknown") is None


def test_color_dark_mean_and_red_hue_wraparound():
    estimator = PlateColorEstimator({})
    # Median bright cluster is above threshold, but whole-crop V mean is below 0.25.
    hsv = np.empty((100, 100, 3), dtype=np.uint8)
    hsv[:40] = (0, 255, 0)
    hsv[40:] = (0, 255, 70)
    dark_mean_crop = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert estimator.estimate_crop(dark_mean_crop) == "unknown"
    assert estimator.estimate_crop(_hsv_crop(0, 255, 220)) == "red"
    assert estimator.estimate_crop(_hsv_crop(179, 255, 220)) == "red"


def test_color_track_uses_sharpness_weighted_majority_and_single_shot_threshold():
    estimator = PlateColorEstimator({"min_samples": 3, "min_samples_single_shot": 1})
    estimator.update_track(4, "white", 10.0)
    estimator.update_track(4, "white", 10.0)
    estimator.update_track(4, "yellow", 100.0)
    estimator.update_track(4, "unknown", 1000.0)
    assert estimator.track_color(4) == "yellow"
    assert estimator.track_color(99) == "unknown"
    assert estimator.track_color(99, single_shot=True) == "unknown"
    estimator.update_track(99, "blue", 1.0)
    assert estimator.track_color(99, single_shot=True) == "blue"
    estimator.on_track_removed(4)
    assert estimator.track_color(4) == "unknown"


# ---- rules.py -------------------------------------------------------------

def test_positive_plate_csv_normalization_validity_and_display(repo_root: Path, plate_rules: dict):
    path = repo_root / "tests" / "data" / "plates_positive.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    assert len(rows) >= 14
    for row in rows:
        clean = normalize_plate_text(row["raw"])
        assert clean == row["clean"]
        assert is_valid_vn_plate(clean, plate_rules), row
        assert format_plate_display(clean, row["vehicle_class"]) == row["expected_display"], row


def test_negative_plate_csv_reasons_and_foreign_precedes_templates(repo_root: Path, plate_rules: dict):
    path = repo_root / "tests" / "data" / "plates_negative.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    assert len(rows) >= 18
    for row in rows:
        rules = {**plate_rules, "province_check": row["province_check"]}
        reason = validate_vn_plate(row["clean"], rules)
        assert reason == row["expected_reason"], row
        assert not is_valid_vn_plate(row["clean"], rules), row

    foreign_t1_collision = "80NG44102"
    assert TEMPLATE_T1_RE.fullmatch(foreign_t1_collision)
    assert validate_vn_plate(foreign_t1_collision, plate_rules) == "unsupported_format"


def test_ambiguous_eight_digit_pattern_and_md_display_rules(plate_rules: dict):
    ambiguous = "29B11234"
    assert TEMPLATE_T1_RE.fullmatch(ambiguous)
    assert TEMPLATE_T2_RE.fullmatch(ambiguous)
    assert format_plate_display(ambiguous, "motorcycle", plate_rules) == "29-B1 1234"
    assert format_plate_display(ambiguous, "car", plate_rules) == "29B-112.34"
    assert format_plate_display(ambiguous, "three_wheeler", plate_rules) == "29B-112.34"
    for vehicle_class in ("motorcycle", "car", "truck", "three_wheeler"):
        assert format_plate_display("29MD11234", vehicle_class, plate_rules) == "29-MD1 1234"


# ---- voting.py ------------------------------------------------------------

def test_voter_locks_only_after_three_independent_votes():
    voter = PlateVoteAggregator(_voter_config(), {"province_check": "off"})
    assert voter.update(_obs(1, 0.0), "car") is None
    assert voter.update(_obs(1, 0.05), "car") is None
    assert voter.update(_obs(1, 0.11), "car") is None
    event = voter.update(_obs(1, 0.22), "car")
    assert event is not None
    assert 1 in voter.locked_ids
    assert voter.get_locked_text(1) == "30K12345"


def test_voter_duplicate_observation_does_not_add_weight_or_independent_vote():
    voter = PlateVoteAggregator(_voter_config(), {"province_check": "off"})
    voter.update(_obs(1, 0.0), "car")
    state = voter._tracks[1]
    before = state.candidates["30K12345"].total_weight
    voter.update(_obs(1, 0.05), "car")
    after = state.candidates["30K12345"].total_weight
    assert after == pytest.approx(before)
    assert state.candidates["30K12345"].votes == 1


@pytest.mark.parametrize(
    ("means", "mins", "expected_lock"),
    [
        ([0.80, 0.80, 0.80], [0.80, 0.80, 0.80], False),  # avg_mean < .85
        ([0.95, 0.95, 0.95], [0.60, 0.60, 0.60], False),  # avg_min < .70
        ([0.95, 0.95, 0.95], [0.90, 0.90, 0.90], True),
    ],
)
def test_voter_lock_confidence_mean_and_min_gates(means, mins, expected_lock):
    voter = PlateVoteAggregator(_voter_config(), {"province_check": "off"})
    event = None
    for i, (mean, minimum) in enumerate(zip(means, mins)):
        event = voter.update(_obs(10, i * 0.11, mean=mean, minimum=minimum), "car")
    assert (event is not None) is expected_lock


@pytest.mark.parametrize(
    ("cfg", "plate", "mean", "sharpness"),
    [
        ({"min_len": 9}, "30K12345", 0.95, 100.0),
        ({}, "30K12345", 0.95, 34.9),
        ({}, "30K12345", 0.49, 100.0),
    ],
)
def test_voter_quality_gates_do_not_create_candidates(cfg, plate, mean, sharpness):
    voter = PlateVoteAggregator(_voter_config(**cfg), {"province_check": "off"})
    assert voter.update(_obs(11, 0.0, plate, mean=mean, sharpness=sharpness), "car") is None
    assert 11 not in voter._tracks


def test_voter_class_prior_only_scales_weight_and_foreign_text_never_votes(plate_rules):
    voter = PlateVoteAggregator(
        _voter_config(),
        {
            **plate_rules,
            "province_check": "off",
            "class_template_prior": {"car": ["ONE_LETTER", "TWO_LETTER"], "motorcycle": ["MOTO_OLD"]},
        },
    )
    old_moto_plate = "29B112345"
    assert is_valid_vn_plate(old_moto_plate, {"province_check": "off"})
    voter.update(_obs(12, 0.0, old_moto_plate), "car")
    voter.update(_obs(13, 0.0, old_moto_plate), "motorcycle")
    car_weight = voter._tracks[12].candidates[old_moto_plate].total_weight
    moto_weight = voter._tracks[13].candidates[old_moto_plate].total_weight
    assert car_weight == pytest.approx(moto_weight * 0.5)

    foreign = _obs(14, 0.0, "80NG44102")
    assert voter.update(foreign, "car") is None
    assert 14 not in voter._tracks


def test_voter_margin_gate_then_locks_after_margin_is_satisfied():
    voter = PlateVoteAggregator(_voter_config(), {"province_check": "off"})
    # Two votes for the runner-up leave the top candidate below the 1.5x margin.
    _vote_n(voter, 1, "31M12345", 2, mean=0.95, minimum=0.90, sharpness=100)
    for i in range(3):
        event = voter.update(
            _obs(1, 0.22 + i * 0.11, "30K12345", mean=0.90, minimum=0.85), "car"
        )
    assert event is None
    assert 1 not in voter.locked_ids
    event = voter.update(_obs(1, 0.55, "30K12345", mean=0.90, minimum=0.85), "car")
    assert event is not None
    assert event.plate_text == "30K12345"


def test_voter_duplicate_locked_text_is_rejected_and_unlocks_when_owner_removed():
    voter = PlateVoteAggregator(_voter_config(), {"province_check": "off"})
    event = _vote_n(voter, 1, "30K12345", 3)
    assert event is not None
    duplicate = _obs(2, 0.5, "30K12345")
    assert voter.update(duplicate, "car") is None
    assert duplicate.rejected_reason == "dup_locked_text"
    assert 2 not in voter._tracks or "30K12345" not in voter._tracks[2].candidates
    voter.on_track_removed(1)
    assert voter.get_locked_text(1) is None
    assert 1 not in voter.locked_ids
    voter.update(_obs(2, 0.61, "30K12345"), "car")
    assert "30K12345" in voter._tracks[2].candidates


def test_voter_batch_lock_tie_breaks_by_weight_then_first_vote_time():
    voter = PlateVoteAggregator(_voter_config(), {"province_check": "off"})
    # Same text is independently lock-ready on both live tracks. Track 2 has
    # greater W and should win even though its first vote came later.
    for tid, start, confidence in ((1, 0.0, 0.90), (2, 0.03, 0.96)):
        for i in range(2):
            voter.update(_obs(tid, start + i * 0.11, "30K12345", mean=confidence), "car")
    events = voter.update_batch(
        [
            (_obs(1, 0.25, "30K12345", mean=0.90), "car"),
            (_obs(2, 0.28, "30K12345", mean=0.96), "car"),
        ]
    )
    assert events[0] is None
    assert events[1] is not None
    assert events[1].track_id == 2
    assert 1 not in voter.locked_ids and 2 in voter.locked_ids
    assert voter.get_display_text(1) is None


def test_voter_batch_equal_weight_tie_uses_earlier_first_vote():
    voter = PlateVoteAggregator(_voter_config(), {"province_check": "off"})
    for tid, start in ((1, 0.0), (2, 0.03)):
        for i in range(2):
            voter.update(_obs(tid, start + i * 0.11), "car")
    events = voter.update_batch(
        [
            (_obs(1, 0.25), "car"),
            (_obs(2, 0.28), "car"),
        ]
    )
    assert events[0] is not None
    assert events[0].track_id == 1
    assert events[1] is None
    assert 1 in voter.locked_ids and 2 not in voter.locked_ids


def test_voter_display_hysteresis_compares_current_candidate_weights():
    voter = PlateVoteAggregator(_voter_config(lock_min_votes=100), {"province_check": "off"})
    ts = 0.0
    # Candidate A establishes the display weight at 3.6.
    for _ in range(4):
        voter.update(_obs(5, ts, "30K12345", mean=0.90, sharpness=100.0), "car")
        ts += 0.11
    # Add 0.45 to A: current W=4.05, while this increment is below 1.2x.
    voter.update(_obs(5, ts, "30K12345", mean=0.90, sharpness=50.0), "car")
    ts += 0.11
    assert voter.get_display_text(5) == "30K12345"
    # Candidate B reaches 4.8, above 1.2*stale 3.6 but below 1.2*current A W.
    for _ in range(5):
        voter.update(_obs(5, ts, "31M12345", mean=0.96, sharpness=100.0), "car")
        ts += 0.11
    assert voter.get_display_text(5) == "30K12345"
