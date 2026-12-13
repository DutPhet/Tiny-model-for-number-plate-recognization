"""Step 3B tests for weighted plate voting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from edge_alpr.plate.voting import PlateVoteAggregator
from edge_alpr.types import PlateObservation


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def configs() -> tuple[dict, dict]:
    with (ROOT / "configs" / "config.yaml").open(encoding="utf-8") as stream:
        app = yaml.safe_load(stream)
    with (ROOT / "configs" / "plate_rules.yaml").open(encoding="utf-8") as stream:
        rules = yaml.safe_load(stream)
    return app, rules


def _obs(
    track_id: int,
    ts: float,
    text: str = "30K12345",
    *,
    mean: float | None = 0.95,
    minimum: float | None = 0.90,
    sharpness: float | None = 100.0,
    layout: str | None = "plate_1line",
) -> PlateObservation:
    return PlateObservation(
        track_id=track_id,
        ts=ts,
        raw_text=text,
        clean_text=text,
        ocr_conf_mean=mean,
        ocr_conf_min=minimum,
        sharpness=sharpness,
        plate_layout=layout,
    )


def _voter(configs: tuple[dict, dict], **overrides: object) -> PlateVoteAggregator:
    app, rules = configs
    return PlateVoteAggregator({**app["voting"], **overrides}, rules)


@pytest.mark.parametrize(
    ("text", "mean", "sharpness", "expected"),
    [
        ("30K12345", 0.95, 34.9, "quality_gate"),
        ("30K12345", 0.49, 100.0, "quality_gate"),
        ("INVALID", 0.95, 100.0, "no_template"),
        ("80441NG02", 0.95, 100.0, "unsupported_format"),
    ],
)
def test_voting_quality_and_plate_rules_are_returned(configs, text, mean, sharpness, expected):
    voter = _voter(configs)
    status = voter.update(1, _obs(1, 0.0, text, mean=mean, sharpness=sharpness), 0.0, "car")
    assert not status.accepted
    assert status.rejected_reason == expected
    assert status.votes == 0


def test_votes_must_be_independent_and_lock_after_three_good_votes(configs):
    voter = _voter(configs)
    first = voter.update(2, _obs(2, 0.0), 0.0, "car")
    too_soon = voter.update(2, _obs(2, 0.05), 0.05, "car")
    assert first.accepted and first.votes == 1
    assert not too_soon.accepted and too_soon.rejected_reason is None
    assert too_soon.votes == 1

    voter.update(2, _obs(2, 0.10), 0.10, "car")
    third = voter.update(2, _obs(2, 0.20), 0.20, "car")
    assert third.accepted and third.just_locked and third.is_locked
    assert third.votes == 3
    assert third.plate_layout == "plate_1line"
    assert voter.locked_ids == frozenset({2})
    later = voter.update(2, _obs(2, 0.50), 0.50, "car")
    assert later.is_locked and not later.just_locked and not later.accepted


def test_motorcycle_fast_lock_requires_two_independent_confident_votes(configs):
    voter = _voter(configs)
    assert not voter.update(1, _obs(1, 0.0), 0.0, "motorcycle").is_locked
    assert not voter.update(1, _obs(1, 0.04), 0.04, "motorcycle").accepted
    assert voter.update(1, _obs(1, 0.12), 0.12, "motorcycle").just_locked
    for ts in (0.0, 0.12):
        result = voter.update(2, _obs(2, ts, "31M12345", minimum=.72), ts, "motorcycle")
        assert not result.is_locked
    assert voter.update(2, _obs(2, .24, "31M12345", minimum=.72), .24, "motorcycle").just_locked


def test_vote_min_confidence_and_margin_gates_prevent_early_lock(configs):
    voter = _voter(configs)
    for index in range(3):
        status = voter.update(
            3,
            _obs(3, index * 0.11, minimum=0.60),
            index * 0.11,
            "car",
        )
    assert not status.is_locked

    margin_voter = _voter(configs)
    ts = 0.0
    for _ in range(2):
        margin_voter.update(4, _obs(4, ts, "31M12345", mean=0.95), ts, "car")
        ts += 0.11
    for _ in range(3):
        status = margin_voter.update(4, _obs(4, ts, "30K12345", mean=0.90), ts, "car")
        ts += 0.11
    assert not status.is_locked


def test_vehicle_class_prior_halves_moto_old_plate_weight_for_car(configs):
    voter = _voter(configs, lock_min_votes=99)
    car = voter.update(5, _obs(5, 0.0, "29MD11234"), 0.0, "car")
    moto = voter.update(6, _obs(6, 0.0, "29MD11234"), 0.0, "motorcycle")
    assert car.accepted and moto.accepted
    assert car.vote_score == pytest.approx(moto.vote_score * 0.5)


def test_display_hysteresis_and_track_cleanup(configs):
    voter = _voter(configs, lock_min_votes=99)
    voter.update(7, _obs(7, 0.0, "30K12345"), 0.0, "car")
    status = voter.update(7, _obs(7, 0.11, "31M12345", mean=0.96), 0.11, "car")
    assert status.plate_text == "30K12345"
    assert voter.get_state(7).votes == 1
    voter.on_track_removed(7)
    assert voter.get_state(7).plate_text is None

    locked = _voter(configs)
    for index in range(3):
        status = locked.update(8, _obs(8, index * 0.11), index * 0.11, "car")
    assert status.is_locked
    locked.on_track_removed(8)
    assert not locked.is_locked(8)
    assert 8 not in locked.locked_ids


def test_recent_confidence_window_allows_later_clear_reads_to_lock(configs):
    voter = _voter(configs)
    first = voter.update(
        31, _obs(31, 0.0, mean=0.51, minimum=0.50, sharpness=70.0), 0.0, "car"
    )
    assert first.accepted and not first.is_locked
    status = first
    for index in range(1, 8):
        ts = index * 0.11
        status = voter.update(
            31, _obs(31, ts, mean=0.95, minimum=0.90, sharpness=110.0), ts, "car"
        )
        if status.is_locked:
            break
    assert status.is_locked
    assert status.votes >= 3


def test_motorcycle_strong_votes_bypass_old_weak_confidence(configs):
    voter = _voter(configs, lock_min_votes=99, motorcycle_lock_min_votes=2)
    weak = voter.update(
        32, _obs(32, 0.0, mean=0.55, minimum=0.50), 0.0, "motorcycle"
    )
    assert weak.accepted and not weak.is_locked
    voter.update(32, _obs(32, 0.11, mean=0.95, minimum=0.90), 0.11, "motorcycle")
    strong = voter.update(32, _obs(32, 0.22, mean=0.95, minimum=0.90), 0.22, "motorcycle")
    assert strong.just_locked and strong.is_locked


def test_eight_vote_consensus_locks_when_standard_average_thresholds_do_not(configs):
    voter = _voter(configs, lock_min_votes=99)
    status = None
    for index in range(8):
        ts = index * 0.11
        status = voter.update(
            33, _obs(33, ts, mean=0.80, minimum=0.60, sharpness=100.0), ts, "car"
        )
    assert status is not None and status.just_locked and status.is_locked


def test_single_high_quality_read_is_marked_provisional(configs):
    voter = _voter(configs, lock_min_votes=99)
    status = voter.update(34, _obs(34, 0.0, mean=0.95, minimum=0.90, sharpness=90.0), 0.0, "car")
    assert status.accepted and not status.is_locked
    assert status.provisional_ready
    assert 0.0 < status.provisional_score <= 1.0


def test_low_quality_read_is_not_marked_provisional(configs):
    voter = _voter(configs, lock_min_votes=99)
    status = voter.update(35, _obs(35, 0.0, mean=0.60, minimum=0.50, sharpness=40.0), 0.0, "car")
    assert status.accepted and not status.provisional_ready




