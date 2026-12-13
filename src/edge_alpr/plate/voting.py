"""Bộ gom phiếu có trọng số, khóa sớm & duy nhất chuỗi khóa (``PlateVoteAggregator``) (§3.4E).

Mỗi track giữ tối đa ``max_candidates_per_track`` ứng viên có trọng số tích lũy ``W(c)`` cao nhất.
Khóa theo ngưỡng chuẩn, đồng thuận dài hạn hoặc phiếu mạnh xe máy; mọi nhánh đều giữ luật duy nhất chuỗi khóa.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from edge_alpr.plate.rules import normalize_plate_text, validate_vn_plate
from edge_alpr.types import PlateLockEvent, PlateObservation

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class VoteStatus:
    """Immutable snapshot of the displayed or locked plate candidate."""

    plate_text: str | None
    is_locked: bool
    just_locked: bool
    votes: int
    vote_score: float
    plate_layout: str | None
    accepted: bool
    rejected_reason: str | None
    raw_text: str | None = None
    provisional_ready: bool = False
    provisional_score: float = 0.0


class _CandidateStats:
    """Thống kê tích lũy cho một ứng viên chuỗi biển của một track."""

    __slots__ = (
        "text", "total_weight", "votes", "recent_conf_mean", "recent_conf_min",
        "first_vote_ts", "plate_layout", "raw_text", "strong_votes", "best_sharpness",
    )

    def __init__(self, text: str, ts: float, plate_layout: str | None = None) -> None:
        self.text = text
        self.raw_text: str | None = None
        self.total_weight = 0.0
        self.votes = 0
        self.strong_votes = 0
        self.recent_conf_mean: deque[float] = deque(maxlen=8)
        self.recent_conf_min: deque[float] = deque(maxlen=8)
        self.best_sharpness = 0.0
        self.first_vote_ts = ts
        self.plate_layout = plate_layout

    @property
    def avg_conf_mean(self) -> float:
        return sum(self.recent_conf_mean) / len(self.recent_conf_mean) if self.recent_conf_mean else 0.0

    @property
    def avg_conf_min(self) -> float:
        return sum(self.recent_conf_min) / len(self.recent_conf_min) if self.recent_conf_min else 0.0

    def add_quality(self, conf_mean: float, conf_min: float, sharpness: float) -> None:
        self.recent_conf_mean.append(float(conf_mean))
        self.recent_conf_min.append(float(conf_min))
        self.best_sharpness = max(self.best_sharpness, float(sharpness))


class _TrackVotingState:
    """Trạng thái gom phiếu cho một track."""

    __slots__ = ("candidates", "last_vote_ts", "display_text", "display_weight")

    def __init__(self) -> None:
        self.candidates: dict[str, _CandidateStats] = {}
        self.last_vote_ts: float = -1e9
        self.display_text: str | None = None
        self.display_weight: float = 0.0


class PlateVoteAggregator:
    """Quản lý phiếu độc lập, trọng số phiếu, điều kiện khóa và duy nhất chuỗi khóa (§3.4E)."""

    def __init__(self, cfg_voting: Mapping[str, Any], cfg_rules: Mapping[str, Any]) -> None:
        self.cfg = dict(cfg_voting)
        # Older callers pass plate_rules.json, whose validator returned a reason
        # string. Add the modern-schema marker so voting always consumes the
        # structured PlateValidationResult from the single validation source.
        self.plate_rules = dict(cfg_rules)
        if (
            "enabled_templates" in self.plate_rules
            and "foreign_series" not in self.plate_rules
            and "t1_regex" not in self.plate_rules
            and "t2_regex" not in self.plate_rules
        ):
            self.plate_rules["foreign_series"] = self.plate_rules.get(
                "unsupported_series", ["NG", "NN", "CV", "QT"]
            )
        self._locked_ids: set[int] = set()
        # {track_id: locked_text}
        self._locked_text: dict[int, str] = {}
        self._locked_evidence: dict[int, dict[str, Any]] = {}
        # {text: track_id} cho kiểm tra duy nhất chuỗi khóa
        self._text_to_locker: dict[str, int] = {}
        self._tracks: dict[int, _TrackVotingState] = {}
        # Audit state
        self._audit_counters: dict[int, dict[str, Any]] = {}
        self._deferred_lock_ts: dict[int, float] | None = None

    @property
    def locked_ids(self) -> frozenset[int]:
        """Track IDs whose plate has been locked; safe to pass to the scheduler."""
        return frozenset(self._locked_ids)

    def is_locked(self, track_id: int) -> bool:
        """Return whether a track currently has a locked plate."""
        return int(track_id) in self._locked_ids

    # --- Config helpers ---

    def _cfg_float(self, key: str, default: float) -> float:
        return float(self.cfg.get(key, default))

    def _cfg_int(self, key: str, default: int) -> int:
        return int(self.cfg.get(key, default))

    # --- Public API ---

    def get_display_text(self, track_id: int) -> str | None:
        """Trả chuỗi hiển thị hiện tại (trước hoặc sau khóa) (§3.4E)."""
        tid = int(track_id)
        if tid in self._locked_text:
            return self._locked_text[tid]
        state = self._tracks.get(tid)
        return state.display_text if state is not None else None

    def get_locked_text(self, track_id: int) -> str | None:
        """Trả chuỗi khóa, ``None`` nếu chưa khóa."""
        return self._locked_text.get(int(track_id))

    def get_vote_count(self, track_id: int, plate_text: str | None = None) -> int:
        """Return the independent-vote count for the locked/displayed candidate."""
        tid = int(track_id)
        text = plate_text or self._locked_text.get(tid)
        state = self._tracks.get(tid)
        if text is None and state is not None:
            text = state.display_text
        if text is None:
            return 0
        if state is not None and text in state.candidates:
            return int(state.candidates[text].votes)
        evidence = self._locked_evidence.get(tid)
        return int(evidence.get("votes", 0)) if evidence is not None and text == self._locked_text.get(tid) else 0

    def get_lock_evidence(self, track_id: int) -> dict[str, Any] | None:
        """Return a copy of a track's lock evidence, or ``None`` before lock."""
        evidence = self._locked_evidence.get(int(track_id))
        return dict(evidence) if evidence is not None else None

    def is_due_for_audit(self, track_id: int, ts: float) -> bool:
        """Return True if post-lock audit is enabled and interval elapsed (§3.4E)."""
        audit_interval = self._cfg_float("audit_interval_sec", 0.0)
        if audit_interval <= 0.0:
            return False
        tid = int(track_id)
        if tid not in self.locked_ids:
            return False
        audit_state = self._audit_counters.get(tid)
        if audit_state is None:
            evidence = self._locked_evidence.get(tid, {})
            last_ts = float(evidence.get("lock_ts", -1e9))
        else:
            last_ts = float(audit_state.get("last_audit_ts", -1e9))
        return (float(ts) - last_ts) >= audit_interval

    def update(
        self,
        track_id: int | PlateObservation,
        obs: PlateObservation | str | None = None,
        ts: float | None = None,
        vehicle_class: str | None = None,
        *,
        _defer_lock: bool = False,
    ) -> VoteStatus | PlateLockEvent | None:
        """Update a track using the v4.1 status API or the established legacy API.

        The current form is ``update(track_id, observation, ts, vehicle_class)``.
        ``update(observation, vehicle_class)`` remains supported for the runtime
        and the existing batch/audit clients.
        """
        if isinstance(track_id, PlateObservation):
            legacy_class = obs if isinstance(obs, str) else vehicle_class
            if legacy_class is None:
                legacy_class = ""
            return self._update_legacy(track_id, str(legacy_class), _defer_lock=_defer_lock)
        if not isinstance(obs, PlateObservation):
            raise TypeError("obs phải là PlateObservation")
        if ts is None:
            raise TypeError("ts là bắt buộc với API update(track_id, obs, ts, ...)")
        if _defer_lock:
            raise ValueError("_defer_lock chỉ dùng với API legacy/update_batch")
        return self._update_status(int(track_id), obs, float(ts), vehicle_class)

    def _update_legacy(
        self,
        obs: PlateObservation,
        vehicle_class: str,
        *,
        _defer_lock: bool = False,
    ) -> PlateLockEvent | None:
        """Áp quan sát vào bộ gom phiếu và phát ``PlateLockEvent`` nếu đủ điều kiện (§3.4E).

        Returns ``None`` nếu không khóa, hoặc ``PlateLockEvent`` khi vừa khóa.
        """
        tid = int(obs.track_id)
        ts = float(obs.ts)

        # Track đã khóa → bỏ qua (trừ audit)
        if tid in self.locked_ids:
            return self._handle_audit(obs, vehicle_class)

        # Quan sát bị từ chối → không tạo phiếu
        if obs.rejected_reason is not None:
            return None
        if obs.clean is None or obs.ocr_conf_mean is None or obs.sharpness is None:
            return None

        clean = obs.clean

        # Cổng chất lượng (§3.4E)
        min_len = self._cfg_int("min_len", 6)
        min_sharpness = self._cfg_float("min_sharpness", 35.0)
        min_ocr_conf_mean = self._cfg_float("min_ocr_conf_mean", 0.50)

        if len(clean) < min_len:
            return None
        if obs.sharpness < min_sharpness:
            return None
        if obs.ocr_conf_mean < min_ocr_conf_mean:
            return None

        # Kiểm tra is_valid_vn_plate (§3.4E)
        validation = validate_vn_plate(clean, self.plate_rules, vehicle_class)
        if not validation.valid:
            if validation.rejected_reason is not None:
                obs.rejected_reason = validation.rejected_reason
            return None
        clean = validation.clean

        # Luật duy nhất chuỗi khóa: không tạo phiếu nếu text đã bị track khác khóa (§3.4E)
        locker = self._text_to_locker.get(clean)
        if locker is not None and locker != tid:
            obs.rejected_reason = "dup_locked_text"
            logger.debug("dup_locked_text: track %d, clean=%s đã bị track %d khóa", tid, clean, locker)
            return None

        # Đảm bảo track state tồn tại
        if tid not in self._tracks:
            self._tracks[tid] = _TrackVotingState()
        state = self._tracks[tid]

        # Phiếu độc lập: cách phiếu trước ≥ vote_min_gap_sec (§3.4E)
        vote_gap = self._cfg_float("vote_min_gap_sec", 0.10)
        is_independent = (ts - state.last_vote_ts) >= vote_gap
        if not is_independent:
            return None

        # Tính trọng số phiếu (§3.4E)
        prior_mult = (
            1.0 if validation.prior_match
            else self._cfg_float("prior_mismatch_mult", 0.5)
        )
        sharp_norm = self._cfg_float("sharp_weight_norm", 100.0)
        sharp_cap = self._cfg_float("sharp_weight_cap", 2.5)
        w_vote = (
            obs.ocr_conf_mean
            * min(obs.sharpness / sharp_norm, sharp_cap)
            * prior_mult
            * validation.correction_mult
        )

        # Cập nhật ứng viên
        if clean not in state.candidates:
            state.candidates[clean] = _CandidateStats(clean, ts, obs.plate_layout)
        cand = state.candidates[clean]
        cand.raw_text = obs.raw_text
        cand.plate_layout = obs.plate_layout
        cand.total_weight += w_vote
        cand.votes += 1
        cand.add_quality(
            obs.ocr_conf_mean, float(obs.ocr_conf_min or 0.0), float(obs.sharpness)
        )
        if (
            vehicle_class == "motorcycle"
            and clean == normalize_plate_text(obs.raw_text or "")
            and obs.ocr_conf_mean >= 0.90
            and float(obs.ocr_conf_min or 0.0) >= 0.80
        ):
            cand.strong_votes += 1
        state.last_vote_ts = ts

        # Giới hạn số ứng viên (§3.4E)
        max_cands = self._cfg_int("max_candidates", self._cfg_int("max_candidates_per_track", 8))
        if len(state.candidates) > max_cands:
            # Giữ max_cands ứng viên có W cao nhất
            sorted_cands = sorted(state.candidates.values(), key=lambda c: c.total_weight, reverse=True)
            state.candidates = {c.text: c for c in sorted_cands[:max_cands]}

        # Cập nhật chuỗi hiển thị trước khóa (hysteresis 1.2x, §3.4E)
        top = max(state.candidates.values(), key=lambda c: c.total_weight)
        switch_ratio = self._cfg_float("display_switch_ratio", 1.2)
        displayed = state.candidates.get(state.display_text) if state.display_text is not None else None
        displayed_weight = displayed.total_weight if displayed is not None else state.display_weight
        if state.display_text is None or top.text == state.display_text:
            state.display_text = top.text
            state.display_weight = top.total_weight
        elif top.total_weight >= switch_ratio * displayed_weight:
            state.display_text = top.text
            state.display_weight = top.total_weight

        # Kiểm tra điều kiện khóa sớm (§3.4E)
        if _defer_lock and self._deferred_lock_ts is not None:
            self._deferred_lock_ts[tid] = ts
        else:
            event = self._try_lock(tid, state, ts)
            if event is not None:
                return event

        return None

    def _update_status(
        self,
        tid: int,
        obs: PlateObservation,
        ts: float,
        vehicle_class: str | None,
    ) -> VoteStatus:
        """Apply one v4.1 observation and return the complete current status."""
        if tid in self._locked_ids:
            return self._status(tid, accepted=False, rejected_reason=None)
        if obs.rejected_reason is not None:
            return self._status(tid, accepted=False, rejected_reason=str(obs.rejected_reason))

        raw = obs.clean_text or obs.raw_text or ""
        val = validate_vn_plate(raw, self.plate_rules, vehicle_class)
        # The rules adapter in __init__ guarantees the structured v4.1 result.
        if not val.valid:
            return self._status(tid, accepted=False, rejected_reason=val.rejected_reason)

        sharpness = float(obs.sharpness or 0.0)
        conf_mean = float(obs.ocr_conf_mean or 0.0)
        conf_min = float(obs.ocr_conf_min or 0.0)
        min_len = self._cfg_int("min_len", 6)
        if (
            len(val.clean) < min_len
            or sharpness < self._cfg_float("min_sharpness", 35.0)
            or conf_mean < self._cfg_float("min_ocr_conf_mean", 0.50)
        ):
            return self._status(tid, accepted=False, rejected_reason="quality_gate")

        locker = self._text_to_locker.get(val.clean)
        if locker is not None and locker != tid:
            return self._status(tid, accepted=False, rejected_reason="dup_locked_text")

        state = self._tracks.get(tid)
        vote_gap = self._cfg_float("vote_min_gap_sec", 0.10)
        if state is not None and state.last_vote_ts > -1e8 and ts - state.last_vote_ts < vote_gap:
            return self._status(tid, accepted=False, rejected_reason=None)
        if state is None:
            state = self._tracks[tid] = _TrackVotingState()

        prior_mult = (
            1.0 if val.prior_match
            else self._cfg_float("prior_mismatch_mult", 0.5)
        )
        sharp_factor = min(
            sharpness / self._cfg_float("sharp_weight_norm", 100.0),
            self._cfg_float("sharp_weight_cap", 2.5),
        )
        weight = (
            conf_mean * sharp_factor * prior_mult
            * val.correction_mult
        )
        candidate = state.candidates.get(val.clean)
        if candidate is None:
            candidate = state.candidates[val.clean] = _CandidateStats(
                val.clean, ts, obs.plate_layout
            )
        candidate.total_weight += weight
        candidate.raw_text = obs.raw_text
        candidate.votes += 1
        if (
            vehicle_class == "motorcycle"
            and val.clean == normalize_plate_text(raw)
            and conf_mean >= 0.90
            and conf_min >= 0.80
        ):
            candidate.strong_votes += 1
        candidate.add_quality(conf_mean, conf_min, sharpness)
        candidate.plate_layout = obs.plate_layout
        state.last_vote_ts = ts

        max_candidates = max(1, self._cfg_int(
            "max_candidates", self._cfg_int("max_candidates_per_track", 8)
        ))
        if len(state.candidates) > max_candidates:
            keep = sorted(
                state.candidates.values(),
                key=lambda item: (-item.total_weight, -item.votes, item.text),
            )[:max_candidates]
            state.candidates = {item.text: item for item in keep}

        ranked = sorted(
            state.candidates.values(),
            key=lambda item: (-item.total_weight, -item.votes, item.text),
        )
        top = ranked[0]
        current = state.candidates.get(state.display_text or "")
        switch_ratio = self._cfg_float("display_switch_ratio", 1.2)
        if (
            current is None
            or top.text == current.text
            or top.total_weight >= switch_ratio * current.total_weight
        ):
            state.display_text = top.text
            state.display_weight = top.total_weight

        second = ranked[1] if len(ranked) > 1 else None
        second_weight = second.total_weight if second is not None else 0.0
        min_votes = self._cfg_int("lock_min_votes", 3)
        margin_ratio = self._cfg_float("lock_margin_ratio", 1.5)
        margin_ok = second is None or top.total_weight >= margin_ratio * second_weight
        standard_ready = (
            top.votes >= min_votes
            and top.avg_conf_mean >= self._cfg_float("lock_avg_mean_thresh", 0.85)
            and top.avg_conf_min >= self._cfg_float("lock_avg_min_thresh", 0.70)
            and margin_ok
        )
        strong_moto_ready = (
            vehicle_class == "motorcycle"
            and top.strong_votes >= self._cfg_int("motorcycle_lock_min_votes", 2)
            and margin_ok
        )
        consensus_ready = (
            top.votes >= self._cfg_int("consensus_min_votes", 8)
            and top.avg_conf_mean >= self._cfg_float("consensus_avg_mean_thresh", 0.78)
            and top.avg_conf_min >= self._cfg_float("consensus_avg_min_thresh", 0.55)
            and top.total_weight >= self._cfg_float("consensus_margin_ratio", 1.8) * second_weight
        )
        owner = self._text_to_locker.get(top.text)
        unique_ready = owner is None or owner == tid
        lock_ready = unique_ready and (standard_ready or strong_moto_ready or consensus_ready)
        if lock_ready:
            self._lock_candidate(
                tid, state, ts, top, second_weight
            )
            return self._status(tid, accepted=True, rejected_reason=None, just_locked=True)
        return self._status(tid, accepted=True, rejected_reason=None)

    def _status(
        self,
        track_id: int,
        *,
        accepted: bool,
        rejected_reason: str | None,
        just_locked: bool = False,
    ) -> VoteStatus:
        """Build a status snapshot from the locked/display candidate if present."""
        tid = int(track_id)
        is_locked = tid in self._locked_ids
        text = self._locked_text.get(tid) if is_locked else None
        state = self._tracks.get(tid)
        if text is None and state is not None:
            text = state.display_text
        candidate = state.candidates.get(text) if state is not None and text is not None else None
        evidence = self._locked_evidence.get(tid, {}) if is_locked else {}
        provisional_ready = False
        provisional_score = 0.0
        if not is_locked and state is not None and state.candidates:
            ranked = sorted(
                state.candidates.values(),
                key=lambda item: (-item.total_weight, -item.votes, item.text),
            )
            top = ranked[0]
            second_weight = ranked[1].total_weight if len(ranked) > 1 else 0.0
            margin_ok = (
                second_weight <= 0.0
                or top.total_weight >= self._cfg_float("lock_margin_ratio", 1.5) * second_weight
            )
            owner = self._text_to_locker.get(top.text)
            unique_ready = owner is None or owner == tid
            provisional_score = (
                0.40 * top.avg_conf_mean
                + 0.30 * top.avg_conf_min
                + 0.30 * min(top.best_sharpness / 100.0, 1.0)
            )
            provisional_ready = bool(
                top.votes >= 1
                and top.avg_conf_mean >= self._cfg_float("provisional_conf_mean_thresh", 0.88)
                and top.avg_conf_min >= self._cfg_float("provisional_conf_min_thresh", 0.75)
                and top.best_sharpness >= self._cfg_float("provisional_sharpness_thresh", 50.0)
                and margin_ok
                and unique_ready
            )
        votes = candidate.votes if candidate is not None else int(evidence.get("votes", 0))
        score = candidate.total_weight if candidate is not None else float(evidence.get("W_top1", 0.0))
        layout = candidate.plate_layout if candidate is not None else None
        return VoteStatus(
            plate_text=text,
            raw_text=candidate.raw_text if candidate is not None else None,
            is_locked=is_locked,
            just_locked=bool(just_locked),
            votes=int(votes),
            vote_score=float(score),
            plate_layout=layout,
            accepted=bool(accepted),
            rejected_reason=rejected_reason,
            provisional_ready=provisional_ready,
            provisional_score=float(provisional_score),
        )

    def get_state(self, track_id: int) -> VoteStatus:
        """Return the displayed/locked state, or an empty status for a new track."""
        return self._status(int(track_id), accepted=False, rejected_reason=None)

    def update_batch(
        self, observations: list[tuple[PlateObservation, str]]
    ) -> list[PlateLockEvent | None]:
        """Apply one frame's observations and arbitrate simultaneous duplicate locks."""
        if self._deferred_lock_ts is not None:
            raise RuntimeError("update_batch cannot be nested")

        results: list[PlateLockEvent | None] = [None] * len(observations)
        pending: dict[int, tuple[int, PlateObservation]] = {}
        self._deferred_lock_ts = {}
        try:
            for index, (obs, vehicle_class) in enumerate(observations):
                self.update(obs, vehicle_class, _defer_lock=True)
                tid = int(obs.track_id)
                if tid in self._deferred_lock_ts:
                    pending[tid] = (index, obs)
        finally:
            ready_ts = self._deferred_lock_ts
            self._deferred_lock_ts = None

        contenders_by_text: dict[
            str, list[tuple[float, float, int, int, PlateObservation, _CandidateStats, float]]
        ] = {}
        for tid, (index, obs) in pending.items():
            state = self._tracks.get(tid)
            if state is None:
                continue
            eligible = self._lock_ready_candidate(tid, state)
            if eligible is None:
                continue
            top, second_w = eligible
            contenders_by_text.setdefault(top.text, []).append(
                (top.total_weight, top.first_vote_ts, tid, index, obs, top, second_w)
            )

        for text, contenders in contenders_by_text.items():
            owner = self._text_to_locker.get(text)
            available = [item for item in contenders if owner is None or owner == item[2]]
            if not available:
                for contender in contenders:
                    contender[4].rejected_reason = "dup_locked_text"
                continue
            winner = min(available, key=lambda item: (-item[0], item[1], item[2]))
            _, _, tid, index, _, candidate, second_w = winner
            results[index] = self._lock_candidate(
                tid, self._tracks[tid], float(ready_ts[tid]), candidate, second_w
            )
            for contender in contenders:
                if contender is not winner:
                    contender[4].rejected_reason = "dup_locked_text"
        return results

    def on_track_removed(self, track_id: int) -> None:
        """Xóa toàn bộ phiếu, lịch sử và trạng thái khóa (§3.2C, §3.4E)."""
        tid = int(track_id)
        self._tracks.pop(tid, None)
        self._locked_ids.discard(tid)
        locked_text = self._locked_text.pop(tid, None)
        self._locked_evidence.pop(tid, None)
        if locked_text is not None:
            self._text_to_locker.pop(locked_text, None)
        self._audit_counters.pop(tid, None)

    # --- Internal ---

    def _try_lock(self, tid: int, state: _TrackVotingState, ts: float) -> PlateLockEvent | None:
        """Kiểm tra 6 điều kiện khóa sớm (§3.4E)."""
        eligible = self._lock_ready_candidate(tid, state)
        if eligible is None:
            return None
        top, second_w = eligible
        return self._lock_candidate(tid, state, ts, top, second_w)

    def _lock_ready_candidate(
        self, tid: int, state: _TrackVotingState
    ) -> tuple[_CandidateStats, float] | None:
        """Return the top candidate when a lock gate and uniqueness check pass."""
        sorted_cands = sorted(state.candidates.values(), key=lambda c: c.total_weight, reverse=True)
        if not sorted_cands:
            return None

        top = sorted_cands[0]
        second_w = sorted_cands[1].total_weight if len(sorted_cands) > 1 else 0.0

        # (1) clean có W cao nhất
        # (đã sắp xếp)

        # Apply standard, strong motorcycle and sustained consensus gates.
        lock_min_votes = self._cfg_int("lock_min_votes", 3)
        lock_avg_mean = self._cfg_float("lock_avg_mean_thresh", 0.85)
        lock_avg_min = self._cfg_float("lock_avg_min_thresh", 0.70)
        lock_margin = self._cfg_float("lock_margin_ratio", 1.5)
        margin_ok = second_w <= 0.0 or top.total_weight >= lock_margin * second_w
        standard_ready = (
            top.votes >= lock_min_votes
            and top.avg_conf_mean >= lock_avg_mean
            and top.avg_conf_min >= lock_avg_min
            and margin_ok
        )
        strong_moto_ready = (
            top.strong_votes >= self._cfg_int("motorcycle_lock_min_votes", 2)
            and margin_ok
        )
        consensus_ready = (
            top.votes >= self._cfg_int("consensus_min_votes", 8)
            and top.avg_conf_mean >= self._cfg_float("consensus_avg_mean_thresh", 0.78)
            and top.avg_conf_min >= self._cfg_float("consensus_avg_min_thresh", 0.55)
            and top.total_weight >= self._cfg_float("consensus_margin_ratio", 1.8) * second_w
        )
        if not (standard_ready or strong_moto_ready or consensus_ready):
            return None

        # (6) Duy nhất chuỗi khóa: không có track khác đang sống đã khóa cùng text
        locker = self._text_to_locker.get(top.text)
        if locker is not None and locker != tid:
            return None

        return top, second_w

    def _lock_candidate(
        self, tid: int, state: _TrackVotingState, ts: float,
        top: _CandidateStats, second_w: float,
    ) -> PlateLockEvent:
        # === Khóa ===
        self._locked_ids.add(tid)
        self._locked_text[tid] = top.text
        self._text_to_locker[top.text] = tid

        # Xóa W(top.text) ở mọi track khác (§3.4E duy nhất chuỗi khóa)
        for other_tid, other_state in self._tracks.items():
            if other_tid != tid and top.text in other_state.candidates:
                del other_state.candidates[top.text]
                if other_state.display_text == top.text:
                    if other_state.candidates:
                        replacement = max(
                            other_state.candidates.values(), key=lambda candidate: candidate.total_weight
                        )
                        other_state.display_text = replacement.text
                        other_state.display_weight = replacement.total_weight
                    else:
                        other_state.display_text = None
                        other_state.display_weight = 0.0

        evidence = {
            "votes": top.votes,
            "avg_mean": round(top.avg_conf_mean, 4),
            "avg_min": round(top.avg_conf_min, 4),
            "W_top1": round(top.total_weight, 4),
            "W_top2": round(second_w, 4),
            "first_vote_ts": top.first_vote_ts,
            "lock_ts": ts,
        }
        self._locked_evidence[tid] = dict(evidence)

        return PlateLockEvent(
            track_id=tid,
            plate_text=top.text,
            lock_ts=ts,
            lock_evidence=evidence,
        )

    def _handle_audit(self, obs: PlateObservation, vehicle_class: str) -> PlateLockEvent | None:
        """Xử lý audit sau khóa (tùy chọn, mặc định tắt `audit_interval_sec = 0`) (§3.4E)."""
        audit_interval = self._cfg_float("audit_interval_sec", 0.0)
        if audit_interval <= 0.0:
            return None
        tid = int(obs.track_id)
        ts = float(obs.ts)
        locked_text = self._locked_text.get(tid)
        if locked_text is None:
            return None

        state = self._audit_counters.setdefault(
            tid,
            {"last_audit_ts": ts, "last_vote_ts": -1e9, "contradictions": {}},
        )
        state["last_audit_ts"] = ts

        if obs.rejected_reason is not None or obs.clean is None or obs.ocr_conf_mean is None or obs.sharpness is None:
            return None
        clean = obs.clean
        validation = validate_vn_plate(clean, self.plate_rules, vehicle_class)
        if (
            len(clean) < self._cfg_int("min_len", 6)
            or obs.sharpness < self._cfg_float("min_sharpness", 35.0)
            or obs.ocr_conf_mean < self._cfg_float("min_ocr_conf_mean", 0.50)
            or not validation.valid
        ):
            return None
        clean = validation.clean

        prior_mult = 1.0 if validation.prior_match else self._cfg_float("prior_mismatch_mult", 0.5)
        w_vote = (
            obs.ocr_conf_mean
            * min(obs.sharpness / self._cfg_float("sharp_weight_norm", 100.0), self._cfg_float("sharp_weight_cap", 2.5))
            * prior_mult
            * validation.correction_mult
        )

        # Phiếu xác nhận: tăng nhẹ weight khóa hiện tại để phản ánh độ ổn định sau khóa.
        if clean == locked_text:
            evidence = self._locked_evidence.get(tid)
            if evidence is not None:
                evidence["W_top1"] = round(float(evidence.get("W_top1", 0.0)) + w_vote, 4)
            return None

        # Phiếu phản chứng độc lập
        vote_gap = self._cfg_float("vote_min_gap_sec", 0.10)
        if (ts - float(state["last_vote_ts"])) < vote_gap:
            return None
        state["last_vote_ts"] = ts
        contradictions: dict[str, _CandidateStats] = state["contradictions"]
        cand = contradictions.get(clean)
        if cand is None:
            cand = _CandidateStats(clean, ts)
            contradictions[clean] = cand
        cand.total_weight += w_vote
        cand.votes += 1
        cand.add_quality(
            obs.ocr_conf_mean, float(obs.ocr_conf_min or 0.0), float(obs.sharpness)
        )
        if (
            vehicle_class == "motorcycle"
            and clean == normalize_plate_text(obs.raw_text or "")
            and obs.ocr_conf_mean >= 0.90
            and float(obs.ocr_conf_min or 0.0) >= 0.80
        ):
            cand.strong_votes += 1

        unlock_min_votes = self._cfg_int("audit_unlock_min_votes", 3)
        locked_weight = float(self._locked_evidence.get(tid, {}).get("W_top1", 0.0))
        if cand.votes >= unlock_min_votes and cand.total_weight > locked_weight:
            logger.info("Audit mở khóa track %d (%s -> %s)", tid, locked_text, clean)
            self._locked_ids.discard(tid)
            old_text = self._locked_text.pop(tid, None)
            self._locked_evidence.pop(tid, None)
            if old_text is not None and self._text_to_locker.get(old_text) == tid:
                self._text_to_locker.pop(old_text, None)
            self._audit_counters.pop(tid, None)
            track_state = _TrackVotingState()
            for k, v in contradictions.items():
                track_state.candidates[k] = v
            track_state.last_vote_ts = ts
            track_state.display_text = cand.text
            track_state.display_weight = cand.total_weight
            self._tracks[tid] = track_state
            return self._try_lock(tid, track_state, ts)
        return None
