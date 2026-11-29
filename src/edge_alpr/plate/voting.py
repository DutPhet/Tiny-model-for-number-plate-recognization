"""Bộ gom phiếu có trọng số, khóa sớm & duy nhất chuỗi khóa (``PlateVoteAggregator``) (§3.4E).

Mỗi track giữ tối đa ``max_candidates_per_track`` ứng viên có trọng số tích lũy ``W(c)`` cao nhất.
Điều kiện khóa sớm 6 mệnh đề (§3.4E) + luật duy nhất chuỗi khóa.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from edge_alpr.plate.rules import is_valid_vn_plate, validate_vn_plate
from edge_alpr.types import PlateLockEvent, PlateObservation

logger = logging.getLogger(__name__)


class _CandidateStats:
    """Thống kê tích lũy cho một ứng viên chuỗi biển của một track."""

    __slots__ = ("text", "total_weight", "votes", "sum_conf_mean", "sum_conf_min", "first_vote_ts")

    def __init__(self, text: str, ts: float) -> None:
        self.text = text
        self.total_weight = 0.0
        self.votes = 0
        self.sum_conf_mean = 0.0
        self.sum_conf_min = 0.0
        self.first_vote_ts = ts

    @property
    def avg_conf_mean(self) -> float:
        return self.sum_conf_mean / self.votes if self.votes > 0 else 0.0

    @property
    def avg_conf_min(self) -> float:
        return self.sum_conf_min / self.votes if self.votes > 0 else 0.0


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

    def __init__(self, cfg_voting: dict[str, Any], plate_rules: dict[str, Any]) -> None:
        self.cfg = cfg_voting
        self.plate_rules = plate_rules
        self.locked_ids: set[int] = set()
        # {track_id: locked_text}
        self._locked_text: dict[int, str] = {}
        # {text: track_id} cho kiểm tra duy nhất chuỗi khóa
        self._text_to_locker: dict[str, int] = {}
        self._tracks: dict[int, _TrackVotingState] = {}
        # Audit state
        self._audit_counters: dict[int, dict[str, Any]] = {}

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

    def update(
        self,
        obs: PlateObservation,
        vehicle_class: str,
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
        reason = validate_vn_plate(clean, self.plate_rules)
        if reason == "unsupported_format":
            return None
        if reason is not None:
            return None

        # Luật duy nhất chuỗi khóa: không tạo phiếu nếu text đã bị track khác khóa (§3.4E)
        locker = self._text_to_locker.get(clean)
        if locker is not None and locker != tid:
            # rejected_reason = "dup_locked_text" — không tạo phiếu
            logger.debug("dup_locked_text: track %d, clean=%s đã bị track %d khóa", tid, clean, locker)
            return None

        # Đảm bảo track state tồn tại
        if tid not in self._tracks:
            self._tracks[tid] = _TrackVotingState()
        state = self._tracks[tid]

        # Phiếu độc lập: cách phiếu trước ≥ vote_min_gap_sec (§3.4E)
        vote_gap = self._cfg_float("vote_min_gap_sec", 0.10)
        is_independent = (ts - state.last_vote_ts) >= vote_gap

        # Tính trọng số phiếu (§3.4E)
        from edge_alpr.plate.rules import compute_prior_mult
        prior_mult = compute_prior_mult(
            clean, vehicle_class, self.plate_rules,
            self._cfg_float("prior_mismatch_mult", 0.5),
        )
        sharp_norm = self._cfg_float("sharp_weight_norm", 100.0)
        sharp_cap = self._cfg_float("sharp_weight_cap", 2.5)
        w_vote = (
            obs.ocr_conf_mean
            * min(obs.sharpness / sharp_norm, sharp_cap)
            * prior_mult
        )

        # Cập nhật ứng viên
        if clean not in state.candidates:
            state.candidates[clean] = _CandidateStats(clean, ts)
        cand = state.candidates[clean]
        cand.total_weight += w_vote
        if is_independent:
            cand.votes += 1
            cand.sum_conf_mean += obs.ocr_conf_mean
            cand.sum_conf_min += float(obs.ocr_conf_min or 0.0)
            state.last_vote_ts = ts

        # Giới hạn số ứng viên (§3.4E)
        max_cands = self._cfg_int("max_candidates_per_track", 8)
        if len(state.candidates) > max_cands:
            # Giữ max_cands ứng viên có W cao nhất
            sorted_cands = sorted(state.candidates.values(), key=lambda c: c.total_weight, reverse=True)
            state.candidates = {c.text: c for c in sorted_cands[:max_cands]}

        # Cập nhật chuỗi hiển thị trước khóa (hysteresis 1.2x, §3.4E)
        top = max(state.candidates.values(), key=lambda c: c.total_weight)
        switch_ratio = self._cfg_float("display_switch_ratio", 1.2)
        if state.display_text is None or top.total_weight >= switch_ratio * state.display_weight:
            state.display_text = top.text
            state.display_weight = top.total_weight

        # Kiểm tra điều kiện khóa sớm (§3.4E)
        if is_independent:
            event = self._try_lock(tid, state, ts)
            if event is not None:
                return event

        return None

    def on_track_removed(self, track_id: int) -> None:
        """Xóa toàn bộ phiếu, lịch sử và trạng thái khóa (§3.2C, §3.4E)."""
        tid = int(track_id)
        self._tracks.pop(tid, None)
        self.locked_ids.discard(tid)
        locked_text = self._locked_text.pop(tid, None)
        if locked_text is not None:
            self._text_to_locker.pop(locked_text, None)
        self._audit_counters.pop(tid, None)

    # --- Internal ---

    def _try_lock(self, tid: int, state: _TrackVotingState, ts: float) -> PlateLockEvent | None:
        """Kiểm tra 6 điều kiện khóa sớm (§3.4E)."""
        sorted_cands = sorted(state.candidates.values(), key=lambda c: c.total_weight, reverse=True)
        if not sorted_cands:
            return None

        top = sorted_cands[0]
        second_w = sorted_cands[1].total_weight if len(sorted_cands) > 1 else 0.0

        # (1) clean có W cao nhất
        # (đã sắp xếp)

        # (2) votes >= lock_min_votes (3)
        lock_min_votes = self._cfg_int("lock_min_votes", 3)
        if top.votes < lock_min_votes:
            return None

        # (3) avg_conf_mean >= 0.85
        lock_avg_mean = self._cfg_float("lock_avg_mean_thresh", 0.85)
        if top.avg_conf_mean < lock_avg_mean:
            return None

        # (4) avg_conf_min >= 0.70
        lock_avg_min = self._cfg_float("lock_avg_min_thresh", 0.70)
        if top.avg_conf_min < lock_avg_min:
            return None

        # (5) W(top-1) >= 1.5 * W(top-2) (thỏa nếu không có top-2)
        lock_margin = self._cfg_float("lock_margin_ratio", 1.5)
        if second_w > 0.0 and top.total_weight < lock_margin * second_w:
            return None

        # (6) Duy nhất chuỗi khóa: không có track khác đang sống đã khóa cùng text
        locker = self._text_to_locker.get(top.text)
        if locker is not None and locker != tid:
            return None

        # === Khóa ===
        self.locked_ids.add(tid)
        self._locked_text[tid] = top.text
        self._text_to_locker[top.text] = tid

        # Xóa W(top.text) ở mọi track khác (§3.4E duy nhất chuỗi khóa)
        for other_tid, other_state in self._tracks.items():
            if other_tid != tid and top.text in other_state.candidates:
                del other_state.candidates[top.text]

        evidence = {
            "votes": top.votes,
            "avg_mean": round(top.avg_conf_mean, 4),
            "avg_min": round(top.avg_conf_min, 4),
            "W_top1": round(top.total_weight, 4),
            "W_top2": round(second_w, 4),
            "first_vote_ts": top.first_vote_ts,
            "lock_ts": ts,
        }

        return PlateLockEvent(
            track_id=tid,
            plate_text=top.text,
            lock_ts=ts,
            lock_evidence=evidence,
        )

    def _handle_audit(self, obs: PlateObservation, vehicle_class: str) -> PlateLockEvent | None:
        """Xử lý audit sau khóa (tùy chọn, mặc định tắt) (§3.4E)."""
        audit_interval = self._cfg_float("audit_interval_sec", 0.0)
        if audit_interval <= 0.0:
            return None
        # Audit logic — đơn giản hóa cho v3.0 (mặc định tắt)
        return None
