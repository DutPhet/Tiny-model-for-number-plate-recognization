"""Gom ket qua OCR theo thoi gian gan voi track_id + Khoa Som (Early Lock)."""
import re
from collections import defaultdict

# Bien VN sau khi bo '-' va '.':
#  - O to / xe may : 30A12345, 29AB12345, 29B112345, 29MD112345
#  - Ngoai giao..  : 80123NG01
#  - Quan doi      : TM1234, KA12345
VN_PLATE_REGEX = re.compile(
    r"^(?:"
    r"[0-9]{2}[A-Z]{1,2}[0-9]{4,6}|"
    r"[0-9]{5}(?:NG|QT|NN|CV)[0-9]{2}|"
    r"[A-Z]{2}[0-9]{4,5}"
    r")$"
)


class PlateVoteAggregator:
    """
    - Loai ky tu ngoai [A-Z0-9].
    - Phieu = ocr_conf * min(sharpness/100, 2.5) * (1.6 neu khop regex VN, nguoc lai 0.85).
    - Khoa track khi chuoi dan dau + du so phieu + conf trung binh cao + khop regex.
    LPRNet moi lan doc kem nen mac dinh can nhieu phieu hon (lock_min_votes=4).
    """

    def __init__(self, lock_min_votes: int = 4, lock_conf_thresh: float = 0.85,
                 min_sharpness: float = 35.0, min_len: int = 6, min_conf: float = 0.45):
        self.lock_min_votes = lock_min_votes
        self.lock_conf_thresh = lock_conf_thresh
        self.min_sharpness = min_sharpness
        self.min_len = min_len
        self.min_conf = min_conf
        self.scores = defaultdict(lambda: defaultdict(float))
        self.counts = defaultdict(lambda: defaultdict(int))
        self.conf_sums = defaultdict(lambda: defaultdict(float))
        self.locked_plates = {}

    @property
    def locked_ids(self) -> set:
        return set(self.locked_plates.keys())

    def is_locked(self, track_id: int) -> bool:
        return track_id in self.locked_plates

    def reset(self):
        self.scores.clear()
        self.counts.clear()
        self.conf_sums.clear()
        self.locked_plates.clear()

    def prune(self, active_ids):
        """Xoa lich su phieu cua cac track da ket thuc (giu lai track da khoa)."""
        keep = set(active_ids) | set(self.locked_plates.keys())
        for d in (self.scores, self.counts, self.conf_sums):
            for tid in [k for k in d if k not in keep]:
                d.pop(tid, None)

    def best_conf(self, track_id: int):
        """Conf trung binh cua chuoi dan dau (None neu chua co)."""
        best = self.get_best(track_id)
        if best is None:
            return None
        n = max(1, self.counts[track_id].get(best, 0))
        return self.conf_sums[track_id].get(best, 0.0) / n

    def update(self, track_id: int, raw_text: str, ocr_conf: float, sharpness: float):
        if track_id in self.locked_plates:
            return self.locked_plates[track_id]

        clean = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
        if len(clean) < self.min_len or sharpness < self.min_sharpness or ocr_conf < self.min_conf:
            return self.get_best(track_id)

        is_valid = bool(VN_PLATE_REGEX.match(clean))
        weight = ocr_conf * min(sharpness / 100.0, 2.5) * (1.6 if is_valid else 0.85)

        self.scores[track_id][clean] += weight
        self.counts[track_id][clean] += 1
        self.conf_sums[track_id][clean] += ocr_conf

        votes = self.counts[track_id][clean]
        avg_conf = self.conf_sums[track_id][clean] / max(1, votes)
        best_now = self.get_best(track_id)

        if (clean == best_now and votes >= self.lock_min_votes
                and avg_conf >= self.lock_conf_thresh and is_valid):
            self.locked_plates[track_id] = clean
        return best_now

    def get_best(self, track_id: int):
        if track_id in self.locked_plates:
            return self.locked_plates[track_id]
        cands = self.scores.get(track_id)
        if not cands:
            return None
        return max(cands.items(), key=lambda kv: kv[1])[0]
