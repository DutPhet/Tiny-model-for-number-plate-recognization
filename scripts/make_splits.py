"""Deterministic group-aware, stratified 70/15/15 splits (§6.5)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from ._common import REPO_ROOT, configure_cli_encoding, guard_processed_path, json_with_sha256, load_manifest_records, metadata_value, write_json
except ImportError:  # ``python scripts/make_splits.py``
    from _common import REPO_ROOT, configure_cli_encoding, guard_processed_path, json_with_sha256, load_manifest_records, metadata_value, write_json


LOGGER = logging.getLogger("make_splits")
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chia 70/15/15 theo group_id, có phân tầng và SHA-256 (§6.5).")
    parser.add_argument("--manifest", type=Path, required=True, help="Manifest JSON/JSONL/CSV nguồn.")
    parser.add_argument("--out", type=Path, default=None, help="Đường dẫn split_vN.json; mặc định tự chọn số chưa dùng.")
    parser.add_argument("--version", type=int, default=1, help="N trong split_vN.json khi không chỉ định --out.")
    parser.add_argument("--seed", type=int, default=0, help="Seed cố định cho thứ tự phá hòa.")
    parser.add_argument(
        "--strict-strata",
        action="store_true",
        help="Yêu cầu mỗi tổ hợp tầng trong test có ít nhất 3 video (có thể lỗi nếu không khả thi).",
    )
    return parser


def _condition(record: dict[str, Any], kind: str) -> str:
    aliases = {
        "daynight": ("day_night", "daynight", "time_of_day", "lighting"),
        "weather": ("rain_dry", "weather", "rain", "weather_condition"),
        "backlight": ("backlight", "backlit", "backlight_condition"),
    }
    value = metadata_value(record, aliases[kind])
    if value == "default":
        return value
    if kind == "daynight":
        if value in {"day", "daytime", "sunny", "true", "1"}:
            return "day"
        if value in {"night", "nighttime", "dark", "false", "0"}:
            return "night"
    elif kind == "weather":
        if value in {"rain", "rainy", "wet", "true", "1"}:
            return "rain"
        if value in {"dry", "clear", "sunny", "false", "0"}:
            return "dry"
    else:
        if value in {"true", "1", "yes", "on", "backlit"}:
            return "backlight"
        if value in {"false", "0", "no", "off", "normal", "none"}:
            return "no_backlight"
    return value


def _group_id(record: dict[str, Any], index: int) -> str:
    explicit = record.get("group_id")
    if explicit not in (None, ""):
        return str(explicit)
    metadata = record.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    route = record.get("route_id", metadata.get("route_id"))
    date = record.get("recording_date", record.get("date", metadata.get("recording_date", metadata.get("date"))))
    device = record.get("device_id", metadata.get("device_id"))
    if route not in (None, "") and date not in (None, "") and device not in (None, ""):
        return json.dumps([route, date, device], ensure_ascii=False, separators=(",", ":"))
    for field in ("video_id", "trip_id"):
        if record.get(field) not in (None, ""):
            return str(record[field])
    path = next((record.get(k) for k in ("video_path", "video")
                 if isinstance(record.get(k), str) and record.get(k)), None)
    if path:
        return Path(path).stem
    source = next((record.get(k) for k in ("source", "path")
                   if isinstance(record.get(k), str) and record.get(k)), None)
    if source and Path(source).suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".mpeg"}:
        return Path(source).stem
    raise ValueError(
        f"Record #{index} lacks group_id, (route_id, recording_date, device_id), video_id/trip_id, or source path."
    )


def _video_id(record: dict[str, Any], group_id: str, index: int) -> str:
    for key in ("video_id", "video", "video_path", "trip_id"):
        value = record.get(key)
        if value not in (None, ""):
            return Path(str(value)).stem if key in {"video", "video_path"} else str(value)
    # Conservatively count a group with no video identifier as one video so
    # frame rows cannot inflate the strict-strata minimum.
    return str(group_id)


def _stratum(record: dict[str, Any]) -> tuple[str, str, str, str]:
    device = record.get("device_id")
    if device is None and isinstance(record.get("metadata"), dict):
        device = record["metadata"].get("device_id")
    return (
        _condition(record, "daynight"),
        _condition(record, "weather"),
        _condition(record, "backlight"),
        str(device).strip() if device not in (None, "") else "default",
    )


def assign_splits(records: list[dict[str, Any]], seed: int = 0, strict_strata: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Assign entire group_ids while greedily minimizing total and stratum ratio error."""
    if not records:
        raise ValueError("The source manifest contains no records.")

    normalized: list[dict[str, Any]] = []
    groups: dict[str, list[int]] = defaultdict(list)
    group_videos: dict[str, dict[str, set[tuple[str, str, str, str]]]] = defaultdict(lambda: defaultdict(set))
    video_group: dict[str, str] = {}
    for index, original in enumerate(records):
        row = dict(original)
        gid = _group_id(row, index)
        row["group_id"] = gid
        normalized.append(row)
        groups[gid].append(index)
        video = _video_id(row, gid, index)
        if video in video_group and video_group[video] != gid:
            raise ValueError(
                f"Video {video!r} appears under multiple group_id values "
                f"({video_group[video]!r}, {gid!r}); fix the manifest to prevent leakage."
            )
        video_group[video] = gid
        group_videos[gid][video].add(_stratum(row))

    group_counts: dict[str, Counter[tuple[str, str, str, str]]] = {}
    for gid, video_strata in group_videos.items():
        counts: Counter[tuple[str, str, str, str]] = Counter()
        for strata in video_strata.values():
            counts.update(strata)
        group_counts[gid] = counts

    total_by_stratum: Counter[tuple[str, str, str, str]] = Counter()
    total_videos = 0
    for video_strata in group_videos.values():
        total_videos += len(video_strata)
        for strata in video_strata.values():
            total_by_stratum.update(strata)
    target_total = {name: total_videos * ratio for name, ratio in SPLIT_RATIOS.items()}
    target_strata = {
        name: {stratum: count * ratio for stratum, count in total_by_stratum.items()}
        for name, ratio in SPLIT_RATIOS.items()
    }

    assigned: dict[str, str] = {}
    assigned_total = Counter()
    assigned_strata: dict[str, Counter[tuple[str, str, str, str]]] = {
        name: Counter() for name in SPLIT_RATIOS
    }
    rng = random.Random(seed)

    # Reserve test groups first when strict coverage was requested.
    if strict_strata:
        insufficient = [stratum for stratum, count in total_by_stratum.items() if count < 3]
        if insufficient:
            pretty = ["/".join(stratum) for stratum in insufficient]
            raise ValueError(f"Strict test strata need >= 3 videos each; insufficient source strata: {pretty}")
        test_target = max(3, int(math.ceil(target_total["test"])))
        while any(assigned_strata["test"][s] < 3 for s in total_by_stratum):
            deficits = {s: max(0, 3 - assigned_strata["test"][s]) for s in total_by_stratum}
            candidates = [gid for gid in groups if gid not in assigned]
            if not candidates:
                raise ValueError("Cannot satisfy strict test strata with the available groups.")
            scored: list[tuple[float, float, str]] = []
            for gid in candidates:
                gain = sum(min(deficits[s], group_counts[gid][s]) for s in deficits)
                if gain <= 0:
                    continue
                size = len(group_videos[gid])
                overshoot = max(0, assigned_total["test"] + size - test_target)
                tie = rng.random()
                scored.append((-gain, overshoot + size / max(1, test_target), tie, gid))
            if not scored:
                raise ValueError("Cannot satisfy strict test strata: no unassigned group covers a missing stratum.")
            _, _, _, chosen = min(scored)
            assigned[chosen] = "test"
            size = len(group_videos[chosen])
            assigned_total["test"] += size
            assigned_strata["test"].update(group_counts[chosen])
        if assigned_total["test"] > max(test_target, int(math.ceil(target_total["test"]))):
            raise ValueError(
                "Strict >=3-video test coverage is incompatible with the 15% test target for these groups."
            )

    # Rare strata and large groups are placed first; seeded values break ties.
    rarity = {
        gid: sum(count / max(1, total_by_stratum[stratum]) for stratum, count in group_counts[gid].items())
        for gid in groups
    }
    tie_keys = {gid: rng.random() for gid in groups}
    remaining = [gid for gid in groups if gid not in assigned]
    remaining.sort(key=lambda gid: (-rarity[gid], -len(group_videos[gid]), tie_keys[gid], gid))

    def partition_cost(name: str, gid: str) -> float:
        size = len(group_videos[gid])
        before_total = assigned_total[name]
        after_total = assigned_total[name] + size
        total_scale = max(float(total_videos), 1.0)
        cost = ((after_total - target_total[name]) ** 2 - (before_total - target_total[name]) ** 2) / total_scale
        for stratum, total_count in total_by_stratum.items():
            before = assigned_strata[name][stratum]
            after = before + group_counts[gid][stratum]
            scale = max(float(total_count), 1.0)
            cost += (
                (after - target_strata[name][stratum]) ** 2
                - (before - target_strata[name][stratum]) ** 2
            ) / scale
        return cost

    for gid in remaining:
        selected = min(SPLIT_RATIOS, key=lambda name: (partition_cost(name, gid), tie_keys[gid], name))
        assigned[gid] = selected
        assigned_total[selected] += len(group_videos[gid])
        assigned_strata[selected].update(group_counts[gid])

    result: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_RATIOS}
    for gid, indices in groups.items():
        for index in indices:
            result[assigned[gid]].append(normalized[index])
    return result


def _default_out(version: int) -> tuple[Path, int]:
    if version < 1:
        raise ValueError("--version must be >= 1")
    directory = REPO_ROOT / "data" / "splits"
    index = version
    while (directory / f"split_v{index}.json").exists():
        index += 1
    return directory / f"split_v{index}.json", index


def main() -> int:
    configure_cli_encoding()
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LOGGER.info("seed=%d strict_strata=%s", args.seed, args.strict_strata)
    try:
        records = load_manifest_records(args.manifest)
        split_records = assign_splits(records, seed=args.seed, strict_strata=args.strict_strata)
        if args.out is None:
            out_path, actual_version = _default_out(args.version)
        else:
            out_path, actual_version = args.out, args.version
        guard_processed_path(out_path)
        payload = json_with_sha256({
            "split_version": int(actual_version),
            "seed": int(args.seed),
            "ratios": dict(SPLIT_RATIOS),
            "source_manifest": args.manifest.as_posix(),
            "splits": split_records,
        })
        write_json(out_path, payload, refuse_existing=True)
        LOGGER.info(
            "Wrote %s: records train=%d val=%d test=%d; sha256=%s",
            out_path,
            *(len(split_records[name]) for name in ("train", "val", "test")),
            payload["sha256"],
        )
        return 0
    except (OSError, ValueError, TypeError) as exc:
        LOGGER.error("Split generation failed: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
