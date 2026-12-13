"""Build a class-balanced & stratified day+night YOLO dataset for M1 (4 classes).

Reads original day and night datasets, keeps the test split completely untouched
for honest evaluation, deduplicates by file hash (zero cross-split leakage),
re-splits train+val with stratification by (domain, rarest_class), and applies
targeted oversampling to rare classes (bus, truck) and night images on train only.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

CLASSES = ("car", "motorcycle", "truck", "bus")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Sample:
    domain: str          # "day" or "night"
    src_split: str       # original split
    img_path: Path
    lbl_path: Path | None
    sha1: str
    lines: tuple[str, ...]
    class_ids: frozenset[int]
    dropped_tiny: int
    dropped_invalid: int


def _configure_cli_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_label(lbl_path: Path | None, *, min_box_px: float, ref_imgsz: float = 640.0) -> tuple[tuple[str, ...], frozenset[int], int, int]:
    if lbl_path is None or not lbl_path.is_file():
        return (), frozenset(), 0, 0

    clean_lines: list[str] = []
    classes: set[int] = set()
    dropped_tiny = 0
    dropped_invalid = 0

    raw = lbl_path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    for line in raw:
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            dropped_invalid += 1
            continue
        try:
            cls_id = int(parts[0])
            xc, yc, w, h = (float(x) for x in parts[1:])
        except ValueError:
            dropped_invalid += 1
            continue

        if cls_id not in (0, 1, 2, 3) or w <= 0.0 or h <= 0.0:
            dropped_invalid += 1
            continue

        x1 = max(0.0, min(1.0, xc - w / 2.0))
        y1 = max(0.0, min(1.0, yc - h / 2.0))
        x2 = max(0.0, min(1.0, xc + w / 2.0))
        y2 = max(0.0, min(1.0, yc + h / 2.0))
        nw = x2 - x1
        nh = y2 - y1
        if nw <= 1e-6 or nh <= 1e-6:
            dropped_invalid += 1
            continue

        if min_box_px > 0.0 and min(nw, nh) * ref_imgsz < min_box_px:
            dropped_tiny += 1
            continue

        nxc = (x1 + x2) / 2.0
        nyc = (y1 + y2) / 2.0
        clean_lines.append(f"{cls_id} {nxc:.6f} {nyc:.6f} {nw:.6f} {nh:.6f}")
        classes.add(cls_id)

    return tuple(clean_lines), frozenset(classes), dropped_tiny, dropped_invalid


def _collect_split(root: Path, domain: str, split: str, *, min_box_px: float) -> list[Sample]:
    img_dir = root / "images" / split
    lbl_dir = root / "labels" / split
    if not img_dir.is_dir():
        return []

    samples: list[Sample] = []
    for img_path in sorted(img_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        lines, class_ids, dropped_tiny, dropped_invalid = _parse_label(
            lbl_path if lbl_path.is_file() else None,
            min_box_px=min_box_px,
        )
        samples.append(
            Sample(
                domain=domain,
                src_split=split,
                img_path=img_path,
                lbl_path=lbl_path if lbl_path.is_file() else None,
                sha1=_file_sha1(img_path),
                lines=lines,
                class_ids=class_ids,
                dropped_tiny=dropped_tiny,
                dropped_invalid=dropped_invalid,
            )
        )
    return samples


def _priority_class(class_ids: frozenset[int]) -> int:
    # Prioritize rarest classes for stratification: bus (3) > truck (2) > car (0) > motorcycle (1) > bg (-1)
    for cls_id in (3, 2, 0, 1):
        if cls_id in class_ids:
            return cls_id
    return -1


def _stratified_split(samples: list[Sample], val_ratio: float, seed: int) -> tuple[list[Sample], list[Sample]]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, int], list[Sample]] = defaultdict(list)
    for s in samples:
        buckets[(s.domain, _priority_class(s.class_ids))].append(s)

    train_out: list[Sample] = []
    val_out: list[Sample] = []
    for key in sorted(buckets.keys()):
        group = buckets[key]
        rng.shuffle(group)
        if len(group) < 2:
            train_out.extend(group)
            continue
        n_val = max(1, int(round(len(group) * val_ratio)))
        n_val = min(n_val, len(group) - 1)
        val_out.extend(group[:n_val])
        train_out.extend(group[n_val:])

    return train_out, val_out


def _repeat_factor(
    sample: Sample,
    *,
    night_repeat: int,
    truck_repeat: int,
    bus_repeat: int,
    max_repeat: int,
) -> int:
    rep = 1
    if sample.domain == "night":
        rep = max(rep, night_repeat)
    if 2 in sample.class_ids:
        rep = max(rep, truck_repeat)
    if 3 in sample.class_ids:
        rep = max(rep, bus_repeat)
    if sample.domain == "night" and (2 in sample.class_ids or 3 in sample.class_ids):
        rep = min(max_repeat, rep + 1)
    return max(1, min(max_repeat, rep))


def _write_sample(sample: Sample, out_root: Path, split: str, stem_name: str) -> None:
    dst_img = out_root / "images" / split / f"{stem_name}{sample.img_path.suffix.lower()}"
    dst_lbl = out_root / "labels" / split / f"{stem_name}.txt"
    shutil.copy2(sample.img_path, dst_img)
    content = "\n".join(sample.lines) + ("\n" if sample.lines else "")
    dst_lbl.write_text(content, encoding="utf-8")


def _summarize(name: str, items: list[Sample]) -> None:
    cls_boxes = Counter()
    cls_imgs = Counter()
    night_imgs = 0
    bg_imgs = 0
    for s in items:
        if s.domain == "night":
            night_imgs += 1
        if not s.lines:
            bg_imgs += 1
        for line in s.lines:
            cls_boxes[int(line.split()[0])] += 1
        for c in s.class_ids:
            cls_imgs[c] += 1

    total_boxes = sum(cls_boxes.values())
    n_imgs = len(items)
    night_pct = (night_imgs / n_imgs * 100.0) if n_imgs else 0.0
    avg_boxes = (total_boxes / n_imgs) if n_imgs else 0.0
    print(f"\n=== {name} ===")
    print(f"  Images: {n_imgs} (night: {night_imgs} / {night_pct:.1f}%, bg: {bg_imgs}) | Boxes: {total_boxes} ({avg_boxes:.1f}/img)")
    for idx, cname in enumerate(CLASSES):
        b = cls_boxes[idx]
        bpct = (b / total_boxes * 100.0) if total_boxes else 0.0
        print(f"  [{idx}] {cname:11s}: {b:6d} boxes ({bpct:5.1f}%) | {cls_imgs[idx]:5d} imgs")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--day-dir", type=Path, default=Path("data/m1_dataset_gemini"))
    p.add_argument("--night-dir", type=Path, default=Path("data/m1_night_gemini"))
    p.add_argument("--output", type=Path, default=Path("data/m1_day_night_balanced"))
    p.add_argument("--val-ratio", type=float, default=0.12, help="Tỷ lệ chia lại val từ (train+val)")
    p.add_argument("--night-repeat", type=int, default=4, help="Hệ số nhân bản ảnh đêm trên train")
    p.add_argument("--truck-repeat", type=int, default=3, help="Hệ số nhân bản ảnh có truck trên train")
    p.add_argument("--bus-repeat", type=int, default=5, help="Hệ số nhân bản ảnh có bus trên train")
    p.add_argument("--max-repeat", type=int, default=6, help="Trần nhân bản tối đa cho 1 ảnh train")
    p.add_argument("--min-box-px", type=float, default=6.0, help="Lọc box rác nhỏ hơn N px (ở 640px) trên train/val; 0 để tắt")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true", help="Xóa thư mục output cũ nếu đã tồn tại")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    _configure_cli_encoding()
    args = build_parser().parse_args(argv)

    day_dir = args.day_dir.expanduser().resolve()
    night_dir = args.night_dir.expanduser().resolve()
    out_dir = args.output.expanduser().resolve()

    for label, d in (("day-dir", day_dir), ("night-dir", night_dir)):
        if not d.is_dir():
            print(f"Lỗi: không tìm thấy {label}: {d}", file=sys.stderr)
            return 2

    if out_dir.exists():
        if not args.overwrite:
            print(f"Lỗi: thư mục đích đã tồn tại ({out_dir}). Thêm --overwrite để ghi đè.", file=sys.stderr)
            return 2
        shutil.rmtree(out_dir)

    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 1. Collect TEST first (never filter boxes on test, keep 100% raw for honest benchmark)
    raw_test = (
        _collect_split(day_dir, "day", "test", min_box_px=0.0)
        + _collect_split(night_dir, "night", "test", min_box_px=0.0)
    )
    test_samples: list[Sample] = []
    seen_test_hashes: set[str] = set()
    for s in raw_test:
        if s.sha1 in seen_test_hashes:
            continue
        seen_test_hashes.add(s.sha1)
        test_samples.append(s)

    # 2. Collect TRAIN + VAL pool, removing any duplicate or overlap with TEST
    raw_pool: list[Sample] = []
    for split in ("train", "val"):
        raw_pool.extend(_collect_split(day_dir, "day", split, min_box_px=args.min_box_px))
        raw_pool.extend(_collect_split(night_dir, "night", split, min_box_px=args.min_box_px))

    pool_samples: list[Sample] = []
    seen_pool_hashes: set[str] = set()
    skipped_test_leak = 0
    skipped_dups = 0
    for s in raw_pool:
        if s.sha1 in seen_test_hashes:
            skipped_test_leak += 1
            continue
        if s.sha1 in seen_pool_hashes:
            skipped_dups += 1
            continue
        seen_pool_hashes.add(s.sha1)
        pool_samples.append(s)

    # 3. Stratified split of deduplicated pool into train & val
    train_unique, val_samples = _stratified_split(pool_samples, args.val_ratio, args.seed)

    # 4. Write TEST and VAL (no oversampling)
    used_stems: set[str] = set()

    def _unique_stem(prefix: str, base_stem: str) -> str:
        candidate = f"{prefix}_{base_stem}"
        idx = 1
        while candidate in used_stems:
            candidate = f"{prefix}_{base_stem}_{idx}"
            idx += 1
        used_stems.add(candidate)
        return candidate

    for s in test_samples:
        _write_sample(s, out_dir, "test", _unique_stem(s.domain, s.img_path.stem))

    for s in val_samples:
        _write_sample(s, out_dir, "val", _unique_stem(s.domain, s.img_path.stem))

    # 5. Oversample TRAIN and write
    train_expanded: list[Sample] = []
    for s in train_unique:
        rep = _repeat_factor(
            s,
            night_repeat=args.night_repeat,
            truck_repeat=args.truck_repeat,
            bus_repeat=args.bus_repeat,
            max_repeat=args.max_repeat,
        )
        base = _unique_stem(s.domain, s.img_path.stem)
        for r in range(rep):
            stem = base if r == 0 else f"{base}__rep{r}"
            used_stems.add(stem)
            _write_sample(s, out_dir, "train", stem)
            train_expanded.append(s)

    # 6. Write data.yaml (pure stdlib, no PyYAML required)
    yaml_text = (
        f"path: '{out_dir.as_posix()}'\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"nc: {len(CLASSES)}\n"
        f"names:\n"
        + "".join(f"  - {name}\n" for name in CLASSES)
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")

    dropped_tiny = sum(s.dropped_tiny for s in pool_samples)
    dropped_invalid = sum(s.dropped_invalid for s in pool_samples) + sum(s.dropped_invalid for s in test_samples)

    print(f"Đã tạo dataset cân bằng tại: {out_dir}")
    print(f"  Loại trùng lặp nội bộ: {skipped_dups} | Loại trùng với test (chống leak): {skipped_test_leak}")
    print(f"  Box rác đã lọc (<{args.min_box_px}px trên train/val): {dropped_tiny} | Box lỗi cú pháp: {dropped_invalid}")

    _summarize("train (gốc, chưa nhân bản)", train_unique)
    _summarize("train (sau khi nhân bản)", train_expanded)
    _summarize("val (đã chia lại phân tầng)", val_samples)
    _summarize("test (giữ nguyên gốc)", test_samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())