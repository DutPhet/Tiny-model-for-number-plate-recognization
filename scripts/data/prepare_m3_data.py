from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Any, Sequence
import cv2
import numpy as np
import yaml


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() or (parent / "src").is_dir():
            return parent
    return here.parents[2]


ROOT = _find_project_root()
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
EXPECTED_H = 48
EXPECTED_W = 224

# Bộ ký tự biển số Việt Nam hợp lệ (loại bỏ I, O, Q, W dễ nhầm)
VALID_VN_CHARS = set("0123456789ABCDEFGHKLMNPSTUVXYZ")




from edge_alpr.plate.rules import normalize_plate_text, validate_vn_plate
from edge_alpr.types import PLATE_CHARSET


def _resolve(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()

def _load_rules(path: str | Path) -> dict[str, Any]:
    rules_path = _resolve(path)
    with rules_path.open("r", encoding="utf-8-sig") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Luật biển số không phải YAML mapping: {rules_path}")
    return value

def _split_by_group(rows: list[dict[str, str]], val_ratio: float, seed: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio phải thuộc [0, 1)")
    if len(rows) < 2 or val_ratio == 0.0:
        return list(rows), []
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        relative = Path(row["image"])
        # A first-level directory commonly corresponds to a source video.
        # Flat manifests fall back to per-image groups because no video ID exists.
        group = row.get("video_id") or (relative.parts[0] if len(relative.parts) > 1 else relative.stem)
        groups.setdefault(group, []).append(row)
    if len(groups) == 1:
        # Never leak frames from one known source video across train/val.
        return list(rows), []
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    target = max(1, min(len(rows) - 1, round(len(rows) * val_ratio)))
    val_rows: list[dict[str, str]] = []
    # Keep the final complete group in train, even when the requested val
    # ratio would otherwise consume every sample.
    for key in keys[:-1]:
        if len(val_rows) >= target:
            break
        val_rows.extend(groups[key])
    val_ids = {id(row) for row in val_rows}
    train_rows = [row for row in rows if id(row) not in val_ids]
    return train_rows, val_rows

def _split_by_video_id(
    rows: list[dict[str, str]],
    *,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[dict[str, str]]]:
    """Assign complete video groups to train/val/test while approximating sample ratios."""
    if any(not math.isfinite(value) or value < 0.0 for value in ratios) or not math.isclose(sum(ratios), 1.0, abs_tol=1e-8):
        raise ValueError("train/val/test ratios must be non-negative and sum to 1")
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        video_id = str(row.get("video_id", "")).strip()
        if not video_id:
            raise ValueError(f"Thiếu video_id cho mẫu {row.get('image', '')!r}")
        groups.setdefault(video_id, []).append(row)
    if len(groups) < 3:
        raise ValueError("Chia train/val/test theo video_id cần ít nhất 3 video_id khác nhau")

    names = ("train", "val", "test")
    active = [index for index, ratio in enumerate(ratios) if ratio > 0.0]
    if len(groups) < len(active):
        raise ValueError("Cần ít nhất một video_id cho mỗi split có tỷ lệ lớn hơn 0")
    targets = [len(rows) * ratio for ratio in ratios]
    counts = [0, 0, 0]
    result: dict[str, list[dict[str, str]]] = {name: [] for name in names}
    rng = random.Random(seed)
    tie_order = list(groups)
    rng.shuffle(tie_order)
    rank = {video_id: index for index, video_id in enumerate(tie_order)}
    ordered = sorted(groups, key=lambda video_id: (-len(groups[video_id]), rank[video_id]))

    for group_index, video_id in enumerate(ordered):
        remaining_groups = len(ordered) - group_index
        empty = [index for index in active if not result[names[index]]]
        eligible = empty if remaining_groups == len(empty) else active
        group_size = len(groups[video_id])

        def cost(split_index: int) -> tuple[float, int]:
            projected = list(counts)
            projected[split_index] += group_size
            score = sum(((projected[index] - targets[index]) / max(targets[index], 1.0)) ** 2 for index in range(3))
            return score, split_index

        selected = min(eligible, key=cost)
        result[names[selected]].extend(groups[video_id])
        counts[selected] += group_size
    return result

def _normalize_manifest_image(value: str, image_root: Path | None) -> str:
    path = Path(value).expanduser()
    if path.is_absolute() and image_root is not None:
        try:
            return path.resolve().relative_to(image_root.resolve()).as_posix()
        except ValueError:
            return path.resolve().as_posix()
    return path.as_posix()

def _load_video_id_manifest(path: str | Path | None, image_root: Path | None = None) -> dict[str, str]:
    if path is None:
        return {}
    source = _resolve(path)
    if not source.is_file():
        raise FileNotFoundError(f"Không tìm thấy manifest video_id: {source}")
    result: dict[str, str] = {}
    for line_no, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 2 or not fields[0].strip() or not fields[1].strip():
            raise ValueError(f"{source}:{line_no}: cần image_path<TAB>video_id")
        result[_normalize_manifest_image(fields[0].strip(), image_root)] = fields[1].strip()
    return result

def _infer_video_id(image_ref: str) -> str | None:
    path = Path(image_ref)
    if path.is_absolute():
        parent = path.parent.name
        return parent if parent and parent.lower() not in {"images", "all", "train", "val", "test"} else None
    parts = path.parts
    if len(parts) >= 2:
        return str(parts[0])
    return None

def prepare_ocr_dataset(
    labels_path: str | Path,
    output_dir: str | Path,
    *,
    rules_path: str | Path = ROOT / "configs" / "plate_rules.yaml",
    images_dir: str | Path | None = None,
    val_ratio: float = 0.15,
    test_ratio: float | None = None,
    video_id_manifest: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Normalize M3 labels and write shared 2/3-column train/val/test manifests."""
    source = _resolve(labels_path)
    if not source.is_file():
        raise FileNotFoundError(f"Không tìm thấy nhãn OCR: {source}")
    rules = _load_rules(rules_path)
    image_root = _resolve(images_dir) if images_dir is not None else None
    video_ids = _load_video_id_manifest(video_id_manifest, image_root or source.parent)
    rows: list[dict[str, str]] = []
    rejected: list[tuple[int, str, str]] = []
    charset = set(PLATE_CHARSET)
    for line_no, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) not in (2, 3, 4):
            rejected.append((line_no, "", "expected image_path<TAB>PLATE_TEXT[<TAB>layout[<TAB>video_id]]"))
            continue
        image_ref, raw_text = parts[0].strip(), parts[1].strip()
        layout = "plate_1line"
        video_id = ""
        if len(parts) == 3:
            third = parts[2].strip()
            if third in {"plate_1line", "plate_2line"}:
                layout = third
            else:
                # Also accept image<TAB>label<TAB>video_id for early manifests.
                video_id = third
        elif len(parts) == 4:
            if parts[2].strip() not in {"plate_1line", "plate_2line"} or not parts[3].strip():
                rejected.append((line_no, image_ref, "4-column rows must be image<TAB>label<TAB>layout<TAB>video_id"))
                continue
            layout, video_id = parts[2].strip(), parts[3].strip()
        clean = normalize_plate_text(raw_text)
        validation = validate_vn_plate(clean, rules)
        invalid_chars = sorted(set(clean) - charset)
        if invalid_chars:
            rejected.append((line_no, image_ref, f"unsupported characters: {''.join(invalid_chars)}"))
            continue
        if not clean or not validation.valid:
            reason = getattr(validation, "rejected_reason", None) or "invalid Vietnamese plate format"
            rejected.append((line_no, image_ref, str(reason)))
            continue
        if image_root is not None:
            image_path = Path(image_ref).expanduser()
            image_path = image_path.resolve() if image_path.is_absolute() else (image_root / image_path).resolve()
            if not image_path.is_file():
                rejected.append((line_no, image_ref, "image file not found"))
                continue
            try:
                image_ref = image_path.relative_to(image_root).as_posix()
            except ValueError:
                image_ref = str(image_path)
        video_id = video_id or video_ids.get(_normalize_manifest_image(image_ref, image_root)) or video_ids.get(image_ref) or _infer_video_id(image_ref) or ""
        rows.append({"image": image_ref, "text": clean, "layout": layout, "video_id": video_id})

    if test_ratio is None:
        train_rows, val_rows = _split_by_group(rows, val_ratio, seed)
        splits = {"train": train_rows, "val": val_rows}
    else:
        if not 0.0 <= val_ratio < 1.0 or not 0.0 <= test_ratio < 1.0 or val_ratio + test_ratio >= 1.0:
            raise ValueError("val_ratio và test_ratio phải không âm và có tổng nhỏ hơn 1")
        ratios = (1.0 - val_ratio - test_ratio, val_ratio, test_ratio)
        splits = _split_by_video_id(rows, ratios=ratios, seed=seed)
    output = _resolve(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for split, split_rows in splits.items():
        # PP-OCR's SimpleDataSet consumes exactly image_path<TAB>label.
        (output / f"{split}.txt").write_text(
            "".join(f"{row['image']}\t{row['text']}\n" for row in split_rows), encoding="utf-8"
        )
        # The same rows, same split, with layout retained for LPRNet.
        (output / f"{split}.tsv").write_text(
            "".join(f"{row['image']}\t{row['text']}\t{row['layout']}\n" for row in split_rows), encoding="utf-8"
        )
    with (output / "rejected.tsv").open("w", encoding="utf-8", newline="\n") as stream:
        for line_no, image_ref, reason in rejected:
            stream.write(f"{line_no}\t{image_ref}\t{reason}\n")
    split_summary = {
        name: {"samples": len(split_rows), "video_ids": sorted({row["video_id"] for row in split_rows if row["video_id"]})}
        for name, split_rows in splits.items()
    }
    if test_ratio is not None:
        (output / "video_splits.json").write_text(json.dumps(split_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"accepted": len(rows), **{name: len(value) for name, value in splits.items()},
            "rejected": len(rejected), "output": str(output), "splits": split_summary}

def _find_default_m3_dir() -> Path:
    for cand in (ROOT / "module3_ocr", ROOT / "data" / "module3_ocr"):
        if cand.is_dir():
            return cand
    return ROOT / "module3_ocr"


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chuẩn bị manifest OCR M3, tách split theo video và kiểm tra toàn vẹn dữ liệu."
    )
    parser.add_argument("--m3-dir", type=Path, default=_find_default_m3_dir())
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.50,
        help="Tỷ lệ tách từ val sang test nếu test chưa có dữ liệu (mặc định 0.50)",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Tự động lọc bỏ dòng nhãn rác (độ dài ngoài 6..11, ký tự lạ, mất ảnh) và resize ảnh lệch chuẩn về 48x224",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--labels", type=Path, help="Nguồn TSV/manifest image<TAB>plate[<TAB>layout[<TAB>video_id]]")
    parser.add_argument("--output-dir", type=Path, help="Đích manifest train/val/test khi --labels được chỉ định")
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--rules", type=Path, default=ROOT / "configs" / "plate_rules.yaml")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--ocr-test-ratio", type=float, default=None,
                        help="Tạo train/val/test manifest theo video_id; phải dùng cùng --labels")
    parser.add_argument("--video-id-manifest", type=Path)
    return parser.parse_args(argv)


def parse_ctc_file(txt_path: Path) -> list[tuple[str, str]]:
    if not txt_path.is_file():
        return []
    rows: list[tuple[str, str]] = []
    for raw_line in txt_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "\t" in line:
            rel_path, label = line.split("\t", 1)
        else:
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            rel_path, label = parts[0], parts[1]
        rows.append((rel_path.strip().replace("\\", "/"), label.strip()))
    return rows


def write_ctc_file(txt_path: Path, rows: list[tuple[str, str]]) -> None:
    content = "".join(f"{rel_p}\t{lbl}\n" for rel_p, lbl in rows)
    txt_path.write_text(content, encoding="utf-8")


def normalize_plate(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def get_base_stem(rel_path: str) -> str:
    stem = Path(rel_path).stem
    stem = re.sub(r"\.rf\.[0-9a-fA-F]+$", "", stem)
    stem = re.sub(r"_(aug|crop|plate|v)\d+.*$", "", stem, flags=re.IGNORECASE)
    return stem


def read_image_bgr(img_path: Path) -> np.ndarray | None:
    buf = np.fromfile(str(img_path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def write_image_bgr(img_path: Path, img_bgr: np.ndarray) -> bool:
    ext = img_path.suffix.lower() or ".jpg"
    ok, encoded = cv2.imencode(ext, img_bgr)
    if not ok:
        return False
    encoded.tofile(str(img_path))
    return True


def split_val_to_test_if_needed(m3_dir: Path, test_ratio: float, seed: int) -> None:
    val_txt = m3_dir / "val_ctc_48x224.txt"
    test_txt = m3_dir / "test_ctc_48x224.txt"
    val_img_dir = m3_dir / "images_48x224" / "val"
    test_img_dir = m3_dir / "images_48x224" / "test"
    test_img_dir.mkdir(parents=True, exist_ok=True)

    val_rows = parse_ctc_file(val_txt)
    test_rows = parse_ctc_file(test_txt)

    if test_rows:
        # Nếu test_ctc đã có dòng nhưng ảnh vẫn còn nằm bên val -> di chuyển nốt sang test
        moved = 0
        updated_test: list[tuple[str, str]] = []
        test_names = set()
        for rel_p, lbl in test_rows:
            fname = Path(rel_p).name
            test_names.add(fname)
            new_rel = f"images_48x224/test/{fname}"
            src_in_val = val_img_dir / fname
            dst_in_test = test_img_dir / fname
            if src_in_val.is_file() and not dst_in_test.exists():
                shutil.move(str(src_in_val), str(dst_in_test))
                moved += 1
            updated_test.append((new_rel, lbl))

        if moved > 0:
            write_ctc_file(test_txt, updated_test)
            cleaned_val = [(rp, lb) for rp, lb in val_rows if Path(rp).name not in test_names]
            write_ctc_file(val_txt, cleaned_val)
            print(f"[1/2] Đã đồng bộ {moved} ảnh từ val sang test theo test_ctc_48x224.txt.")
        else:
            print("[1/2] Tập test đã tồn tại sẵn -> giữ nguyên và chuyển sang bước kiểm tra đối chuẩn.")
        return

    if not val_rows:
        raise RuntimeError(f"Không có dữ liệu trong {val_txt} để tách tập test.")

    backup_dir = m3_dir / "backup_before_test_split"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for f in (val_txt, test_txt):
        if f.is_file():
            shutil.copy2(f, backup_dir / f.name)

    n = len(val_rows)
    uf = UnionFind(n)
    by_plate: dict[str, list[int]] = defaultdict(list)
    by_stem: dict[str, list[int]] = defaultdict(list)

    for idx, (rel_p, lbl) in enumerate(val_rows):
        pkey = normalize_plate(lbl)
        skey = get_base_stem(rel_p)
        if pkey:
            by_plate[pkey].append(idx)
        by_stem[skey].append(idx)

    for groups in (by_plate, by_stem):
        for idxs in groups.values():
            first = idxs[0]
            for other in idxs[1:]:
                uf.union(first, other)

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        clusters[uf.find(idx)].append(idx)

    cluster_ids = list(clusters.keys())
    rng = random.Random(seed)
    rng.shuffle(cluster_ids)
    cluster_ids.sort(key=lambda cid: len(clusters[cid]), reverse=True)

    target_test = int(round(n * test_ratio))
    test_indices: set[int] = set()
    for cid in cluster_ids:
        if len(test_indices) >= target_test:
            break
        test_indices.update(clusters[cid])

    new_val_rows: list[tuple[str, str]] = []
    new_test_rows: list[tuple[str, str]] = []
    moved_files = 0

    for idx, (rel_p, lbl) in enumerate(val_rows):
        fname = Path(rel_p).name
        if idx in test_indices:
            src_f = m3_dir / rel_p
            if not src_f.is_file():
                src_f = val_img_dir / fname
            dst_f = test_img_dir / fname
            if src_f.is_file():
                shutil.move(str(src_f), str(dst_f))
                moved_files += 1
            new_test_rows.append((f"images_48x224/test/{fname}", lbl))
        else:
            new_val_rows.append((f"images_48x224/val/{fname}", lbl))

    write_ctc_file(val_txt, new_val_rows)
    write_ctc_file(test_txt, new_test_rows)

    yaml_path = m3_dir / "data.yaml"
    if yaml_path.is_file():
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        if isinstance(cfg, dict) and "val" in cfg and "test" not in cfg:
            cfg["test"] = str(cfg["val"]).replace("val", "test")
            yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    print(
        f"[1/2] Đã tách tập test từ val: val còn {len(new_val_rows)} mẫu, "
        f"test có {len(new_test_rows)} mẫu (di chuyển {moved_files} ảnh)."
    )


def verify_and_align_m3(m3_dir: Path, clean: bool) -> dict:
    print("\n[2/2] KIỂM TRA ĐỐI CHUẨN 2 CHIỀU & CHẤT LƯỢNG NHÃN MODULE 3:")
    split_plates: dict[str, set[str]] = {sp: set() for sp in SPLITS}
    full_report: dict[str, dict] = {}

    for sp in SPLITS:
        txt_path = m3_dir / f"{sp}_ctc_48x224.txt"
        img_dir = m3_dir / "images_48x224" / sp
        rows = parse_ctc_file(txt_path)

        disk_files = (
            {p.name: p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS}
            if img_dir.is_dir()
            else {}
        )

        seen_paths: set[str] = set()
        duplicate_rows: list[str] = []
        missing_images: list[str] = []
        corrupt_images: list[str] = []
        wrong_size_images: list[tuple[str, tuple[int, int]]] = []
        bad_labels: list[tuple[str, str, str]] = []
        wrong_split_prefix: list[str] = []

        cleaned_rows: list[tuple[str, str]] = []
        resized_count = 0

        for rel_p, lbl in rows:
            expected_prefix = f"images_48x224/{sp}/"
            if not rel_p.startswith(expected_prefix):
                wrong_split_prefix.append(rel_p)

            if rel_p in seen_paths:
                duplicate_rows.append(rel_p)
                continue
            seen_paths.add(rel_p)

            img_path = m3_dir / rel_p
            if not img_path.is_file():
                missing_images.append(rel_p)
                continue

            img = read_image_bgr(img_path)
            if img is None:
                corrupt_images.append(rel_p)
                continue

            h, w = img.shape[:2]
            if (h, w) != (EXPECTED_H, EXPECTED_W):
                wrong_size_images.append((rel_p, (h, w)))
                if clean:
                    resized = cv2.resize(img, (EXPECTED_W, EXPECTED_H), interpolation=cv2.INTER_CUBIC)
                    if write_image_bgr(img_path, resized):
                        resized_count += 1

            norm_lbl = normalize_plate(lbl)
            invalid_chars = sorted(set(norm_lbl) - VALID_VN_CHARS)
            label_issue = None
            if len(norm_lbl) < 6 or len(norm_lbl) > 11:
                label_issue = f"độ dài bất thường ({len(norm_lbl)} ký tự)"
            elif invalid_chars:
                label_issue = f"ký tự ngoài bộ 31 ({''.join(invalid_chars)})"

            if label_issue is not None:
                bad_labels.append((rel_p, lbl, label_issue))
                if clean:
                    continue

            split_plates[sp].add(norm_lbl)
            cleaned_rows.append((rel_p, norm_lbl))

        referenced_names = {Path(rp).name for rp, _ in (cleaned_rows if clean else rows)}
        orphan_images = sorted(set(disk_files.keys()) - referenced_names)

        if clean:
            write_ctc_file(txt_path, cleaned_rows)

        print(f"\n  === Tập [{sp.upper()}] ===")
        print(f"    - Số dòng trong {txt_path.name:22s}: {len(rows)} (sau lọc: {len(cleaned_rows)})")
        print(f"    - Số ảnh thực tế trong images_48x224/{sp:5s}: {len(disk_files)}")
        print(f"    - Dòng bị thiếu file ảnh trên đĩa         : {len(missing_images)}")
        print(f"    - Ảnh mồ côi trên đĩa (chưa có trong txt) : {len(orphan_images)}")
        print(f"    - Ảnh lỗi không đọc được                  : {len(corrupt_images)}")
        print(f"    - Ảnh lệch kích thước khác {EXPECTED_H}x{EXPECTED_W}         : {len(wrong_size_images)}" + (f" (đã resize {resized_count})" if clean else ""))
        print(f"    - Dòng trùng lặp trong txt                : {len(duplicate_rows)}")
        print(f"    - Nhãn bất thường / dummy / ký tự lạ      : {len(bad_labels)}")

        if bad_labels:
            for rp, lb, reason in bad_labels[:5]:
                print(f"        * Nhãn lỗi: {Path(rp).name} -> '{lb}' [{reason}]")
        if missing_images:
            for rp in missing_images[:5]:
                print(f"        * Thiếu ảnh: {rp}")
        if orphan_images:
            for fn in orphan_images[:5]:
                print(f"        * Ảnh mồ côi: {fn}")

        full_report[sp] = {
            "txt_rows": len(rows),
            "clean_rows": len(cleaned_rows),
            "disk_images": len(disk_files),
            "missing_images": len(missing_images),
            "orphan_images": len(orphan_images),
            "corrupt_images": len(corrupt_images),
            "wrong_size_images": len(wrong_size_images),
            "duplicate_rows": len(duplicate_rows),
            "bad_labels": len(bad_labels),
            "bad_label_examples": [{"file": rp, "label": lb, "reason": rs} for rp, lb, rs in bad_labels[:20]],
        }

    # Kiểm tra trùng mã biển số xuyên tập
    print("\n  === KIỂM TRA DATA LEAKAGE MÃ BIỂN SỐ XUYÊN TẬP ===")
    leak_summary: dict[str, int] = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sorted(split_plates[a] & split_plates[b])
        leak_summary[f"{a}_vs_{b}"] = len(overlap)
        print(f"    - {a:5s} vs {b:5s}: {len(overlap)} mã biển số trùng" + (f" (vd: {overlap[:5]})" if overlap else ""))

    full_report["cross_split_plate_overlap"] = leak_summary
    (m3_dir / "m3_alignment_audit.json").write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nĐã lưu báo cáo chi tiết tại: {m3_dir / 'm3_alignment_audit.json'}")
    return full_report


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.labels is not None:
        if args.output_dir is None:
            raise ValueError("--output-dir is required with --labels")
        report = prepare_ocr_dataset(
            args.labels, args.output_dir, rules_path=args.rules, images_dir=args.images_dir,
            val_ratio=args.val_ratio, test_ratio=args.ocr_test_ratio,
            video_id_manifest=args.video_id_manifest, seed=args.seed,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    m3_dir = args.m3_dir.resolve()
    if not m3_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục Module 3: {m3_dir}")

    split_val_to_test_if_needed(m3_dir, test_ratio=args.test_ratio, seed=args.seed)
    verify_and_align_m3(m3_dir, clean=args.clean)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
