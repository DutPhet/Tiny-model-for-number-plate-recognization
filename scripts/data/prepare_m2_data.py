from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import re
import shutil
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
DEFAULT_SRC_DIR = ROOT / "vietnam-vehicle-detection.v1i.yolov11 (1)"
DEFAULT_OUT_DIR = ROOT / "data" / "m2_dataset"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
M2_PLATE_NAMES = ["plate_1line", "plate_2line"]
PAD_RATIO = 0.08  # Theo đặc tả v5.1 mục 3.2 & 5.1


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gộp nguồn ảnh xe, cắt ROI hợp lệ và chia dataset biển số M2 không rò rỉ theo xe."
    )
    parser.add_argument("--src-dir", type=Path, action="append", dest="src_dirs",
                        help="Nguồn YOLO xe; lặp cờ này để gộp nhiều bộ nguồn.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--pad-ratio", type=float, default=PAD_RATIO, help="Tỷ lệ mở rộng khung xe mỗi cạnh (mặc định 0.08)")
    parser.add_argument("--min-side", type=int, default=32, help="Bỏ qua khung xe nhỏ hơn ngưỡng pixel này")
    parser.add_argument("--sim-thresh", type=float, default=0.90, help="Ngưỡng cosine similarity coi là cùng 1 xe")
    parser.add_argument("--hash-thresh", type=int, default=8, help="Ngưỡng khoảng cách Hamming dHash (0..64) coi là cùng 1 xe")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Cho phép thay toàn bộ thư mục đầu ra hiện có.")
    return parser.parse_args(argv)


def normalize_roboflow_stem(stem: str) -> str:
    """Chuẩn hóa tên gốc trước '.rf.<hash>' để gom các bản augment của cùng 1 ảnh."""
    cleaned = re.sub(r"\.rf\.[0-9a-fA-F]+$", "", stem)
    cleaned = re.sub(r"_(jpg|jpeg|png|bmp|webp)$", "", cleaned, flags=re.IGNORECASE)
    return cleaned


def compute_crop_signature(crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính 64-bit dHash và vector đặc trưng hình thái + màu sắc L2-normalized (768D)."""
    # 1. dHash 64-bit (9x8 grayscale)
    gray_small = cv2.cvtColor(cv2.resize(crop_bgr, (9, 8), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    dhash_bits = (gray_small[:, 1:] > gray_small[:, :-1]).astype(np.uint8).reshape(-1)

    # 2. Spatial luminance descriptor (16x16)
    gray_16 = cv2.cvtColor(cv2.resize(crop_bgr, (16, 16), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_16 = (gray_16 - float(gray_16.mean())) / (float(gray_16.std()) + 1e-6)
    spatial_vec = gray_16.reshape(-1)
    spatial_norm = np.linalg.norm(spatial_vec)
    if spatial_norm > 1e-8:
        spatial_vec = spatial_vec / spatial_norm

    # 3. HSV 3D color histogram (8x8x8 = 512 bins)
    hsv_64 = cv2.cvtColor(cv2.resize(crop_bgr, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv_64], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]).reshape(-1).astype(np.float32)
    hist_norm = np.linalg.norm(hist)
    if hist_norm > 1e-8:
        hist = hist / hist_norm

    feat = np.concatenate([0.65 * spatial_vec, 0.35 * hist], axis=0).astype(np.float32)
    feat_norm = np.linalg.norm(feat)
    if feat_norm > 1e-8:
        feat = feat / feat_norm
    return dhash_bits, feat


def load_class_names(src_dir: Path) -> list[str]:
    yaml_path = src_dir / "data.yaml"
    if not yaml_path.is_file():
        return ["car", "motorcycle", "truck", "bus"]
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = [str(x).strip() for x in cfg.get("names", [])]
    return names if names else ["car", "motorcycle", "truck", "bus"]


def collect_crops(
    src_dir: Path,
    pad_ratio: float,
    min_side: int,
) -> list[dict]:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn: {src_dir}")

    class_names = load_class_names(src_dir)
    records: list[dict] = []
    skipped_small = 0
    seen_files: set[Path] = set()

    for orig_split in ("train", "valid", "val", "test"):
        img_dir = src_dir / orig_split / "images"
        lbl_dir = src_dir / orig_split / "labels"
        if not img_dir.is_dir():
            continue

        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue
            resolved_img = img_path.resolve()
            if resolved_img in seen_files:
                continue
            seen_files.add(resolved_img)

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                continue

            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                continue

            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h_img, w_img = img.shape[:2]
            base_stem = normalize_roboflow_stem(img_path.stem)

            for box_idx, line in enumerate(lines):
                parts = line.split()
                cls_id = int(parts[0])
                cls_name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"cls{cls_id}"
                if cls_name == "bicycle":
                    continue

                cx, cy, bw, bh = map(float, parts[1:5])
                x1 = (cx - bw / 2.0) * w_img
                y1 = (cy - bh / 2.0) * h_img
                x2 = (cx + bw / 2.0) * w_img
                y2 = (cy + bh / 2.0) * h_img

                pad_w = (x2 - x1) * pad_ratio
                pad_h = (y2 - y1) * pad_ratio
                cx1 = max(0, int(round(x1 - pad_w)))
                cy1 = max(0, int(round(y1 - pad_h)))
                cx2 = min(w_img, int(round(x2 + pad_w)))
                cy2 = min(h_img, int(round(y2 + pad_h)))

                if (cx2 - cx1) < min_side or (cy2 - cy1) < min_side:
                    skipped_small += 1
                    continue

                crop = img[cy1:cy2, cx1:cx2].copy()
                dhash_bits, feat = compute_crop_signature(crop)
                out_name = f"vnveh_{orig_split}__{img_path.stem}__v{box_idx:03d}_{cls_name}.jpg"

                records.append(
                    {
                        "idx": len(records),
                        "orig_split": orig_split,
                        "src_image": str(img_path),
                        "image_stem": img_path.stem,
                        "base_stem": base_stem,
                        "box_idx": box_idx,
                        "vehicle_class": cls_name,
                        "crop_hw": (crop.shape[0], crop.shape[1]),
                        "crop_bgr": crop,
                        "dhash": dhash_bits,
                        "feat": feat,
                        "out_name": out_name,
                    }
                )

    print(f"[1/4] Đã cắt {len(records)} khung xe hợp lệ (bỏ qua {skipped_small} xe quá nhỏ < {min_side}px).")
    return records


def build_vehicle_clusters(
    records: list[dict],
    sim_thresh: float,
    hash_thresh: int,
) -> tuple[UnionFind, int, int]:
    """Gom các khung xe thuộc cùng ảnh gốc hoặc cùng 1 chiếc xe ở nhiều ảnh vào 1 cụm."""
    n = len(records)
    uf = UnionFind(n)

    # Nhóm 1: Cùng ảnh hoặc cùng base_stem Roboflow
    by_base_stem: dict[str, list[int]] = defaultdict(list)
    for rec in records:
        by_base_stem[rec["base_stem"]].append(rec["idx"])

    same_stem_links = 0
    for idxs in by_base_stem.values():
        first = idxs[0]
        for other in idxs[1:]:
            if uf.find(first) != uf.find(other):
                uf.union(first, other)
                same_stem_links += 1

    # Nhóm 2: Cùng 1 chiếc xe xuất hiện ở 2 ảnh khác nhau (so khớp theo từng loại xe)
    cross_img_links = 0
    by_class: dict[str, list[int]] = defaultdict(list)
    for rec in records:
        by_class[rec["vehicle_class"]].append(rec["idx"])

    for cls_name, cls_indices in by_class.items():
        m = len(cls_indices)
        if m < 2:
            continue
        feats = np.stack([records[i]["feat"] for i in cls_indices], axis=0)      # (M, 768)
        hashes = np.stack([records[i]["dhash"] for i in cls_indices], axis=0)    # (M, 64)
        base_stems = [records[i]["base_stem"] for i in cls_indices]

        chunk_size = 512
        for start in range(0, m, chunk_size):
            end = min(start + chunk_size, m)
            sim_block = feats[start:end] @ feats.T  # (B, M)
            for local_r in range(end - start):
                gi = start + local_r
                row_sim = sim_block[local_r]
                # Chỉ xét j > gi để tránh lặp
                cand = np.flatnonzero(row_sim[(gi + 1) :] >= (sim_thresh - 0.05)) + (gi + 1)
                if cand.size == 0:
                    continue
                hamming = np.count_nonzero(hashes[cand] != hashes[gi], axis=1)
                matched = cand[
                    (hamming <= hash_thresh)
                    | ((row_sim[cand] >= sim_thresh) & (hamming <= hash_thresh + 6))
                ]
                src_g = cls_indices[gi]
                for gj in matched:
                    if base_stems[gi] == base_stems[gj]:
                        continue
                    dst_g = cls_indices[int(gj)]
                    if uf.find(src_g) != uf.find(dst_g):
                        uf.union(src_g, dst_g)
                        cross_img_links += 1

    print(
        f"[2/4] Gom cụm chống leakage: {same_stem_links} liên kết cùng ảnh/stem + "
        f"{cross_img_links} liên kết trùng xe giữa các ảnh khác nhau."
    )
    return uf, same_stem_links, cross_img_links


def split_clusters(
    records: list[dict],
    uf: UnionFind,
    ratios: dict[str, float],
    seed: int,
) -> dict[int, str]:
    clusters: dict[int, list[int]] = defaultdict(list)
    for rec in records:
        clusters[uf.find(rec["idx"])].append(rec["idx"])

    cluster_ids = list(clusters.keys())
    rng = random.Random(seed)
    rng.shuffle(cluster_ids)
    cluster_ids.sort(key=lambda cid: len(clusters[cid]), reverse=True)

    splits = ("train", "val", "test")
    total = len(records)
    targets = {s: total * ratios[s] for s in splits}
    counts = {s: 0 for s in splits}
    idx_to_split: dict[int, str] = {}

    for cid in cluster_ids:
        best_split = max(splits, key=lambda s: targets[s] - counts[s])
        members = clusters[cid]
        for idx in members:
            idx_to_split[idx] = best_split
        counts[best_split] += len(members)

    print(
        f"[3/4] Đã chia {len(cluster_ids)} cụm xe độc lập -> "
        f"train={counts['train']}, val={counts['val']}, test={counts['test']}."
    )
    return idx_to_split


def verify_no_leakage(
    records: list[dict],
    uf: UnionFind,
    idx_to_split: dict[int, str],
    sim_thresh: float,
    hash_thresh: int,
    out_dir: Path,
) -> dict:
    """Kiểm chứng 0% trùng cụm/ảnh giữa 3 tập và đo cặp xe giống nhau nhất xuyên tập."""
    split_clusters: dict[str, set[int]] = defaultdict(set)
    split_stems: dict[str, set[str]] = defaultdict(set)
    split_indices: dict[str, list[int]] = defaultdict(list)

    for rec in records:
        idx = rec["idx"]
        sp = idx_to_split[idx]
        split_clusters[sp].add(uf.find(idx))
        split_stems[sp].add(rec["base_stem"])
        split_indices[sp].append(idx)

    assert len(split_clusters["train"] & split_clusters["val"]) == 0, "LEAKAGE cụm giữa train và val!"
    assert len(split_clusters["train"] & split_clusters["test"]) == 0, "LEAKAGE cụm giữa train và test!"
    assert len(split_clusters["val"] & split_clusters["test"]) == 0, "LEAKAGE cụm giữa val và test!"

    assert len(split_stems["train"] & split_stems["val"]) == 0, "LEAKAGE ảnh gốc giữa train và val!"
    assert len(split_stems["train"] & split_stems["test"]) == 0, "LEAKAGE ảnh gốc giữa train và test!"
    assert len(split_stems["val"] & split_stems["test"]) == 0, "LEAKAGE ảnh gốc giữa val và test!"

    pair_checks = [("train", "val"), ("train", "test"), ("val", "test")]
    cross_stats: dict[str, dict] = {}
    closest_examples: list[tuple[float, int, int, int, str, str]] = []

    for sp_a, sp_b in pair_checks:
        idx_a = split_indices[sp_a]
        idx_b = split_indices[sp_b]
        if not idx_a or not idx_b:
            cross_stats[f"{sp_a}_vs_{sp_b}"] = {"max_cosine_sim": 0.0, "min_dhash_hamming": 64, "suspicious_pairs": 0}
            continue

        feats_a = np.stack([records[i]["feat"] for i in idx_a], axis=0)
        feats_b = np.stack([records[i]["feat"] for i in idx_b], axis=0)
        hashes_a = np.stack([records[i]["dhash"] for i in idx_a], axis=0)
        hashes_b = np.stack([records[i]["dhash"] for i in idx_b], axis=0)

        max_sim = -1.0
        min_ham = 64
        suspicious = 0

        chunk = 512
        for s in range(0, len(idx_a), chunk):
            e = min(s + chunk, len(idx_a))
            sims = feats_a[s:e] @ feats_b.T
            local_max = float(sims.max())
            if local_max > max_sim:
                max_sim = local_max

            for r in range(e - s):
                gi = idx_a[s + r]
                row_s = sims[r]
                top_j = int(np.argmax(row_s))
                gj = idx_b[top_j]
                ham = int(np.count_nonzero(hashes_a[s + r] != hashes_b[top_j]))
                if ham < min_ham:
                    min_ham = ham
                closest_examples.append((float(row_s[top_j]), ham, gi, gj, sp_a, sp_b))

                # Kiểm tra nghiêm ngặt không có cặp nào vượt ngưỡng trùng xe
                high_cands = np.flatnonzero(row_s >= sim_thresh)
                for cj in high_cands:
                    h_val = int(np.count_nonzero(hashes_a[s + r] != hashes_b[int(cj)]))
                    if h_val <= hash_thresh + 6:
                        suspicious += 1

        assert suspicious == 0, f"Phát hiện {suspicious} cặp nghi trùng xe giữa {sp_a} và {sp_b}!"
        cross_stats[f"{sp_a}_vs_{sp_b}"] = {
            "max_cosine_sim": round(max_sim, 4),
            "min_dhash_hamming": min_ham,
            "suspicious_pairs": suspicious,
        }

    # Xuất ảnh lưới 10 cặp gần nhất xuyên tập để kiểm tra bằng mắt
    closest_examples.sort(key=lambda x: x[0], reverse=True)
    top_k = closest_examples[:10]
    if top_k:
        rows_img = []
        for sim_val, ham_val, gi, gj, sp_a, sp_b in top_k:
            im_a = cv2.resize(records[gi]["crop_bgr"], (160, 160))
            im_b = cv2.resize(records[gj]["crop_bgr"], (160, 160))
            cv2.putText(im_a, f"{sp_a}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.putText(im_b, f"{sp_b} s={sim_val:.2f} h={ham_val}", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
            rows_img.append(np.hstack([im_a, im_b]))
        cv2.imwrite(str(out_dir / "cross_split_closest_pairs.jpg"), np.vstack(rows_img))

    return cross_stats


def export_m2_dataset(
    records: list[dict],
    uf: UnionFind,
    idx_to_split: dict[int, str],
    out_dir: Path,
    cross_stats: dict,
    same_stem_links: int,
    cross_img_links: int,
) -> None:
    for sp in ("train", "val", "test"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    split_counts: Counter[str] = Counter()
    class_split_counts: dict[str, Counter[str]] = defaultdict(Counter)

    manifest_path = out_dir / "crops_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "cluster_id", "vehicle_class", "crop_file", "orig_split", "src_image", "box_idx", "height", "width"])

        for rec in records:
            idx = rec["idx"]
            sp = idx_to_split[idx]
            out_name = rec["out_name"]
            img_out = out_dir / "images" / sp / out_name
            lbl_out = out_dir / "labels" / sp / f"{Path(out_name).stem}.txt"

            cv2.imwrite(str(img_out), rec["crop_bgr"])
            lbl_out.write_text("", encoding="utf-8")  # File nhãn rỗng sẵn sàng để gán nhãn 2 lớp biển số

            split_counts[sp] += 1
            class_split_counts[sp][rec["vehicle_class"]] += 1
            h_c, w_c = rec["crop_hw"]
            writer.writerow([sp, uf.find(idx), rec["vehicle_class"], out_name, rec["orig_split"], rec["src_image"], rec["box_idx"], h_c, w_c])

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(M2_PLATE_NAMES),
        "names": M2_PLATE_NAMES,  # 0: plate_1line, 1: plate_2line (Đặc tả v5.1 §3.3)
    }
    (out_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    audit_report = {
        "total_crops": len(records),
        "split_counts": dict(split_counts),
        "class_breakdown": {sp: dict(cnt) for sp, cnt in class_split_counts.items()},
        "same_image_or_stem_links": same_stem_links,
        "cross_image_same_vehicle_links": cross_img_links,
        "cross_split_leakage_audit": cross_stats,
        "leakage_verified": True,
    }
    (out_dir / "leakage_audit.json").write_text(
        json.dumps(audit_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\n[4/4] HOÀN TẤT DATA MODULE 2 (0% DATA LEAKAGE) TẠI: {out_dir}")
    for sp in ("train", "val", "test"):
        print(f"  - {sp:5s}: {split_counts[sp]:5d} ảnh xe | {dict(class_split_counts[sp])}")
    print("\nKết quả kiểm toán chống rò rỉ xuyên tập:")
    for pair_name, st in cross_stats.items():
        print(
            f"  - {pair_name:13s}: max_cosine_sim={st['max_cosine_sim']:.4f}, "
            f"min_dhash_hamming={st['min_dhash_hamming']}, suspicious_pairs={st['suspicious_pairs']}"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {out_dir}; pass --overwrite to replace it")
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_dirs = args.src_dirs or [DEFAULT_SRC_DIR]
    records = []
    for source_index, source_dir in enumerate(source_dirs):
        source_records = collect_crops(source_dir.resolve(), pad_ratio=args.pad_ratio, min_side=args.min_side)
        for record in source_records:
            record["idx"] = len(records)
            record["out_name"] = f"src{source_index + 1}_{record['out_name']}"
            record["base_stem"] = f"src{source_index + 1}:{record['base_stem']}"
        records.extend(source_records)
    if not records:
        raise RuntimeError("Không cắt được khung xe nào từ thư mục nguồn.")

    uf, same_stem_links, cross_img_links = build_vehicle_clusters(
        records, sim_thresh=args.sim_thresh, hash_thresh=args.hash_thresh
    )
    ratios = {"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio}
    idx_to_split = split_clusters(records, uf, ratios=ratios, seed=args.seed)
    cross_stats = verify_no_leakage(
        records, uf, idx_to_split, sim_thresh=args.sim_thresh, hash_thresh=args.hash_thresh, out_dir=out_dir
    )
    export_m2_dataset(records, uf, idx_to_split, out_dir, cross_stats, same_stem_links, cross_img_links)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
