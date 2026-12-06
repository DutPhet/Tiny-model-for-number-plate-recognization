from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import shutil
import yaml


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() or (parent / "src").is_dir():
            return parent
    return here.parents[2]


ROOT = _find_project_root()
DEFAULT_FRAMES_DIR = ROOT / "frames"
DEFAULT_VN_VEH_DIR = ROOT / "vietnam-vehicle-detection.v1i.yolov11 (1)"
DEFAULT_OUT_DIR = ROOT / "data" / "m1_dataset_4cls"

TARGET_NAMES = ["car", "motorcycle", "truck", "bus"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# COCO class_id -> M1 v5.1 class_id (0: car, 1: motorcycle, 2: truck, 3: bus)
COCO_TO_M1: dict[int, int] = {
    2: 0,  # car -> car
    3: 1,  # motorcycle -> motorcycle
    7: 2,  # truck -> truck
    5: 3,  # bus -> bus
}

# Dự phòng nếu bộ vietnam-vehicle-detection chưa chạy remap_vietnam_vehicle.py
ROBOFLOW_OLD_NAMES = ["bus", "car", "motorcycle", "truck"]
ROBOFLOW_TO_M1: dict[int, int] = {
    0: 3,  # bus -> 3
    1: 0,  # car -> 0
    2: 1,  # motorcycle -> 1
    3: 2,  # truck -> 2
}

# Six-class source-order ID mapping into the fixed M1 target order.
# Source ID 0 is dropped; source ID 3 is merged into target class 0.
LEGACY_SIX_TO_M1: tuple[int | None, ...] = (None, 1, 0, 0, 2, 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chỉ auto-label thư mục frames, chia train/val/test theo prefix trước '_', và gộp nhãn gốc vietnam-vehicle-detection."
    )
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR)
    parser.add_argument("--vn-veh-dir", type=Path, default=DEFAULT_VN_VEH_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model", default="yolo11x.pt", help="Model pretrained COCO chỉ dùng gán nhãn cho frames")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def get_group_key(stem: str) -> str:
    """Lấy toàn bộ phần tên trước dấu '_' đầu tiên (vd: '1206 (1)_f000000' -> '1206 (1)')."""
    return stem.split("_", 1)[0]


def split_groups_no_leakage(
    grouped_images: dict[str, list[Path]],
    seed: int,
    ratios: dict[str, float] | None = None,
) -> dict[str, str]:
    if ratios is None:
        ratios = {"train": 0.70, "val": 0.15, "test": 0.15}

    splits = ("train", "val", "test")
    groups = list(grouped_images.keys())
    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=lambda g: len(grouped_images[g]), reverse=True)

    group_to_split: dict[str, str] = {}
    counts = {s: 0 for s in splits}
    total = sum(len(v) for v in grouped_images.values())
    targets = {s: total * ratios[s] for s in splits}

    if len(groups) >= 3:
        val_g = groups[-2]
        test_g = groups[-1]
        group_to_split[val_g] = "val"
        group_to_split[test_g] = "test"
        counts["val"] += len(grouped_images[val_g])
        counts["test"] += len(grouped_images[test_g])

    for g in groups:
        if g in group_to_split:
            continue
        best_split = max(splits, key=lambda s: targets[s] - counts[s])
        group_to_split[g] = best_split
        counts[best_split] += len(grouped_images[g])

    return group_to_split


def auto_label_and_split_frames(
    frames_dir: Path,
    out_dir: Path,
    *,
    model_path: str,
    conf: float,
    iou: float,
    imgsz: int,
    batch: int,
    device: str,
    seed: int,
) -> tuple[Counter[str], Counter[int]]:
    from ultralytics import YOLO

    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục frames tại: {frames_dir}")

    all_images = sorted(p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not all_images:
        raise ValueError(f"Thư mục {frames_dir} không có ảnh hợp lệ.")

    grouped: dict[str, list[Path]] = defaultdict(list)
    for img_p in all_images:
        grouped[get_group_key(img_p.stem)].append(img_p)

    print(f"[1/3] Đọc {len(all_images)} ảnh từ '{frames_dir}' ({len(grouped)} nhóm video):")
    for g, imgs in sorted(grouped.items()):
        print(f"      - Nhóm '{g}': {len(imgs)} ảnh")

    group_to_split = split_groups_no_leakage(grouped, seed=seed)

    split_groups: dict[str, set[str]] = defaultdict(set)
    for g, sp in group_to_split.items():
        split_groups[sp].add(g)
    assert len(split_groups["train"] & split_groups["val"]) == 0
    assert len(split_groups["train"] & split_groups["test"]) == 0
    assert len(split_groups["val"] & split_groups["test"]) == 0

    print(f"[2/3] Auto-label RIÊNG cho 'frames' bằng {model_path} (conf={conf}, agnostic_nms=True)...")
    model = YOLO(model_path)

    img_counts: Counter[str] = Counter()
    box_counts: Counter[int] = Counter()

    for start in range(0, len(all_images), batch):
        chunk = all_images[start : start + batch]
        results = model.predict(
            source=[str(p) for p in chunk],
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            classes=list(COCO_TO_M1.keys()),
            agnostic_nms=True,
            device=device,
            verbose=False,
        )

        for img_p, res in zip(chunk, results):
            dst_split = group_to_split[get_group_key(img_p.stem)]
            dst_img_dir = out_dir / "images" / dst_split
            dst_lbl_dir = out_dir / "labels" / dst_split
            dst_img_dir.mkdir(parents=True, exist_ok=True)
            dst_lbl_dir.mkdir(parents=True, exist_ok=True)

            out_stem = f"frames__{img_p.stem}"
            shutil.copy2(img_p, dst_img_dir / f"{out_stem}{img_p.suffix.lower()}")

            yolo_lines: list[str] = []
            if res.boxes is not None and len(res.boxes) > 0:
                cls_arr = res.boxes.cls.cpu().tolist()
                xywhn_arr = res.boxes.xywhn.cpu().tolist()
                for coco_cls, (cx, cy, w, h) in zip(cls_arr, xywhn_arr):
                    coco_id = int(coco_cls)
                    if coco_id not in COCO_TO_M1 or w < 0.01 or h < 0.01:
                        continue
                    m1_id = COCO_TO_M1[coco_id]
                    cx = min(max(float(cx), 0.0), 1.0)
                    cy = min(max(float(cy), 0.0), 1.0)
                    w = min(max(float(w), 0.0), 1.0)
                    h = min(max(float(h), 0.0), 1.0)
                    yolo_lines.append(f"{m1_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                    box_counts[m1_id] += 1

            (dst_lbl_dir / f"{out_stem}.txt").write_text(
                ("\n".join(yolo_lines) + "\n") if yolo_lines else "",
                encoding="utf-8",
            )
            img_counts[dst_split] += 1

    return img_counts, box_counts


def merge_existing_vietnam_vehicle(vn_dir: Path, out_dir: Path) -> tuple[Counter[str], Counter[int]]:
    """Copy nguyên nhãn gốc của vietnam-vehicle-detection, KHÔNG chạy model gán lại."""
    if not vn_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục vietnam-vehicle-detection: {vn_dir}")

    yaml_path = vn_dir / "data.yaml"
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) if yaml_path.is_file() else {}
    current_names = [str(x).strip() for x in cfg.get("names", [])]

    if current_names == TARGET_NAMES:
        id_map = {0: 0, 1: 1, 2: 2, 3: 3}
    elif current_names == ROBOFLOW_OLD_NAMES:
        id_map = ROBOFLOW_TO_M1
    elif len(current_names) == len(LEGACY_SIX_TO_M1):
        id_map = dict(enumerate(LEGACY_SIX_TO_M1))
    else:
        raise ValueError(f"Thứ tự lớp trong {yaml_path} không hợp lệ: {current_names}")

    split_aliases = {
        "train": "train",
        "valid": "val",
        "val": "val",
        "test": "test",
    }

    img_counts: Counter[str] = Counter()
    box_counts: Counter[int] = Counter()

    print(f"[3/3] Gộp nhãn gốc (không auto-label) từ '{vn_dir.name}'...")
    for src_split, dst_split in split_aliases.items():
        src_img_dir = vn_dir / src_split / "images"
        src_lbl_dir = vn_dir / src_split / "labels"
        if not src_img_dir.is_dir():
            continue

        dst_img_dir = out_dir / "images" / dst_split
        dst_lbl_dir = out_dir / "labels" / dst_split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_p in sorted(src_img_dir.iterdir()):
            if not img_p.is_file() or img_p.suffix.lower() not in IMG_EXTS:
                continue

            out_stem = f"vnveh__{img_p.stem}"
            shutil.copy2(img_p, dst_img_dir / f"{out_stem}{img_p.suffix.lower()}")

            src_lbl = src_lbl_dir / f"{img_p.stem}.txt"
            copied_lines: list[str] = []
            if src_lbl.is_file():
                for line in src_lbl.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    old_id = int(parts[0])
                    if old_id not in id_map:
                        raise ValueError(f"Class ID lạ {old_id} trong {src_lbl}")
                    new_id = id_map[old_id]
                    if new_id is None:
                        continue
                    copied_lines.append(" ".join([str(new_id), *parts[1:]]))
                    box_counts[new_id] += 1

            (dst_lbl_dir / f"{out_stem}.txt").write_text(
                ("\n".join(copied_lines) + "\n") if copied_lines else "",
                encoding="utf-8",
            )
            img_counts[dst_split] += 1

    return img_counts, box_counts


def write_data_yaml(out_dir: Path) -> None:
    data_cfg = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(TARGET_NAMES),
        "names": TARGET_NAMES,
    }
    (out_dir / "data.yaml").write_text(
        yaml.safe_dump(data_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.resolve()

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    f_imgs, f_boxes = auto_label_and_split_frames(
        args.frames_dir,
        out_dir,
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        seed=args.seed,
    )
    v_imgs, v_boxes = merge_existing_vietnam_vehicle(args.vn_veh_dir, out_dir)
    write_data_yaml(out_dir)

    print("\n=== HOÀN TẤT DATASET M1 (4 LỚP CHUẨN v5.1) ===")
    print(f"Thư mục đầu ra: {out_dir}")
    for sp in ("train", "val", "test"):
        print(f"  - {sp:5s}: {f_imgs[sp] + v_imgs[sp]:5d} ảnh (frames: {f_imgs[sp]}, vn_vehicle gốc: {v_imgs[sp]})")

    print("\nPhân bố bounding boxes theo 4 lớp:")
    for idx, name in enumerate(TARGET_NAMES):
        print(f"  - {idx}: {name:10s} -> {f_boxes[idx] + v_boxes[idx]:6d} boxes (frames: {f_boxes[idx]}, vn_vehicle gốc: {v_boxes[idx]})")


if __name__ == "__main__":
    main()
