from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shutil
import urllib.request
import cv2


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() or (parent / "src").is_dir():
            return parent
    return here.parents[2]


ROOT = _find_project_root()
DEFAULT_M2_DIR = ROOT / "data" / "m2_dataset"
DEFAULT_TRASH_DIR = ROOT / "data" / "m2_dataset_filtered_out"
DEFAULT_WEIGHT_CACHE = ROOT / "weights" / "pretrained_plate_detector.pt"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")

# Danh sách nguồn trọng số YOLO chuyên biệt phát hiện biển số (từ mạnh nhất -> nhẹ hơn)
HF_PLATE_CANDIDATES = [
    (
        "morsetechlab/yolov11-license-plate-detection",
        "license-plate-finetune-v1x.pt",
        "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1x.pt",
    ),
    (
        "keremberke/yolov8m-license-plate",
        "best.pt",
        "https://huggingface.co/keremberke/yolov8m-license-plate/resolve/main/best.pt",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dùng mô hình mạnh dò biển số, tự điền nhãn M2 và chỉ giữ lại ảnh xe có biển số."
    )
    parser.add_argument("--m2-dir", type=Path, default=DEFAULT_M2_DIR)
    parser.add_argument("--trash-dir", type=Path, default=DEFAULT_TRASH_DIR)
    parser.add_argument(
        "--model",
        type=str,
        default="auto",
        help="'auto' (tự tải YOLO11x/YOLOv8m plate hoặc YOLOv8x-Worldv2), hoặc đường dẫn file .pt cục bộ",
    )
    parser.add_argument("--conf", type=float, default=0.30, help="Ngưỡng tin cậy bắt biển số (mặc định 0.30)")
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=384, help="Kích thước suy luận M2 (đặc tả v5.1: 384)")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--min-plate-w", type=int, default=16, help="Chiều rộng biển tối thiểu (px, đặc tả §3.3)")
    parser.add_argument("--min-plate-h", type=int, default=8, help="Chiều cao biển tối thiểu (px, đặc tả §3.3)")
    parser.add_argument(
        "--aspect-split",
        type=float,
        default=2.2,
        help="Ngưỡng w/h phân biệt plate_1line (>=2.2) và plate_2line (<2.2)",
    )
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def download_strong_plate_model(cache_path: Path) -> Path | None:
    if cache_path.is_file() and cache_path.stat().st_size > 1_000_000:
        return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    for repo_id, filename, url in HF_PLATE_CANDIDATES:
        print(f"[Model] Đang tải mô hình phát hiện biển số mạnh: {repo_id}/{filename} ...")
        tmp_path = cache_path.with_suffix(".tmp")
        try:
            urllib.request.urlretrieve(url, str(tmp_path))
            if tmp_path.is_file() and tmp_path.stat().st_size > 1_000_000:
                tmp_path.replace(cache_path)
                print(f"[Model] Đã lưu trọng số tại: {cache_path}")
                return cache_path
        except Exception as exc:
            print(f"[Model] Không tải được {repo_id}: {exc}")
            if tmp_path.exists():
                tmp_path.unlink()
    return None


def load_detector(model_arg: str):
    if model_arg != "auto":
        if "world" in model_arg.lower():
            from ultralytics import YOLOWorld

            m = YOLOWorld(model_arg)
            m.set_classes(["license plate", "number plate"])
            return m, f"YOLOWorld ({model_arg})"
        from ultralytics import YOLO

        return YOLO(model_arg), f"YOLO ({model_arg})"

    downloaded = download_strong_plate_model(DEFAULT_WEIGHT_CACHE)
    if downloaded is not None:
        from ultralytics import YOLO

        return YOLO(str(downloaded)), f"Dedicated Plate Detector ({downloaded.name})"

    print("[Model] Chuyển sang mô hình mở YOLOv8x-Worldv2 (yolov8x-worldv2.pt)...")
    from ultralytics import YOLOWorld

    m = YOLOWorld("yolov8x-worldv2.pt")
    m.set_classes(["license plate", "number plate"])
    return m, "YOLOWorld (yolov8x-worldv2.pt)"


def move_to_trash(img_path: Path, lbl_path: Path, trash_dir: Path, reason: str, split: str) -> None:
    dst_img_dir = trash_dir / reason / "images" / split
    dst_lbl_dir = trash_dir / reason / "labels" / split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    shutil.move(str(img_path), str(dst_img_dir / img_path.name))
    if lbl_path.is_file():
        shutil.move(str(lbl_path), str(dst_lbl_dir / lbl_path.name))


def main() -> None:
    args = parse_args()
    m2_dir = args.m2_dir.resolve()
    trash_dir = args.trash_dir.resolve()

    if not m2_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục M2: {m2_dir}")

    detector, model_label = load_detector(args.model)
    print(f"[1/2] Đang chạy {model_label} để lọc và gán nhãn biển số (conf={args.conf}, imgsz={args.imgsz})...")

    use_half = str(args.device).lower() != "cpu"
    stats = Counter()
    cls_counts = Counter()

    for split in SPLITS:
        img_dir = m2_dir / "images" / split
        lbl_dir = m2_dir / "labels" / split
        if not img_dir.is_dir():
            continue
        lbl_dir.mkdir(parents=True, exist_ok=True)

        to_predict: list[tuple[Path, Path]] = []
        kept_existing = 0

        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"

            # Nếu file nhãn đã có sẵn nội dung (đã gán nhãn trước đó) -> giữ nguyên
            if lbl_path.is_file():
                existing_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if existing_lines:
                    kept_existing += 1
                    stats[f"kept_{split}"] += 1
                    for ln in existing_lines:
                        cls_counts[int(ln.split()[0])] += 1
                    continue

            to_predict.append((img_path, lbl_path))

        kept_auto = 0
        removed_no_plate = 0

        for start in range(0, len(to_predict), args.batch):
            chunk = to_predict[start : start + args.batch]
            results = detector.predict(
                source=[str(item[0]) for item in chunk],
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                half=use_half,
                device=args.device,
                verbose=False,
            )

            for (img_path, lbl_path), res in zip(chunk, results):
                h_img, w_img = res.orig_shape[:2]
                yolo_lines: list[str] = []

                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy_list = res.boxes.xyxy.cpu().tolist()
                    conf_list = res.boxes.conf.cpu().tolist()

                    # Sắp xếp giảm dần theo confidence
                    dets = sorted(zip(xyxy_list, conf_list), key=lambda x: x[1], reverse=True)
                    for (x1, y1, x2, y2), _ in dets:
                        x1 = max(0.0, min(float(x1), float(w_img)))
                        y1 = max(0.0, min(float(y1), float(h_img)))
                        x2 = max(0.0, min(float(x2), float(w_img)))
                        y2 = max(0.0, min(float(y2), float(h_img)))

                        pw = x2 - x1
                        ph = y2 - y1
                        if pw < args.min_plate_w or ph < args.min_plate_h:
                            continue

                        # Phân loại 1 dòng (0) vs 2 dòng (1) theo tỉ lệ w/h
                        plate_cls = 0 if (pw / max(ph, 1e-6)) >= args.aspect_split else 1
                        cx = ((x1 + x2) / 2.0) / w_img
                        cy = ((y1 + y2) / 2.0) / h_img
                        bw = pw / w_img
                        bh = ph / h_img

                        yolo_lines.append(f"{plate_cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                        cls_counts[plate_cls] += 1

                if yolo_lines:
                    lbl_path.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
                    kept_auto += 1
                    stats[f"kept_{split}"] += 1
                else:
                    move_to_trash(img_path, lbl_path, trash_dir, "no_plate", split)
                    removed_no_plate += 1
                    stats["removed_no_plate"] += 1

        print(
            f"[{split:5s}] Giữ lại {stats[f'kept_{split}']:5d} ảnh có biển "
            f"(sẵn có: {kept_existing}, auto-detect: {kept_auto}) | "
            f"Đã loại bỏ không có biển: {removed_no_plate}"
        )

    for cache_file in (m2_dir / "labels").glob("*.cache"):
        cache_file.unlink()

    print("\n[2/2] HOÀN TẤT LỌC & GÁN NHÃN BIỂN SỐ MODULE 2:")
    print(f"  - Tổng ảnh có biển giữ lại : train={stats['kept_train']}, val={stats['kept_val']}, test={stats['kept_test']}")
    print(f"  - Phân bố lớp biển số      : plate_1line(0)={cls_counts[0]}, plate_2line(1)={cls_counts[1]}")
    print(f"  - Tổng ảnh không biển đã bỏ: {stats['removed_no_plate']} (lưu tại {trash_dir / 'no_plate'})")


if __name__ == "__main__":
    main()