"""Huan luyen Module 1 (xe) va Module 2 (bien so) bang Ultralytics YOLO.
Vi du:
  python src/train/train_yolo.py --module 1
  python src/train/train_yolo.py --module both --epochs 100 --model yolo11n.pt
"""
import argparse
import sys
from pathlib import Path

import yaml

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_DIR.parent

MODULES = {
    1: dict(name="module1_vehicle", cfg="configs/m1_vehicle.yaml", imgsz=640, batch=16),
    2: dict(name="module2_plate", cfg="configs/m2_plate.yaml", imgsz=384, batch=32),
}


def resolve_data_yaml(cfg_rel: str, name: str) -> str:
    """Ghi de `path` bang duong dan tuyet doi de khong phu thuoc datasets_dir cua Ultralytics."""
    cfg = yaml.safe_load((PROJECT_ROOT / cfg_rel).read_text(encoding="utf-8"))
    cfg["path"] = str((PROJECT_ROOT / cfg["path"]).resolve())
    out = PROJECT_ROOT / "runs" / "yolo" / f"_{name}_data.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return str(out)


def train(module: int, args):
    from ultralytics import YOLO

    spec = MODULES[module]
    imgsz = args.imgsz or spec["imgsz"]
    batch = args.batch or spec["batch"]
    data = resolve_data_yaml(spec["cfg"], spec["name"])
    print(f"[i] Train Module {module} ({spec['name']}) | imgsz={imgsz} batch={batch} model={args.model}")

    model = YOLO(args.model)
    model.train(
        data=data, imgsz=imgsz, epochs=args.epochs, batch=batch, device=args.device or None,
        optimizer="AdamW", lr0=1e-3, cos_lr=True, warmup_epochs=3, weight_decay=1e-4,
        mosaic=1.0, close_mosaic=10, fliplr=0.5, flipud=0.0,
        degrees=0.0,                      # camera gan co dinh tren xe -> khong xoay anh
        scale=0.5, translate=0.1, hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
        amp=True, cache="ram" if not args.no_cache else False, patience=args.patience,
        workers=args.workers, project=str(PROJECT_ROOT / "runs" / "yolo"), name=spec["name"],
        exist_ok=True, resume=args.resume,
    )
    metrics = model.val(data=data, imgsz=imgsz, device=args.device or None)
    print(f"[i] Module {module}: mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f} "
          f"P={metrics.box.mp:.4f} R={metrics.box.mr:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default="both", choices=["1", "2", "both"])
    ap.add_argument("--model", default="yolov8n.pt", help="yolov8n.pt | yolo11n.pt | yolov10n.pt (NMS-free)...")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=0, help="0 = mac dinh theo module")
    ap.add_argument("--imgsz", type=int, default=0, help="0 = mac dinh theo module (640 / 384)")
    ap.add_argument("--device", default="")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--workers", type=int, default=0 if sys.platform.startswith("win") else 4)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    for m in ([1, 2] if args.module == "both" else [int(args.module)]):
        train(m, args)


if __name__ == "__main__":
    main()
