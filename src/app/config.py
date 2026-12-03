import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

VEHICLE_CLASSES = {1: "VEHICLE"}   # 1 lop duy nhat (khoa 1-indexed chi dung de hien thi)
COLOR_TRACK = (0, 190, 255)        # BGR: xe chua co bien
COLOR_LOCKED = (80, 230, 110)      # xe da khoa bien
COLOR_PLATE = (255, 220, 60)       # khung bien so


def _newest(root: Path, patterns):
    for pat in patterns:
        matches = sorted(root.glob(pat), key=lambda p: p.stat().st_mtime, reverse=True)
        if matches:
            return matches[0]
    return None


def find_weights(module: int, custom: str = "") -> Path:
    """module: 1 (xe, YOLO .pt/.onnx/.engine), 2 (bien, YOLO), 3 (OCR, LPRNet .pth/.onnx)."""
    if custom:
        p = Path(custom)
        if not p.is_file():
            raise FileNotFoundError(f"Khong tim thay trong so Module {module}: {p.resolve()}")
        return p

    spec = {
        1: ("yolo/module1_vehicle", ["weights/best.pt", "weights/last.pt"], "--m1"),
        2: ("yolo/module2_plate", ["weights/best.pt", "weights/last.pt"], "--m2"),
        3: ("lprnet/module3_ocr", ["best.pth", "last.pth"], "--m3"),
    }[module]
    sub, names, flag = spec
    base = PROJECT_ROOT / "runs" / sub
    for n in names:
        if (base / n).is_file():
            return base / n
    found = _newest(PROJECT_ROOT / "runs", [f"**/{Path(sub).name}/**/best.*", f"**/{Path(sub).name}/**/last.*"]) \
        if (PROJECT_ROOT / "runs").is_dir() else None
    if found:
        return found
    raise FileNotFoundError(f"Khong tim thay trong so Module {module} trong {base}. Hay truyen qua {flag}.")
