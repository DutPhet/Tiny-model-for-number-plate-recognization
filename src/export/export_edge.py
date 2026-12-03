"""Xuat ca 3 module sang dinh dang trien khai tren thiet bi bien.
  python src/export/export_edge.py --format onnx
  python src/export/export_edge.py --format engine --half            # TensorRT (Jetson / GPU NVIDIA)
  python src/export/export_edge.py --format ncnn                     # Raspberry Pi / di dong
LPRNet luon xuat ONNX (batch dong) va doi chieu so lieu voi PyTorch bang onnxruntime.
"""
import argparse
import inspect
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app.config import find_weights
from models.lprnet_ocr import load_lprnet


def export_lprnet(path: Path, out_dir: Path, opset: int = 17):
    model, idx2char, (h, w) = load_lprnet(path, device="cpu")
    dummy = torch.randn(1, 3, h, w)
    out = out_dir / "lprnet.onnx"
    kw = dict(opset_version=opset, input_names=["input"], output_names=["log_probs"],
              dynamic_axes={"input": {0: "batch"}, "log_probs": {1: "batch"}})
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    torch.onnx.export(model, dummy, str(out), **kw)
    charset = "".join(idx2char[i] for i in sorted(idx2char))
    Path(str(out) + ".json").write_text(json.dumps({"charset": charset, "img_size": [h, w]}), encoding="utf-8")
    print(f"[i] LPRNet ONNX: {out}")
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        x = torch.randn(2, 3, h, w)
        ref = model(x).detach().numpy()
        got = sess.run(None, {"input": x.numpy()})[0]
        print(f"[i] Sai lech toi da PyTorch vs ONNX: {np.abs(ref - got).max():.2e}")
    except Exception as e:
        print(f"[!] Bo qua kiem tra onnxruntime: {e}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m1", default="")
    ap.add_argument("--m2", default="")
    ap.add_argument("--m3", default="")
    ap.add_argument("--format", default="onnx", help="onnx | engine | openvino | ncnn | tflite | coreml")
    ap.add_argument("--imgsz1", type=int, default=640)
    ap.add_argument("--imgsz2", type=int, default=384)
    ap.add_argument("--half", action="store_true", help="FP16 (GPU / TensorRT)")
    ap.add_argument("--int8", action="store_true", help="INT8 (can du lieu hieu chinh, xem docs Ultralytics)")
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "export"))
    a = ap.parse_args()

    from ultralytics import YOLO
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for mod, custom, imgsz in [(1, a.m1, a.imgsz1), (2, a.m2, a.imgsz2)]:
        w = find_weights(mod, custom)
        print(f"[i] Xuat Module {mod}: {w} -> {a.format}")
        kw = dict(format=a.format, imgsz=imgsz, half=a.half, int8=a.int8)
        if a.format == "onnx":
            kw.update(simplify=True, dynamic=False)
        res = YOLO(str(w)).export(**kw)
        src_exp = Path(str(res))
        if src_exp.is_file():
            dst_exp = out_dir / f"m{mod}_{'vehicle' if mod == 1 else 'plate'}{src_exp.suffix}"
            shutil.copy2(src_exp, dst_exp)
            print(f"[i] -> {dst_exp}")
        else:
            print(f"[i] -> {res}")

    export_lprnet(find_weights(3, a.m3), out_dir)
    print("\n[i] Xong. Dung --m1/--m2/--m3 voi file da xuat trong runs/export/ khi chay run_alpr.py.")


if __name__ == "__main__":
    main()
