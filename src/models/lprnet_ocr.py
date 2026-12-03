"""
Module 3: LPRNet (License Plate Recognition Network) + CTC.

LPRNet la CNN thuan (khong RNN, khong attention) ~0.35M tham so, rat hop de chay tren edge
va de luong tu hoa INT8. Day la ban viet lai 2D gon gang theo y tuong cua LPRNet goc:
  - SmallBasicBlock (1x1 -> 3x1 -> 1x3 -> 1x1) de bat dac trung doc/ngang voi it tham so.
  - "Container": gop dac trung cua nhieu tang (da chuan hoa) roi conv 1x1 ra logits.

Dau vao : (B, 3, H, W), mac dinh H=48, W=192
Dau ra  : (T, B, num_classes) la log_softmax, T = W // 4 (dung truc tiep voi nn.CTCLoss(blank=0)).
"""
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Index 0 danh rieng cho CTC blank. Khong co I, J, O, Q, W (khong dung tren bien VN).
DEFAULT_VN_CHARS = "0123456789ABCDEFGHKLMNPRSTUVXYZ"
DEFAULT_IMG_SIZE = (48, 192)  # (H, W)


class SmallBasicBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        m = max(c_out // 4, 8)
        self.block = nn.Sequential(
            nn.Conv2d(c_in, m, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(m, m, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(inplace=True),
            nn.Conv2d(m, m, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(m, c_out, kernel_size=1),
        )

    def forward(self, x):
        return self.block(x)


def _bn_relu(c: int):
    return [nn.BatchNorm2d(c), nn.ReLU(inplace=True)]


class LPRNet(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.num_classes = num_classes
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1), *_bn_relu(64))
        self.pool1 = nn.MaxPool2d(3, stride=1, padding=1)
        self.block1 = nn.Sequential(SmallBasicBlock(64, 128), *_bn_relu(128))            # (H, W)
        self.pool2 = nn.MaxPool2d(3, stride=2, padding=1)                                 # (H/2, W/2)
        self.block2 = nn.Sequential(
            SmallBasicBlock(128, 256), *_bn_relu(256),
            SmallBasicBlock(256, 256), *_bn_relu(256),
        )
        self.pool3 = nn.MaxPool2d(3, stride=2, padding=1)                                 # (H/4, W/4)
        self.drop = nn.Dropout(dropout)
        self.conv_seq = nn.Sequential(nn.Conv2d(256, 256, (1, 3), padding=(0, 1)), *_bn_relu(256))
        self.head = nn.Conv2d(128 + 256 + 256, num_classes, kernel_size=1)

    @staticmethod
    def _norm(f: torch.Tensor) -> torch.Tensor:
        # chuan hoa theo nang luong trung binh de cac tang cung thang do truoc khi noi
        return f / torch.sqrt(f.pow(2).mean(dim=(1, 2, 3), keepdim=True) + 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.stem(x))
        f1 = self.block1(x)
        f2 = self.block2(self.pool2(f1))
        f3 = self.conv_seq(self.drop(self.pool3(f2)))

        if torch.onnx.is_in_onnx_export():
            f1 = F.avg_pool2d(f1, kernel_size=4, stride=4)
            f2 = F.avg_pool2d(f2, kernel_size=2, stride=2)
        else:
            size = f3.shape[2:]
            f1 = F.adaptive_avg_pool2d(f1, size)
            f2 = F.adaptive_avg_pool2d(f2, size)
        fused = torch.cat([self._norm(f1), self._norm(f2), self._norm(f3)], dim=1)
        logits = self.head(self.drop(fused))        # (B, C, h, w)
        logits = logits.mean(dim=2)                 # gap chieu cao -> (B, C, T)
        logits = logits.permute(2, 0, 1)            # (T, B, C)
        return F.log_softmax(logits.float(), dim=-1)


def build_lprnet(num_classes: int = len(DEFAULT_VN_CHARS) + 1, dropout: float = 0.3) -> LPRNet:
    return LPRNet(num_classes=num_classes, dropout=dropout)


# --------------------------------------------------------------------------------------
# Tien xu ly bien so
# --------------------------------------------------------------------------------------
def unwrap_two_line_plate(plate_bgr: np.ndarray, out_h: int = DEFAULT_IMG_SIZE[0],
                          out_w: int = DEFAULT_IMG_SIZE[1]) -> np.ndarray:
    """Bien 2 dong (h/w > 0.65) -> cat theo duong it canh doc nhat o giua roi ghep thanh 1 dai ngang."""
    if plate_bgr is None or plate_bgr.size == 0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    h, w = plate_bgr.shape[:2]
    if (h / max(w, 1)) > 0.65 and h >= 20:
        gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
        row_energy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=1)
        y0 = int(h * 0.35)
        y1 = max(y0 + 1, int(h * 0.65))
        split_y = y0 + int(np.argmin(row_energy[y0:y1]))

        top = plate_bgr[:min(h, split_y + 2), :]
        bot = plate_bgr[max(0, split_y - 2):, :]
        half_w = out_w // 2
        top = cv2.resize(top, (half_w, out_h), interpolation=cv2.INTER_CUBIC)
        bot = cv2.resize(bot, (out_w - half_w, out_h), interpolation=cv2.INTER_CUBIC)
        return np.concatenate([top, bot], axis=1)

    return cv2.resize(plate_bgr, (out_w, out_h), interpolation=cv2.INTER_CUBIC)


def plate_to_array(plate_bgr: np.ndarray, img_size=DEFAULT_IMG_SIZE) -> np.ndarray:
    """Anh bien (BGR, kich thuoc bat ky) -> uint8 BGR (H, W, 3) da unwrap + resize."""
    return unwrap_two_line_plate(plate_bgr, out_h=img_size[0], out_w=img_size[1])


def array_to_tensor(arr_bgr: np.ndarray) -> torch.Tensor:
    """uint8 BGR (H, W, 3) -> float tensor (1, 3, H, W), chuan hoa (x - 127.5) / 128."""
    x = (arr_bgr.astype(np.float32) - 127.5) / 128.0
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0)


def preprocess_plate(plate_bgr: np.ndarray, img_size=DEFAULT_IMG_SIZE) -> torch.Tensor:
    return array_to_tensor(plate_to_array(plate_bgr, img_size))


# --------------------------------------------------------------------------------------
# Giai ma CTC
# --------------------------------------------------------------------------------------
def ctc_greedy_decode(log_probs: torch.Tensor, idx_to_char: dict) -> list:
    """log_probs: (T, B, C). Tra ve list[(text, do_tin_cay_trung_binh)]."""
    max_probs, max_idx = log_probs.float().exp().max(dim=-1)  # (T, B)
    max_probs = max_probs.cpu().numpy()
    max_idx = max_idx.cpu().numpy()
    T, B = max_idx.shape
    results = []
    for b in range(B):
        chars, confs, prev = [], [], 0
        for t in range(T):
            idx = int(max_idx[t, b])
            if idx != 0 and idx != prev:
                ch = idx_to_char.get(idx, "")
                if ch:
                    chars.append(ch)
                    confs.append(float(max_probs[t, b]))
            prev = idx
        results.append(("".join(chars), float(np.mean(confs)) if confs else 0.0))
    return results


# --------------------------------------------------------------------------------------
# Nap checkpoint (.pth hoac .onnx)
# --------------------------------------------------------------------------------------
class _OnnxLPRNet:
    """Wrapper onnxruntime co giao dien goi giong PyTorch LPRNet."""

    def __init__(self, onnx_path: Path, device: str = "cpu"):
        import onnxruntime as ort

        avail = ort.get_available_providers()
        provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (
            str(device).startswith("cuda") and "CUDAExecutionProvider" in avail
        ) else ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(onnx_path), providers=provs)
        self.input_name = self.sess.get_inputs()[0].name

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        out = self.sess.run(None, {self.input_name: x.detach().cpu().float().numpy()})[0]
        return torch.from_numpy(out)

    def parameters(self):
        return iter(())


def load_lprnet(path, device="cpu", half: bool = False):
    """Tra ve (model, idx2char, img_size). Ho tro .pth (PyTorch) va .onnx (onnxruntime)."""
    p = Path(path)
    if p.suffix.lower() == ".onnx":
        import json

        meta_p = Path(str(p) + ".json")
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        charset = meta.get("charset", DEFAULT_VN_CHARS)
        img_size = tuple(meta.get("img_size", DEFAULT_IMG_SIZE))
        idx2char = {i + 1: ch for i, ch in enumerate(charset)}
        return _OnnxLPRNet(p, device=str(device)), idx2char, img_size

    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    charset = ckpt.get("charset", DEFAULT_VN_CHARS)
    num_classes = int(ckpt.get("num_classes", len(charset) + 1))
    model = build_lprnet(num_classes=num_classes, dropout=float(ckpt.get("dropout", 0.3)))
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device).eval()
    if half and torch.device(device).type == "cuda":
        model = model.half()
    idx2char = {i + 1: ch for i, ch in enumerate(charset)}
    img_size = tuple(ckpt.get("img_size", DEFAULT_IMG_SIZE))
    return model, idx2char, img_size
