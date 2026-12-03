"""Dataset + augmentation cho OCR LPRNet (CTC). KHONG lat ngang anh (ky tu se bi dao)."""
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.lprnet_ocr import DEFAULT_IMG_SIZE, DEFAULT_VN_CHARS, array_to_tensor, plate_to_array

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_image_unicode(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return None if data.size == 0 else cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_charset(data_root: Path) -> str:
    for f in (Path(data_root) / "charset.txt", SRC_DIR.parent / "configs" / "charset.txt"):
        if f.exists():
            chars = re.sub(r"[^A-Z0-9]", "", f.read_text(encoding="utf-8").upper())
            if chars:
                return "".join(dict.fromkeys(chars))
    return DEFAULT_VN_CHARS


def augment_plate(img: np.ndarray) -> np.ndarray:
    """Mo phong dieu kien dashcam: nghieng nhe, sang/toi, blur chuyen dong, bien o xa, nen JPEG, nhieu."""
    h, w = img.shape[:2]
    if random.random() < 0.6:
        ang = random.uniform(-4, 4)
        sc = random.uniform(0.92, 1.05)
        shear = random.uniform(-0.08, 0.08)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
        M[0, 1] += shear
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if random.random() < 0.7:
        a, b = random.uniform(0.6, 1.4), random.uniform(-35, 35)
        img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    if random.random() < 0.15:  # canh ban dem
        img = np.clip(255.0 * (img / 255.0) ** random.uniform(1.4, 2.2) * random.uniform(0.5, 0.9), 0, 255).astype(np.uint8)
    if random.random() < 0.25:
        if random.random() < 0.5:
            k = random.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)
        else:  # blur chuyen dong ngang
            k = random.choice([3, 5, 7])
            kernel = np.zeros((k, k), np.float32)
            kernel[k // 2, :] = 1.0 / k
            img = cv2.filter2D(img, -1, kernel)
    if random.random() < 0.3:  # bien o xa: thu nho roi phong to
        s = random.uniform(0.4, 0.8)
        small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if random.random() < 0.3:
        q = random.randint(25, 70)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if random.random() < 0.3:
        noise = np.random.normal(0, random.uniform(3, 10), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


class LPRDataset(Dataset):
    """split_dir/{images/ hoac truc tiep anh} + labels.txt (moi dong: ten_file<TAB>chuoi_bien)."""

    def __init__(self, split_dir, char2idx: dict, img_size=DEFAULT_IMG_SIZE, is_train=True,
                 cache_ram=True, unwrap_2line=True):
        self.split_dir = Path(split_dir)
        self.img_dir = self.split_dir / "images" if (self.split_dir / "images").exists() else self.split_dir
        self.char2idx = char2idx
        self.img_size = tuple(img_size)
        self.is_train = is_train
        self.unwrap_2line = unwrap_2line
        self.samples = self._load_annotations()
        self.cache = []
        if cache_ram:
            for p, _ in self.samples:
                self.cache.append(self._load_array(p))
            mb = len(self.cache) * self.img_size[0] * self.img_size[1] * 3 / 1024 ** 2
            print(f"   [OCR {'Train' if is_train else 'Val'}] Da cache {len(self.cache)} anh ~{mb:.1f} MB")

    def _clean(self, text: str) -> str:
        clean = re.sub(r"[^A-Z0-9]", "", text.strip().upper())
        return "".join(c for c in clean if c in self.char2idx)

    def _load_annotations(self):
        imgs = {p.name: p for p in self.img_dir.iterdir() if p.suffix.lower() in IMG_EXTS}
        stems = {p.stem: p for p in imgs.values()}
        f = self.split_dir / "labels.txt"
        if not f.exists() or f.stat().st_size == 0:
            alt = self.split_dir.parent / f"{self.split_dir.name}_ctc.txt"
            if alt.exists() and alt.stat().st_size > 0:
                f = alt
        if not f.exists():
            raise FileNotFoundError(
                f"Khong tim thay {self.split_dir / 'labels.txt'} hoac {self.split_dir.name}_ctc.txt. "
                "Chay scripts/prepare_data.py ocr truoc."
            )
        samples = []
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t") if "\t" in line else line.split(maxsplit=1)
            if len(parts) != 2:
                continue
            name = Path(parts[0]).name
            p = imgs.get(name) or stems.get(Path(name).stem)
            lbl = self._clean(parts[1])
            if p is not None and lbl:
                samples.append((p, lbl))
        if not samples:
            raise RuntimeError(f"Khong doc duoc mau OCR hop le nao trong {f}")
        return samples

    def _load_array(self, path):
        img = read_image_unicode(path)
        if img is None:
            img = np.zeros((self.img_size[0], self.img_size[1], 3), np.uint8)
        if self.unwrap_2line:
            return plate_to_array(img, self.img_size)
        return cv2.resize(img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_CUBIC)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, text = self.samples[idx]
        img = self.cache[idx].copy() if self.cache else self._load_array(path)
        if self.is_train:
            img = augment_plate(img)
        ids = torch.tensor([self.char2idx[c] for c in text], dtype=torch.long)
        return array_to_tensor(img)[0], ids, len(ids), text


def lpr_collate_fn(batch):
    imgs, ids, lens, texts = zip(*batch)
    return torch.stack(imgs), torch.cat(ids), torch.tensor(lens, dtype=torch.long), list(texts)
