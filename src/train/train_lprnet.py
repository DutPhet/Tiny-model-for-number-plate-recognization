"""Huan luyen Module 3: LPRNet + CTC.
Vi du: python src/train/train_lprnet.py --data datasets/processed/module3_ocr --epochs 80
"""
import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.lprnet_ocr import DEFAULT_IMG_SIZE, build_lprnet, ctc_greedy_decode
from train.lpr_dataset import LPRDataset, load_charset, lpr_collate_fn

PROJECT_ROOT = SRC_DIR.parent


class ModelEMA:
    def __init__(self, model, decay=0.999, tau=1000.0):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def atomic_torch_save(obj, path: Path):
    """Ghi file tam roi os.replace de khong hong checkpoint neu bi ngat giua chung."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        cur = [i + 1]
        for j, cb in enumerate(b):
            cur.append(min(prev[j + 1] + 1, cur[j] + 1, prev[j] + (ca != cb)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def evaluate(model, loader, idx2char, device):
    model.eval()
    exact = total = dist = chars = 0
    samples = []
    for imgs, _, _, gts in loader:
        decoded = ctc_greedy_decode(model(imgs.to(device)), idx2char)
        for gt, (pred, _) in zip(gts, decoded):
            total += 1
            exact += int(pred == gt)
            dist += levenshtein(gt, pred)
            chars += max(1, len(gt))
            if len(samples) < 4:
                samples.append((gt, pred))
    return exact / max(1, total), max(0.0, 1.0 - dist / max(1, chars)), samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(PROJECT_ROOT / "datasets/processed/module3_ocr"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "runs/lprnet/module3_ocr"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img-h", type=int, default=DEFAULT_IMG_SIZE[0])
    ap.add_argument("--img-w", type=int, default=DEFAULT_IMG_SIZE[1])
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(args.data)
    img_size = (args.img_h, args.img_w)
    charset = load_charset(data)
    char2idx = {c: i + 1 for i, c in enumerate(charset)}
    idx2char = {i + 1: c for i, c in enumerate(charset)}
    num_classes = len(charset) + 1

    train_ds = LPRDataset(data / "train", char2idx, img_size, True, not args.no_cache)
    val_ds = LPRDataset(data / "val", char2idx, img_size, False, not args.no_cache)
    kw = dict(num_workers=args.workers, collate_fn=lpr_collate_fn)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=len(train_ds) > args.batch, **kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, **kw)

    model = build_lprnet(num_classes, args.dropout).to(device)
    model.eval()
    with torch.no_grad():
        T = model(torch.zeros(1, 3, *img_size, device=device)).shape[0]
    model.train()
    before_n = len(train_ds.samples)
    keep_idx = [i for i, (_, t) in enumerate(train_ds.samples) if 2 * len(t) + 1 <= T]
    if len(keep_idx) < before_n:
        train_ds.samples = [train_ds.samples[i] for i in keep_idx]
        if train_ds.cache:
            train_ds.cache = [train_ds.cache[i] for i in keep_idx]
        print(f"[!] Da bo {before_n - len(train_ds.samples)} mau train qua dai cho CTC (2*len+1 > T={T}).")
    if not train_ds.samples:
        raise RuntimeError(f"Khong con mau train hop le nao voi T={T}. Hay tang --img-w.")
    max_len = max(len(t) for _, t in train_ds.samples)
    print(f"[i] T (buoc CTC) = {T} | nhan dai nhat = {max_len} | classes = {num_classes}")

    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    ema = ModelEMA(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = max(1, min(args.warmup, args.epochs // 4))

    def lr_lambda(ep):  # ep tinh tu 0
        if ep < warm:
            return 0.05 + 0.95 * ep / warm
        prog = (ep - warm) / max(1, args.epochs - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_p, last_p = out / "best.pth", out / "last.pth"
    start, best_acc, history = 1, -1.0, []

    if args.resume and last_p.exists():
        ck = torch.load(last_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["raw_model_state"])
        ema.ema.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer_state"])
        sched.load_state_dict(ck["scheduler_state"])
        if "scaler_state" in ck:
            scaler.load_state_dict(ck["scaler_state"])
        start, best_acc = int(ck["epoch"]) + 1, float(ck.get("best_plate_acc", -1.0))
        history = ck.get("history", [])
        print(f"[i] Tiep tuc tu epoch {start} (best plate acc {best_acc * 100:.2f}%)")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[i] LPRNet | params={n_params:,} | img={img_size} | train={len(train_ds)} val={len(val_ds)} | charset='{charset}'")

    for epoch in range(start, args.epochs + 1):
        model.train()
        t0, total = time.perf_counter(), 0.0
        for step, (imgs, tgt, tlen, _) in enumerate(train_loader, 1):
            imgs, tgt, tlen = imgs.to(device), tgt.to(device), tlen.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                lp = model(imgs).float()
            ilen = torch.full((imgs.size(0),), lp.shape[0], dtype=torch.long, device=device)
            loss = ctc(lp, tgt, ilen, tlen)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            total += loss.item()
            if step % 50 == 0 or step == len(train_loader):
                print(f"\r   Epoch {epoch:03d}/{args.epochs} [{step}/{len(train_loader)}] loss {loss.item():.4f}", end="")

        sched.step()
        avg = total / max(1, len(train_loader))
        plate_acc, char_acc, samples = evaluate(ema.ema, val_loader, idx2char, device)
        lr_now = opt.param_groups[0]["lr"]
        history.append({"epoch": epoch, "lr": lr_now, "train_ctc_loss": avg,
                        "val_plate_acc": plate_acc, "val_char_acc": char_acc})
        print(f"\rEpoch [{epoch:03d}/{args.epochs}] ({time.perf_counter() - t0:.1f}s) lr {lr_now:.2e} | loss {avg:.4f} | "
              f"plate {plate_acc * 100:.2f}% | char {char_acc * 100:.2f}% | " + " ".join(f"{g}->{p}" for g, p in samples[:3]))

        payload = {
            "charset": charset, "char2idx": char2idx, "idx2char": idx2char, "num_classes": num_classes,
            "img_size": img_size, "dropout": args.dropout, "epoch": epoch,
            "best_plate_acc": max(best_acc, plate_acc), "history": history,
            "model_state": ema.ema.state_dict(), "raw_model_state": model.state_dict(),
            "optimizer_state": opt.state_dict(), "scheduler_state": sched.state_dict(),
            "scaler_state": scaler.state_dict(),
        }
        atomic_torch_save(payload, last_p)
        if plate_acc > best_acc:
            best_acc = plate_acc
            atomic_torch_save(payload, best_p)

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        df = pd.DataFrame(history)
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        ax[0].plot(df.epoch, df.train_ctc_loss); ax[0].set_title("CTC loss"); ax[0].grid(alpha=.3)
        ax[1].plot(df.epoch, df.val_plate_acc * 100, label="Plate acc %")
        ax[1].plot(df.epoch, df.val_char_acc * 100, "--", label="Char acc %")
        ax[1].set_title(f"Validation (best plate {best_acc * 100:.2f}%)"); ax[1].legend(); ax[1].grid(alpha=.3)
        plt.tight_layout(); plt.savefig(out / "training_curves.png", dpi=150)
    except Exception as e:
        print(f"[!] Khong ve duoc do thi: {e}")
    print(f"[i] Xong. Best plate acc = {best_acc * 100:.2f}% -> {best_p}")


if __name__ == "__main__":
    main()
