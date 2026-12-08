"""Modelni o'qitish.

Misollar:
  python train.py --model hybrid --segment --splits splits/pv
  python train.py --model convnext_tiny --splits splits/pv
  python train.py --model hybrid --segment --splits splits/pv --img-size 384 --batch-size 16 --accum 4   (katta GPU)
  python train.py --model hybrid --segment --splits splits/pv --epochs 1 --limit 300                    (tez sinov)

O'qitish usullari: transfer learning, tabaqalashtirilgan o'qitish tezligi (backbone uchun kichikroq),
AdamW + cosine (warmup bilan), label smoothing, Mixup/CutMix, drop-path, og'irliklarning EMA'si,
aralash aniqlik (AMP), gradient yig'ish, erta to'xtatish (val macro-F1 bo'yicha).

Natijalar: runs/<model>[_seg]/  -> best.pt, history.csv, curves.png, config.json
"""
import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from torch.utils.data import Subset, DataLoader

from core.data import build_transforms, LeafDataset, load_classes, split_csv
from core.models import build_model, ALL_MODELS, count_params, param_groups


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def make_loader(a, name, train, limit=None):
    ds = LeafDataset(split_csv(a.splits, name, a.segment), build_transforms(train, a.img_size, not a.light_aug))
    if limit and limit < len(ds):
        ds = Subset(ds, random.Random(0).sample(range(len(ds)), limit))
    return DataLoader(ds, batch_size=a.batch_size if train else a.batch_size * 2, shuffle=train,
                      num_workers=a.workers, pin_memory=torch.cuda.is_available(),
                      drop_last=train and len(ds) > a.batch_size, persistent_workers=a.workers > 0)


class EMA:
    """Og'irliklarning eksponensial sirpanuvchi o'rtachasi: odatda test aniqligini oshiradi."""
    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval()
        self.decay, self.steps = decay, 0
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))  # boshida tezroq moslashadi
        for e, m in zip(self.module.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                e.copy_(m)


@torch.no_grad()
def evaluate(model, dl, device, amp, channels_last):
    model.eval()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    crit = nn.CrossEntropyLoss()
    for x, y in dl:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out = model(x)
        loss_sum += crit(out.float(), y).item() * len(y); n += len(y)
        ys.append(y.cpu()); ps.append(out.argmax(1).cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return loss_sum / n, float((y == p).mean()), float(f1_score(y, p, average="macro", zero_division=0))


def plot_curves(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [h["train_loss"] for h in hist], "o-", label="o'qitish"); ax[0].plot(ep, [h["val_loss"] for h in hist], "s-", label="validatsiya")
    ax[0].set_xlabel("Epoxa"); ax[0].set_ylabel("Yo'qotish funksiyasi"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, [h["val_acc"] for h in hist], "s-", label="aniqlik"); ax[1].plot(ep, [h["val_f1"] for h in hist], "^-", label="macro-F1")
    ax[1].set_xlabel("Epoxa"); ax[1].set_ylabel("Validatsiya ko'rsatkichi"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=ALL_MODELS)
    p.add_argument("--splits", required=True, help="prepare_data.py yaratgan papka")
    p.add_argument("--segment", action="store_true", help="bargni fondan ajratishni yoqish")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--accum", type=int, default=1, help="gradient yig'ish qadamlari (samarali batch = batch*accum)")
    p.add_argument("--lr", type=float, default=1e-3, help="yangi qatlamlar uchun")
    p.add_argument("--backbone-lr-mult", type=float, default=0.1, help="backbone lr = lr * shu qiymat")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=2, help="warmup epoxalari")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--mixup", type=float, default=0.2, help="Mixup alpha (0 = o'chirilgan)")
    p.add_argument("--cutmix", type=float, default=1.0, help="CutMix alpha (0 = o'chirilgan)")
    p.add_argument("--mix-prob", type=float, default=0.5)
    p.add_argument("--smoothing", type=float, default=0.1)
    p.add_argument("--ema", type=float, default=0.9998, help="EMA decay (0 = o'chirilgan)")
    p.add_argument("--light-aug", action="store_true", help="TrivialAugment o'rniga yengil augmentatsiya")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--patience", type=int, default=8, help="erta to'xtatish")
    p.add_argument("--limit", type=int, default=None, help="tez sinov uchun train rasmlar sonini cheklash")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--compile", action="store_true", help="torch.compile (Linux'da tezroq)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs")
    p.add_argument("--run-name", default=None)
    p.add_argument("--init", default=None, help="boshlang'ich og'irliklar: oldingi run papkasi (best.pt), dala moslashtirish uchun")
    a = p.parse_args()

    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    channels_last = device.type == "cuda"
    if amp:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    classes = load_classes(a.splits)
    run = Path(a.out) / (a.run_name or (a.model + ("_seg" if a.segment else "")))
    run.mkdir(parents=True, exist_ok=True)

    train_dl = make_loader(a, "train", True, a.limit)
    val_dl = make_loader(a, "val", False, a.limit and max(64, a.limit // 4))

    model = build_model(a.model, len(classes), pretrained=not a.no_pretrained,
                        img_size=a.img_size, drop_path=a.drop_path).to(device)
    if a.init:
        ck = torch.load(Path(a.init) / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print(f"Boshlang'ich og'irliklar: {a.init} (epoxa {ck.get('epoch')})")
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    n_params = count_params(model)
    print(f"Qurilma: {device} | model: {a.model} | parametrlar: {n_params/1e6:.2f} M | sinflar: {len(classes)}")
    print(f"Train: {len(train_dl.dataset)} | Val: {len(val_dl.dataset)} | segmentatsiya: {a.segment} | "
          f"rasm o'lchami: {a.img_size} | samarali batch: {a.batch_size * a.accum}")

    opt = torch.optim.AdamW(param_groups(model, a.lr, a.backbone_lr_mult, a.weight_decay))
    steps_per_epoch = max(1, len(train_dl) // a.accum)
    total, warm = a.epochs * steps_per_epoch, a.warmup * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else
        0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    mixer = None
    if a.mixup > 0 or a.cutmix > 0:
        mixer = Mixup(mixup_alpha=a.mixup, cutmix_alpha=a.cutmix, prob=a.mix_prob,
                      label_smoothing=a.smoothing, num_classes=len(classes))
        crit = SoftTargetCrossEntropy()
    else:
        crit = nn.CrossEntropyLoss(label_smoothing=a.smoothing)
    ema = EMA(model, a.ema) if a.ema > 0 else None
    fwd = torch.compile(model) if a.compile else model

    cfg = vars(a) | {"classes": classes, "num_params": n_params, "device": str(device)}
    (run / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    hist, best_f1, bad = [], -1.0, 0
    for epoch in range(1, a.epochs + 1):
        model.train(); t0 = time.time()
        tl, tn = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if mixer is not None and len(x) % 2 == 0:
                x, y_t = mixer(x, y)
            else:
                y_t = nn.functional.one_hot(y, len(classes)).float() if mixer is not None else y
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = fwd(x)
            loss = crit(out.float(), y_t)
            scaler.scale(loss / a.accum).backward()
            if (i + 1) % a.accum == 0 or i + 1 == len(train_dl):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                if ema:
                    ema.update(model)
            tl += loss.item() * len(x); tn += len(x)
            if i % 100 == 0:
                print(f"  epoxa {epoch} [{i}/{len(train_dl)}] loss {loss.item():.4f}", flush=True)

        eval_model = ema.module if ema else model
        vl, va, vf1 = evaluate(eval_model, val_dl, device, amp, channels_last)
        h = dict(epoch=epoch, train_loss=tl / tn, val_loss=vl, val_acc=va, val_f1=vf1,
                 lr=opt.param_groups[-1]["lr"], seconds=round(time.time() - t0, 1))
        hist.append(h)
        print(f"Epoxa {epoch}/{a.epochs}: train loss {h['train_loss']:.4f} | val loss {vl:.4f} "
              f"acc {va:.4f} F1 {vf1:.4f} | {h['seconds']:.0f} s", flush=True)
        if vf1 > best_f1:
            best_f1, bad = vf1, 0
            torch.save({"model": a.model, "state_dict": eval_model.state_dict(), "classes": classes,
                        "img_size": a.img_size, "segment": a.segment, "epoch": epoch, "val_f1": vf1}, run / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("Erta to'xtatish: val F1 yaxshilanmadi."); break

    with open(run / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)
    plot_curves(hist, run / "curves.png")
    print(f"Tayyor. Eng yaxshi val F1 = {best_f1:.4f}. Natijalar: {run}")


if __name__ == "__main__":
    main()
