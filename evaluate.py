"""O'qitilgan modelni test to'plam(lar)ida baholash.

  python evaluate.py --run runs/hybrid_seg --splits splits/pv --tests test test_plantdoc

Har bir test uchun runs/<run>/eval_<test>/ ichida:
  metrics.json, report.txt, confusion_matrix.png
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from torch.utils.data import DataLoader

from core.data import LeafDataset, build_transforms, split_csv
from core.models import build_model, count_params


def load_run(run, device):
    ckpt = torch.load(Path(run) / "best.pt", map_location=device, weights_only=False)
    model = build_model(ckpt["model"], len(ckpt["classes"]), pretrained=False, img_size=ckpt["img_size"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict(model, dl, device, amp, tta=False):
    """tta=True: test vaqtida augmentatsiya (asl + gorizontal + vertikal aks), ehtimollar o'rtachasi."""
    ys, ps = [], []
    for x, y in dl:
        x = x.to(device, non_blocking=True)
        views = [x, x.flip(3), x.flip(2)] if tta else [x]
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            prob = sum(model(v).float().softmax(1) for v in views) / len(views)
        ys.append(y); ps.append(prob.argmax(1).cpu())
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


@torch.no_grad()
def latency_ms(model, device, img_size, n=100):
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(10):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def plot_cm(cm, classes, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = len(classes)
    size = min(24, max(6, k * 0.45))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    short = [c.replace("___", ": ").replace("_", " ")[:28] for c in classes]
    ax.set_xticks(range(k)); ax.set_xticklabels(short, rotation=90, fontsize=7)
    ax.set_yticks(range(k)); ax.set_yticklabels(short, fontsize=7)
    ax.set_xlabel("Bashorat qilingan sinf"); ax.set_ylabel("Haqiqiy sinf"); ax.set_title(title)
    if k <= 20:
        for i in range(k):
            for j in range(k):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                            color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--tests", nargs="+", default=["test"], help="splits ichidagi CSV nomlari (kengaytmasiz)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tta", action="store_true", help="test vaqtida augmentatsiya")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    model, ckpt = load_run(a.run, device)
    classes, img_size = ckpt["classes"], ckpt["img_size"]
    n_params = count_params(model)
    size_mb = (Path(a.run) / "best.pt").stat().st_size / 2**20
    ms = latency_ms(model, device, img_size)

    for test in a.tests:
        ds = LeafDataset(split_csv(a.splits, test, ckpt["segment"]), build_transforms(False, img_size))
        dl = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers, pin_memory=amp)
        y, pr = predict(model, dl, device, amp, a.tta)
        if a.tta:
            test_name = f"{test}_tta"
        else:
            test_name = test
        present = sorted(set(y.tolist()))  # tashqi testda faqat mavjud sinflar bo'yicha
        prec, rec, f1, _ = precision_recall_fscore_support(y, pr, labels=present, average="macro", zero_division=0)
        m = {"run": Path(a.run).name, "model": ckpt["model"], "segment": ckpt["segment"], "test": test_name,
             "n_images": int(len(y)), "accuracy": float(accuracy_score(y, pr)),
             "precision_macro": float(prec), "recall_macro": float(rec), "f1_macro": float(f1),
             "params_m": n_params / 1e6, "size_mb": size_mb, "latency_ms": ms, "device": str(device)}
        out = Path(a.run) / f"eval_{test_name}"
        out.mkdir(exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        rep = classification_report(y, pr, labels=present, target_names=[classes[i] for i in present],
                                    digits=4, zero_division=0)
        (out / "report.txt").write_text(rep, encoding="utf-8")
        cm = confusion_matrix(y, pr, labels=present)
        plot_cm(cm, [classes[i] for i in present], out / "confusion_matrix.png", f"{m['run']} — {test_name}")
        print(f"[{test_name}] n={m['n_images']} acc={m['accuracy']:.4f} F1={m['f1_macro']:.4f} "
              f"| {m['params_m']:.2f} M param, {size_mb:.1f} MB, {ms:.1f} ms/rasm")


if __name__ == "__main__":
    main()
