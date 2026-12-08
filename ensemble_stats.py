"""Statistik tahlil va ansambl (qaror darajasida birlashtirish) tajribasi. Qayta o'qitish talab qilmaydi.

  python ensemble_stats.py --splits splits\\pv

1) Har bir model uchun test va PlantDoc ehtimolliklarini saqlaydi: runs/<run>/probs_<test>.npy
2) PlantDoc aniqligi uchun 95% bootstrap ishonch oralig'ini hisoblaydi
3) Modellarni juftlikda McNemar testi bilan solishtiradi (farq tasodifiymi yoki yo'q)
4) Segmentatsiyali modellar ehtimolliklarini o'rtachalab, ansambl natijasini hisoblaydi
Natija: results/stats.md, results/ensemble.md
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from core.data import LeafDataset, build_transforms, split_csv
from evaluate import load_run

RUNS = ["vgg16", "resnet50", "mobilenetv3", "efficientnet_b0", "efficientnetv2_s", "convnext_tiny", "swin_tiny",
        "vit_small", "hybrid", "hybrid_seg", "hybrid_noatt_seg", "hybrid_swin_seg", "hybrid_lite_seg",
        "efficientnetv2_s_seg", "convnext_tiny_seg"]
ENSEMBLES = [
    ["efficientnetv2_s_seg", "convnext_tiny_seg"],
    ["efficientnetv2_s_seg", "hybrid_seg"],
    ["efficientnetv2_s_seg", "convnext_tiny_seg", "hybrid_seg"],
    ["efficientnetv2_s_seg", "hybrid"],
    ["hybrid", "hybrid_seg"],
    ["efficientnetv2_s_seg", "convnext_tiny_seg", "hybrid_seg", "hybrid_swin_seg", "hybrid_lite_seg"],
    ["efficientnetv2_s", "convnext_tiny"],
]


@torch.no_grad()
def get_probs(run, splits, test, device, workers):
    cache = Path("runs") / run / f"probs_{test}.npy"
    model, ckpt = load_run(Path("runs") / run, device)
    ds = LeafDataset(split_csv(splits, test, ckpt["segment"]), build_transforms(False, ckpt["img_size"]))
    ys = np.array([y for _, y in ds.items])
    if cache.exists():
        return np.load(cache), ys
    out = []
    for x, _ in DataLoader(ds, batch_size=64, num_workers=workers):
        x = x.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(model(x).float().softmax(1).cpu().numpy())
    p = np.concatenate(out)
    np.save(cache, p)
    return p, ys


def metrics(p, y):
    pred = p.argmax(1)
    labels = sorted(set(y.tolist()))
    return (pred == y).mean(), f1_score(y, pred, labels=labels, average="macro", zero_division=0), pred


def boot_ci(correct, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), (n, len(correct)))
    acc = correct[idx].mean(1)
    return np.percentile(acc, 2.5), np.percentile(acc, 97.5)


def mcnemar(ca, cb):
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return b, c, (binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="splits/pv")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--runs", nargs="+", default=None, help="baholanadigan run nomlari")
    ap.add_argument("--ens", nargs="+", default=None, help="ansambllar: run1+run2 ko'rinishida")
    ap.add_argument("--tag", default="", help="natija fayllari nomiga qo'shimcha")
    a = ap.parse_args()
    global RUNS, ENSEMBLES
    if a.runs: RUNS = a.runs
    if a.ens: ENSEMBLES = [e.split("+") for e in a.ens]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path("results"); out.mkdir(exist_ok=True)

    P, Y, rows = {}, {}, []
    for test in ["test", "test_plantdoc"]:
        for r in RUNS:
            if not (Path("runs") / r / "best.pt").exists():
                continue
            p, y = get_probs(r, a.splits, test, device, a.workers)
            P[(r, test)], Y[test] = p, y
            acc, f1, pred = metrics(p, y)
            lo, hi = boot_ci((pred == y).astype(float))
            rows.append({"test": test, "model": r, "acc": acc * 100, "ci95_lo": lo * 100, "ci95_hi": hi * 100, "f1": f1})
            print(f"{test:14s} {r:22s} acc {acc*100:6.2f}  [{lo*100:5.2f}; {hi*100:5.2f}]  F1 {f1:.4f}")
    single = pd.DataFrame(rows)

    erows = []
    for test in ["test", "test_plantdoc"]:
        for combo in ENSEMBLES:
            if not all((r, test) in P for r in combo):
                continue
            p = np.mean([P[(r, test)] for r in combo], axis=0)
            acc, f1, pred = metrics(p, Y[test])
            lo, hi = boot_ci((pred == Y[test]).astype(float))
            erows.append({"test": test, "ensemble": " + ".join(combo), "acc": acc * 100, "ci95_lo": lo * 100,
                          "ci95_hi": hi * 100, "f1": f1})
            print(f"{test:14s} ENS {' + '.join(combo):60s} acc {acc*100:6.2f}  F1 {f1:.4f}")
    ens = pd.DataFrame(erows)

    pd_runs = [r for r in RUNS if (r, "test_plantdoc") in P]
    y = Y["test_plantdoc"]
    corr = {r: P[(r, "test_plantdoc")].argmax(1) == y for r in pd_runs}
    mrows = [{"A": ra, "B": rb, "A to'g'ri, B xato": b, "B to'g'ri, A xato": c, "p-qiymat": pv}
             for ra, rb in itertools.combinations(pd_runs, 2) for b, c, pv in [mcnemar(corr[ra], corr[rb])]]
    mc = pd.DataFrame(mrows).sort_values("p-qiymat")

    (out / f"stats{a.tag}.md").write_text("## Yakka modellar (95% bootstrap ishonch oralig'i)\n\n" +
                                  single.to_markdown(index=False, floatfmt=".4f") +
                                  "\n\n## McNemar testi (PlantDoc)\n\n" + mc.to_markdown(index=False, floatfmt=".4f"),
                                  encoding="utf-8")
    (out / f"ensemble{a.tag}.md").write_text(ens.to_markdown(index=False, floatfmt=".4f"), encoding="utf-8")
    single.to_csv(out / f"stats_single{a.tag}.csv", index=False); ens.to_csv(out / f"ensemble{a.tag}.csv", index=False)
    mc.to_csv(out / f"mcnemar{a.tag}.csv", index=False)
    print(f"\nTayyor: results/stats{a.tag}.md, results/ensemble{a.tag}.md")


if __name__ == "__main__":
    main()
