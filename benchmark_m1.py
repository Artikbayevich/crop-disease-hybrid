"""8 ta asos modelni laboratoriya va dala tasvirlarida solishtirish (aniqlik, farq, tezlik).

  python benchmark_m1.py --runs runs --out results

Natija: results/m1_table.csv, m1_table.md, m1_gap.png (3-rasm), m1_efficiency.png (4-rasm)
Eng yaxshi modelning PlantDoc xatoliklar matritsasi: runs/<model>/eval_test_plantdoc/confusion_matrix.png (5-rasm)
"""
import argparse
import json
from pathlib import Path

import pandas as pd

MODELS = [("vgg16", "VGG16"), ("resnet50", "ResNet50"), ("mobilenetv3", "MobileNetV3-L"),
          ("efficientnet_b0", "EfficientNet-B0"), ("efficientnetv2_s", "EfficientNetV2-S"),
          ("convnext_tiny", "ConvNeXt-T"), ("swin_tiny", "Swin-T"), ("vit_small", "ViT-S/16")]


def load(runs, run, test):
    f = Path(runs) / run / f"eval_{test}" / "metrics.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--lab", default="test")
    p.add_argument("--field", default="test_plantdoc")
    a = p.parse_args()

    rows = []
    for run, name in MODELS:
        lab, field = load(a.runs, run, a.lab), load(a.runs, run, a.field)
        if not (lab and field):
            print("Baholanmagan:", run)
            continue
        rows.append({"Model": name, "run": run,
                     "PV aniqlik, %": round(lab["accuracy"] * 100, 2), "PV F1": round(lab["f1_macro"], 4),
                     "PD aniqlik, %": round(field["accuracy"] * 100, 2), "PD F1": round(field["f1_macro"], 4),
                     "Farq, f.p.": round((lab["accuracy"] - field["accuracy"]) * 100, 2),
                     "Parametrlar, mln": round(lab["params_m"], 1), "Vaqt, ms": round(lab["latency_ms"], 1)})
    if not rows:
        raise SystemExit("Natija yo'q.")
    df = pd.DataFrame(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.drop(columns="run").to_csv(out / "m1_table.csv", index=False, encoding="utf-8-sig")
    (out / "m1_table.md").write_text(df.drop(columns="run").to_markdown(index=False), encoding="utf-8")
    print(df.drop(columns="run").to_string(index=False))
    best = df.sort_values("PD aniqlik, %", ascending=False).iloc[0]
    print(f"\nDalada eng yaxshi: {best['Model']} ({best['PD aniqlik, %']} %). "
          f"5-rasm: {Path(a.runs) / best['run'] / ('eval_' + a.field) / 'confusion_matrix.png'}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams["font.family"] = "DejaVu Serif"
    x = np.arange(len(df)); w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for off, col, c, lab in [(-w / 2, "PV aniqlik, %", "#bdbdbd", "PlantVillage (laboratoriya)"),
                             (w / 2, "PD aniqlik, %", "#4d4d4d", "PlantDoc (dala)")]:
        bars = ax.bar(x + off, df[col], w, color=c, edgecolor="black", lw=0.6, label=lab)
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1, f"{r.get_height():.1f}".replace(".", ","), ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(df["Model"], rotation=20, fontsize=8)
    ax.set_ylabel("Aniqlik, %"); ax.set_ylim(0, 110); ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "m1_gap.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(df["Parametrlar, mln"], df["PD aniqlik, %"], s=40, c="black")
    for _, r in df.iterrows():
        ax.annotate(r["Model"], (r["Parametrlar, mln"], r["PD aniqlik, %"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("Parametrlar soni, mln (logarifmik shkala)"); ax.set_ylabel("PlantDoc aniqligi, %")
    ax.grid(alpha=.3); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "m1_efficiency.png", dpi=300); plt.close(fig)
    print(f"Saqlandi: {out}")


if __name__ == "__main__":
    main()
