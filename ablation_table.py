"""Ablyatsiya jadvali va grafigi: segmentatsiya, ikkinchi tarmoq va CBAM hissasi.

  python ablation_table.py --runs runs --out results

Kerakli tajribalar run_experiments.bat ichida bor (1-3 bosqichlar) va evaluate.py bilan baholangan bo'lishi kerak.
Natija: results/ablation.csv, results/ablation.md, results/ablation.png
"""
import argparse
import json
from pathlib import Path

import pandas as pd

# (run nomi, tavsif, S, B, A)
CONFIGS = [
    ("efficientnetv2_s", "EfficientNetV2-S", "–", "–", "–"),
    ("convnext_tiny", "ConvNeXt-Tiny", "–", "–", "–"),
    ("efficientnetv2_s_seg", "EfficientNetV2-S + S", "+", "–", "–"),
    ("convnext_tiny_seg", "ConvNeXt-Tiny + S", "+", "–", "–"),
    ("hybrid", "Gibrid, segmentatsiyasiz", "–", "+", "+"),
    ("hybrid_noatt_seg", "Gibrid, CBAM'siz", "+", "+", "–"),
    ("hybrid_seg", "Gibrid, to'liq (taklif etilgan)", "+", "+", "+"),
]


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

    rows, missing = [], []
    for run, name, s, b, att in CONFIGS:
        lab, field = load(a.runs, run, a.lab), load(a.runs, run, a.field)
        if lab is None or field is None:
            missing.append(run)
            continue
        rows.append({"Konfiguratsiya": name, "S": s, "B": b, "A": att,
                     "PV aniqlik, %": round(lab["accuracy"] * 100, 2), "PV F1": round(lab["f1_macro"], 4),
                     "PD aniqlik, %": round(field["accuracy"] * 100, 2), "PD F1": round(field["f1_macro"], 4),
                     "Parametrlar, mln": round(lab["params_m"], 1), "Vaqt, ms": round(lab["latency_ms"], 1)})
    if missing:
        print("Hali baholanmagan tajribalar:", ", ".join(missing))
    if not rows:
        raise SystemExit("Natija yo'q.")
    df = pd.DataFrame(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "ablation.csv", index=False, encoding="utf-8-sig")
    (out / "ablation.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    print(df.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams["font.family"] = "DejaVu Serif"
    x = np.arange(len(df)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 3.8))
    b1 = ax.bar(x - w / 2, df["PV aniqlik, %"], w, color="#bdbdbd", edgecolor="black", lw=0.6, label="PlantVillage (laboratoriya)")
    b2 = ax.bar(x + w / 2, df["PD aniqlik, %"], w, color="#4d4d4d", edgecolor="black", lw=0.6, label="PlantDoc (dala)")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1, f"{r.get_height():.1f}".replace(".", ","), ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([str(i + 1) for i in x])
    ax.set_xlabel("Konfiguratsiya raqami (1-jadval bo'yicha)"); ax.set_ylabel("Aniqlik, %"); ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "ablation.png", dpi=300)
    print(f"Saqlandi: {out / 'ablation.csv'}, {out / 'ablation.png'}")


if __name__ == "__main__":
    main()
