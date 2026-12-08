"""Barcha tajriba natijalarini bitta qiyosiy jadval va grafikka yig'ish.

  python compare.py --runs runs --out results

Natija: results/comparison.csv, results/comparison.md, results/comparison_<test>.png
"""
import argparse
import json
from pathlib import Path

import pandas as pd

NICE = {"vgg16": "VGG16", "resnet50": "ResNet50", "mobilenetv3": "MobileNetV3", "efficientnet_b0": "EfficientNet-B0",
        "efficientnetv2_s": "EfficientNetV2-S", "convnext_tiny": "ConvNeXt-T", "swin_tiny": "Swin-T",
        "vit_small": "ViT-S/16", "hybrid": "Gibrid (taklif etilgan)", "hybrid_swin": "Gibrid CNN+Swin",
        "hybrid_lite": "Gibrid-lite (mobil)", "hybrid_noatt": "Gibrid, attentionsiz"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results")
    a = p.parse_args()

    rows = [json.loads(f.read_text(encoding="utf-8")) for f in Path(a.runs).glob("*/eval_*/metrics.json")]
    if not rows:
        raise SystemExit("Natija topilmadi. Avval evaluate.py ni ishga tushiring.")
    df = pd.DataFrame(rows)
    df["Model"] = df["model"].map(NICE).fillna(df["model"]) + df["segment"].map({True: " + segm.", False: ""})
    df = df.sort_values(["test", "f1_macro"], ascending=[True, False])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    table = df[["test", "Model", "n_images", "accuracy", "precision_macro", "recall_macro", "f1_macro",
                "params_m", "size_mb", "latency_ms"]].rename(columns={
        "test": "Test to'plami", "n_images": "Rasmlar", "accuracy": "Aniqlik", "precision_macro": "Precision",
        "recall_macro": "Recall", "f1_macro": "F1", "params_m": "Parametrlar, mln", "size_mb": "Hajm, MB",
        "latency_ms": "Vaqt, ms/rasm"})
    table.to_csv(out / "comparison.csv", index=False, encoding="utf-8-sig")
    (out / "comparison.md").write_text(table.to_markdown(index=False, floatfmt=".4f"), encoding="utf-8")
    print(table.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for test, g in df.groupby("test"):
        g = g.sort_values("f1_macro")
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(g) + 1.5))
        colors = ["#2b6cb0" if m.startswith("Gibrid") else "#a0aec0" for m in g["Model"]]
        ax.barh(g["Model"], g["accuracy"] * 100, color=colors)
        for i, v in enumerate(g["accuracy"] * 100):
            ax.text(v + 0.5, i, f"{v:.2f}", va="center", fontsize=9)
        ax.set_xlabel("Aniqlik, %"); ax.set_xlim(0, 105); ax.grid(axis="x", alpha=.3)
        fig.tight_layout(); fig.savefig(out / f"comparison_{test}.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
