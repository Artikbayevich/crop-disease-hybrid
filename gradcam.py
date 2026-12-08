"""Grad-CAM: model rasmning qaysi qismiga qarab qaror qilganini ko'rsatish.

  python gradcam.py --run runs/hybrid_seg --images rasm1.jpg rasm2.jpg --out figures/gradcam

Har bir rasm uchun: asl rasm | segmentatsiya | Grad-CAM qoplamasi.
CNN modellari, gibrid model va ViT (patch tokenlar orqali) qo'llab-quvvatlanadi.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from core.data import build_transforms
from core.segmentation import segment_leaf
from core.models import to_nchw
from evaluate import load_run


def gradcam(model, x, target=None):
    feats = model.forward_features(x)
    feats.retain_grad()
    logits = model.forward_head(feats)
    cls = int(logits.argmax(1)) if target is None else target
    model.zero_grad(set_to_none=True)
    logits[0, cls].backward()
    fmap, grad = to_nchw(feats, model), to_nchw(feats.grad, model)  # ViT/Swin uchun ham ishlaydi
    w = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    prob = logits.softmax(1)[0, cls].item()
    return cam.detach().cpu().numpy(), cls, prob


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--out", default="figures/gradcam")
    a = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_run(a.run, device)
    tf = build_transforms(False, ckpt["img_size"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    for path in a.images:
        orig = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
        seg = segment_leaf(orig) if ckpt["segment"] else orig
        x = tf(Image.fromarray(seg)).unsqueeze(0).to(device).requires_grad_(True)
        cam, cls, prob = gradcam(model, x)
        shown = np.asarray(Image.fromarray(seg).resize((ckpt["img_size"],) * 2))
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
        overlay = (0.55 * shown + 0.45 * heat).astype(np.uint8)
        name = ckpt["classes"][cls].replace("___", ": ").replace("_", " ")

        fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
        mid = "b) Segmentatsiya" if ckpt["segment"] else "b) Model kirishi"
        for axis, img, t in zip(ax, [orig, seg, overlay], ["a) Asl tasvir", mid, "c) Grad-CAM"]):
            axis.imshow(img); axis.set_title(t, fontsize=10); axis.axis("off")
        fig.suptitle(f"Bashorat: {name} ({prob*100:.1f}%)", fontsize=10)
        fig.tight_layout()
        dst = out / f"{Path(path).stem}_{Path(a.run).name}.png"
        fig.savefig(dst, dpi=200); plt.close(fig)
        print(f"{dst}  ->  {name} ({prob*100:.1f}%)")


if __name__ == "__main__":
    main()
