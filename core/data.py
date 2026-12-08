"""Ma'lumotlar to'plami va tasvir o'zgartirishlari."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

from .segmentation import segment_leaf

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def build_transforms(train: bool, img_size: int = 224, strong: bool = True):
    if train:
        # Dala sharoitini taqlid qiluvchi augmentatsiya: yorug'lik, soya, burilish, masshtab, xiralik
        ops = [
            T.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
        ]
        if strong:
            ops.append(T.TrivialAugmentWide())
        else:
            ops += [T.RandomRotation(20), T.ColorJitter(0.3, 0.3, 0.3, 0.03)]
        ops += [
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            T.RandomErasing(p=0.25, scale=(0.02, 0.15)),  # barg qisman to'silgan holat
        ]
        return T.Compose(ops)
    return T.Compose([
        T.Resize(int(img_size * 256 / 224)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def read_index(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        return [(r["path"], int(r["label"])) for r in csv.DictReader(f)]


def write_index(rows, csv_path):
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        w.writerows(rows)


def split_csv(splits_dir, name, segment):
    """segment=True bo'lsa, segment_cache.py tayyorlagan <nom>_seg.csv ishlatiladi."""
    path = Path(splits_dir) / (f"{name}_seg.csv" if segment else f"{name}.csv")
    if not path.exists():
        hint = f"\nAvval ishga tushiring: python segment_cache.py --splits {splits_dir}" if segment else ""
        raise SystemExit(f"Topilmadi: {path}{hint}")
    return path


def load_classes(splits_dir):
    with open(Path(splits_dir) / "classes.json", encoding="utf-8") as f:
        return json.load(f)


class LeafDataset(Dataset):
    def __init__(self, csv_path, transform, segment=False):
        self.items = read_index(csv_path)
        self.transform = transform
        self.segment = segment

    def __len__(self):
        return len(self.items)

    def load_image(self, idx):
        path, label = self.items[idx]
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        if self.segment:
            img = Image.fromarray(segment_leaf(np.asarray(img)))
        return img, label

    def __getitem__(self, idx):
        img, label = self.load_image(idx)
        return self.transform(img), label


def make_loader(csv_path, train, segment, batch_size, workers, img_size=224):
    ds = LeafDataset(csv_path, build_transforms(train, img_size), segment)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), drop_last=train,
                      persistent_workers=workers > 0)
