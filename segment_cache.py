"""Barcha rasmlarni bir marta segmentatsiya qilib diskka saqlash (o'qitishni tezlashtiradi).

  python segment_cache.py --splits splits\\pv                 (U2-Net, asosiy usul)
  python segment_cache.py --splits splits\\pv --method hsv    (klassik usul, solishtirish uchun)

Natija: splits\\pv\\seg_<usul>\\ ichida rasmlar va har bir CSV uchun <nom>_seg.csv
(masalan train_seg.csv, test_plantdoc_seg.csv). train.py --segment shu fayllardan foydalanadi.
GPU'da tezroq ishlashi uchun:  pip install "rembg[gpu]"
"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from core.data import read_index, write_index
from core.segmentation import segment_leaf

METHOD = "u2net"


def _init(method):
    global METHOD
    METHOD = method


def _one(args):
    src, dst = args
    if Path(dst).exists():
        return dst
    try:
        img = np.asarray(ImageOps.exif_transpose(Image.open(src)).convert("RGB"))
        Image.fromarray(segment_leaf(img, METHOD)).save(dst, quality=95)
    except Exception as e:  # buzilgan yoki o'qib bo'lmaydigan rasm butun jarayonni to'xtatmasin
        print(f"O'tkazib yuborildi: {src} ({e})", flush=True)
        return None
    return dst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", required=True)
    p.add_argument("--method", default="u2net", choices=["u2net", "hsv"])
    p.add_argument("--workers", type=int, default=4, help="parallel jarayonlar (GPU bilan 1-2 yetarli)")
    a = p.parse_args()

    splits = Path(a.splits)
    cache = splits / f"seg_{a.method}"
    cache.mkdir(exist_ok=True)
    csvs = [c for c in sorted(splits.glob("*.csv")) if not c.stem.endswith("_seg")]
    suffix = "_seg" if a.method == "u2net" else f"_seg{a.method}"
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.method,)) as ex:
        for c in csvs:
            rows = read_index(c)
            jobs = [(src, str(cache / (hashlib.md5(src.encode()).hexdigest() + ".jpg"))) for src, _ in rows]
            done = []
            for i, dst in enumerate(ex.map(_one, jobs, chunksize=16)):
                done.append(dst)
                if i % 500 == 0:
                    print(f"{c.name}: {i}/{len(jobs)}", flush=True)
            write_index([(d, y) for d, (_, y) in zip(done, rows) if d], splits / f"{c.stem}{suffix}.csv")
            print(f"{c.stem}{suffix}.csv tayyor ({len(rows)} ta rasm)")


if __name__ == "__main__":
    main()
