"""Dala rasmlari bilan moslashtirish uchun ma'lumotlarni tayyorlash.

  python prepare_field.py --pd-train ..\\data\\PlantDoc_full\\train

1) PlantDoc o'qitish rasmlarini PlantVillage sinflariga moslaydi (class_map_plantdoc.json)
2) Test rasmlariga o'xshash (dublikat) rasmlarni o'qitishdan chiqaradi (perceptual hash)
3) Dala rasmlarini U2-Net bilan segmentlaydi (mavjud keshga qo'shadi)
4) splits\\pv_field\\ ichida yangi to'plam: train_seg.csv (PV qismi + dala), val_seg.csv (faqat dala),
   test_seg.csv va test_plantdoc_seg.csv (o'zgarmagan testlar)
Test to'plami (236 ta PlantDoc rasmi) o'qitishga HECH QACHON qo'shilmaydi.
"""
import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from core.data import IMG_EXT, read_index, write_index, load_classes
import segment_cache as sc


def dhash(path, size=16):
    img = ImageOps.exif_transpose(Image.open(path)).convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(img, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pd-train", required=True, help="PlantDoc train papkasi")
    ap.add_argument("--splits", default="splits/pv")
    ap.add_argument("--out", default="splits/pv_field")
    ap.add_argument("--class-map", default="class_map_plantdoc.json")
    ap.add_argument("--pv-subset", type=int, default=8000, help="har davrda PlantVillage'dan nechta rasm")
    ap.add_argument("--repeat", type=int, default=4, help="dala rasmlari necha marta takrorlanadi")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--dup-thr", type=int, default=12, help="dublikat chegarasi (256 bitdan Hamming masofa)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    splits, out = Path(a.splits), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = load_classes(splits)
    cmap = json.loads(Path(a.class_map).read_text(encoding="utf-8"))["map"]
    idx = {c: i for i, c in enumerate(classes)}

    # 1) dala o'qitish rasmlari
    rows, skipped = [], Counter()
    for d in sorted(Path(a.pd_train).iterdir()):
        if not d.is_dir():
            continue
        target = cmap.get(d.name)
        if target is None or target not in idx:
            skipped[d.name] += 1
            continue
        for f in sorted(d.rglob("*")):
            if f.suffix.lower() in IMG_EXT:
                rows.append((str(f), idx[target]))
    print(f"PlantDoc train: {len(rows)} ta rasm, {len({y for _, y in rows})} sinf. Mos kelmagan papkalar: {dict(skipped)}")

    # 2) testga o'xshash rasmlarni chiqarish
    test_rows = read_index(splits / "test_plantdoc.csv")
    th = np.stack([dhash(p) for p, _ in test_rows])
    clean, dups = [], []
    for p, y in rows:
        try:
            h = dhash(p)
        except Exception as e:
            print(f"O'qib bo'lmadi: {p} ({e})"); continue
        dist = (th != h).sum(1).min()
        (dups if dist <= a.dup_thr else clean).append((p, y))
    print(f"Testga o'xshash (dublikat) rasmlar chiqarildi: {len(dups)} ta. Qoldi: {len(clean)} ta")
    with open(out / "dublikatlar.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(p for p, _ in dups))

    # 3) dala o'qitish/validatsiya (sinflar bo'yicha)
    by = defaultdict(list)
    for r in clean:
        by[r[1]].append(r)
    tr, va = [], []
    for y, lst in by.items():
        rng.shuffle(lst)
        k = max(1, round(len(lst) * a.val_frac)) if len(lst) >= 4 else 0
        va += lst[:k]; tr += lst[k:]
    print(f"Dala: o'qitish {len(tr)}, validatsiya {len(va)}")

    # 4) segmentatsiya (mavjud kesh: splits/pv/seg_u2net)
    cache = splits / "seg_u2net"; cache.mkdir(exist_ok=True)
    def seg(rs, name):
        jobs = [(p, str(cache / (hashlib.md5(p.encode()).hexdigest() + ".jpg"))) for p, _ in rs]
        with ProcessPoolExecutor(a.workers, initializer=sc._init, initargs=("u2net",)) as ex:
            done = list(ex.map(sc._one, jobs, chunksize=8))
        res = [(d, y) for d, (_, y) in zip(done, rs) if d]
        print(f"{name}: {len(res)} ta rasm segmentlandi")
        return res
    tr_s, va_s = seg(tr, "dala o'qitish"), seg(va, "dala validatsiya")

    # 5) yakuniy to'plam: segmentlangan (_seg) va xom (segmentatsiyasiz, oddiy modellar uchun) variantlar
    pv_s, pv_r = read_index(splits / "train_seg.csv"), read_index(splits / "train.csv")
    assert len(pv_s) == len(pv_r)
    pv_by = defaultdict(list)
    for i, (_, y) in enumerate(pv_r):
        pv_by[y].append(i)
    per = max(1, a.pv_subset // len(pv_by))
    sel = [i for lst in pv_by.values() for i in rng.sample(lst, min(per, len(lst)))]
    order = list(range(len(sel) + len(tr_s) * a.repeat)); rng.shuffle(order)
    def build(pv_rows, field_rows):
        allr = [pv_rows[i] for i in sel] + field_rows * a.repeat
        return [allr[k] for k in order]
    # xom variantda faqat muvaffaqiyatli segmentlangan dala rasmlari olinadi (ikkala variant bir xil rasmlardan iborat bo'lsin)
    seg_src = {hashlib.md5(p.encode()).hexdigest() + ".jpg": (p, y) for p, y in tr + va}
    tr_r = [seg_src[Path(d).name] for d, _ in tr_s]
    va_r = [seg_src[Path(d).name] for d, _ in va_s]
    train_s, train_r = build(pv_s, tr_s), build(pv_r, tr_r)
    write_index(train_s, out / "train_seg.csv"); write_index(train_r, out / "train.csv")
    write_index(va_s, out / "val_seg.csv"); write_index(va_r, out / "val.csv")
    write_index(tr_s, out / "field_train_seg.csv")
    pv_sub = sel; train = train_s
    for n in ["test_seg.csv", "test_plantdoc_seg.csv", "test.csv", "test_plantdoc.csv", "classes.json"]:
        shutil.copy(splits / n, out / n)
    print(f"Tayyor: {out} | o'qitish: {len(pv_sub)} PV + {len(tr_s)}x{a.repeat} dala = {len(train)} | "
          f"validatsiya: {len(va_s)} dala | test: 8146 PV + 236 PlantDoc (o'qitishda ishlatilmagan)")


if __name__ == "__main__":
    main()
