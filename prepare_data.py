"""Ma'lumotlar to'plamini train/val/test qismlarga ajratish.

1) Asosiy (o'qitish) to'plami, masalan PlantVillage:
   python prepare_data.py split --root D:/data/plantvillage/color --out splits/pv

   Natija: splits/pv/train.csv, val.csv, test.csv, classes.json
   Rasmlar ko'chirilmaydi, faqat ro'yxat (CSV) tuziladi.

2) Tashqi test to'plami (masalan PlantDoc yoki o'zingiz olgan rasmlar):
   a) Avval sinflar moslik shablonini yarating:
      python prepare_data.py map-template --root D:/data/PlantDoc/test --train-splits splits/pv
      -> splits/pv/class_map_template.json faylidagi har bir papka nomiga
         o'qitish sinfi nomini yozing (mos sinf bo'lmasa, null qoldiring).
   b) So'ng test ro'yxatini tuzing:
      python prepare_data.py external --root D:/data/PlantDoc/test --train-splits splits/pv \
             --class-map splits/pv/class_map_plantdoc.json --name plantdoc
      -> splits/pv/test_plantdoc.csv
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from core.data import IMG_EXT, write_index, load_classes


def list_images(root):
    root = Path(root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    items = {c: sorted(str(p.resolve()) for p in (root / c).rglob("*") if p.suffix.lower() in IMG_EXT)
             for c in classes}
    return classes, items


def cmd_split(a):
    classes, items = list_images(a.root)
    rng = random.Random(a.seed)
    train, val, test = [], [], []
    for idx, c in enumerate(classes):
        files = items[c][:]
        rng.shuffle(files)
        n = len(files)
        n_test, n_val = int(round(n * a.test)), int(round(n * a.val))
        test += [(f, idx) for f in files[:n_test]]
        val += [(f, idx) for f in files[n_test:n_test + n_val]]
        train += [(f, idx) for f in files[n_test + n_val:]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train", train), ("val", val), ("test", test)]:
        rng.shuffle(rows)
        write_index(rows, out / f"{name}.csv")
    with open(out / "classes.json", "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)
    print(f"Sinflar: {len(classes)} | train {len(train)}, val {len(val)}, test {len(test)}")
    for c in classes:
        print(f"  {c}: {len(items[c])}")


def cmd_map_template(a):
    ext_classes, _ = list_images(a.root)
    train_classes = load_classes(a.train_splits)
    tmpl = {c: None for c in ext_classes}
    path = Path(a.train_splits) / "class_map_template.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"_train_classes": train_classes, "map": tmpl}, f, ensure_ascii=False, indent=2)
    print(f"Shablon yozildi: {path}\nHar bir tashqi papka nomiga '_train_classes' ro'yxatidan mos nomni yozing.")


def cmd_external(a):
    ext_classes, items = list_images(a.root)
    train_classes = load_classes(a.train_splits)
    with open(a.class_map, encoding="utf-8") as f:
        cmap = json.load(f)
    cmap = cmap.get("map", cmap)
    rows, skipped = [], Counter()
    for c in ext_classes:
        target = cmap.get(c)
        if target is None:
            skipped[c] = len(items[c])
            continue
        if target not in train_classes:
            raise SystemExit(f"'{target}' o'qitish sinflari ichida yo'q (papka: {c})")
        rows += [(f, train_classes.index(target)) for f in items[c]]
    out = Path(a.train_splits) / f"test_{a.name}.csv"
    write_index(rows, out)
    print(f"{out}: {len(rows)} ta rasm. Mos kelmagani uchun tashlab ketildi: {dict(skipped)}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split"); s.add_argument("--root", required=True); s.add_argument("--out", required=True)
    s.add_argument("--val", type=float, default=0.15); s.add_argument("--test", type=float, default=0.15)
    s.add_argument("--seed", type=int, default=42); s.set_defaults(fn=cmd_split)
    m = sub.add_parser("map-template"); m.add_argument("--root", required=True); m.add_argument("--train-splits", required=True)
    m.set_defaults(fn=cmd_map_template)
    e = sub.add_parser("external"); e.add_argument("--root", required=True); e.add_argument("--train-splits", required=True)
    e.add_argument("--class-map", required=True); e.add_argument("--name", required=True); e.set_defaults(fn=cmd_external)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
