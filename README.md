# crop-disease-hybrid

Code for our study on crop disease recognition when a model trained on lab photos has to work on real field photos.

Short version: models trained on PlantVillage get ~99.8% on the PlantVillage test split, but only 28–38% on PlantDoc field images. Removing the background with U²-Net helps a lot when you have no field data (44.5%). Once you add even a couple of thousand field images, accuracy jumps to ~70–75%, and segmentation on its own starts to hurt. Combining a full-image model with a segmented-leaf model gave our best result, 76.3%.

Paper: A. Orazimbetov, M. Khudayberdiyev, *When does leaf segmentation help? A segmentation-guided hybrid framework with few-shot field adaptation for crop disease recognition under laboratory-to-field domain shift* (under review).

## Results

PlantDoc test set (236 images, 27 classes). Lab accuracy is on the PlantVillage test split (8,146 images).

| Model | Field data used | PlantDoc acc. | PlantVillage acc. |
|---|---|---|---|
| ResNet50 (best plain baseline) | no | 37.7 | 99.72 |
| EfficientNetV2-S + U²-Net | no | 44.5 | 99.63 |
| ConvNeXt-T | yes | 75.0 | 99.91 |
| ConvNeXt-T (full image) + EfficientNetV2-S (segmented), averaged | yes | **76.3** | 99.87 |

A few things worth knowing before you read too much into these numbers:

- 236 test images is small. The 95% interval around 76% is roughly ±5 points, and the hybrid vs. ConvNeXt-T difference is not significant (McNemar p = 0.55). Segmentation vs. baselines without field data *is* significant (p ≤ 0.026).
- PlantDoc contains near-duplicates across its train/test splits. We drop training images within 12 bits (dHash, 256 bits) of any test image; the list is in `results/removed_near_duplicates.txt`.
- Each configuration was trained once (seed 42).

All tables, including the 15 lab-only runs and the ablations, are in `results/`.

## Setup

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # pick the build for your CUDA
pip install -r requirements.txt
```

We used Python 3.11, PyTorch 2.14.1 and timm 1.0.31 on a single RTX 3050 (8 GB). The comments and console messages in the code are in Uzbek.

## Running

The scripts expect the data in `../data` next to the repository.

```bash
download_data.bat
python prepare_data.py split --root ../data/PlantVillage_color --out splits/pv
python prepare_data.py external --root ../data/PlantDoc/test --train-splits splits/pv --class-map class_map_plantdoc.json --name plantdoc

run_experiments.bat   # stage 1: segmentation cache + 15 models trained on PlantVillage (2–3 days on our GPU)
run_field.bat         # stage 2: field adaptation with PlantDoc train (~10 h); needs ../data/PlantDoc_full/train

python ensemble_stats.py --splits splits/pv_field --tag _field \
    --runs field_convnext field_effv2s_seg --ens field_convnext+field_effv2s_seg
```

Single runs, if you don't want the whole batch:

```bash
python train.py --model convnext_tiny --splits splits/pv
python train.py --model efficientnetv2_s --segment --splits splits/pv
python evaluate.py --run runs/efficientnetv2_s_seg --splits splits/pv --tests test test_plantdoc
python gradcam.py --run runs/field_convnext --images leaf.jpg
```

## What's where

- `core/segmentation.py` – U²-Net mask, morphological clean-up, hole filling, ROI crop, fallback to the original image when the mask is too small
- `core/models.py` – the 8 baselines and the dual-backbone + CBAM variants (they did not beat a single backbone, but they're kept for the ablation)
- `train.py` – AdamW, warmup + cosine, Mixup/CutMix, EMA, AMP, early stopping on val macro-F1; `--init` starts from an earlier run (used for field adaptation)
- `prepare_field.py` – builds the adaptation split and removes near-duplicates
- `ensemble_stats.py` – bootstrap intervals, McNemar tests, probability averaging
- `bot/` – a small Telegram bot we used as a demo

## Data

Not included here. PlantVillage: https://github.com/spMohanty/PlantVillage-Dataset · PlantDoc: https://github.com/pratikkayal/PlantDoc-Dataset. Please check their licences.

## Licence

MIT for the code. Pretrained backbones (timm) and U²-Net weights (downloaded by rembg) keep their own licences.
