@echo off
REM Dala rasmlari bilan moslashtirish tajribalari. Repozitoriy papkasida ishga tushiring.
REM Avval: data\PlantDoc_full\train papkasi bo'lishi kerak.
set HF_HUB_OFFLINE=1
set ARGS=--epochs 12 --warmup 1 --lr 5e-4 --patience 6 --batch-size 32

echo ===== 1. Dala ma'lumotlarini tayyorlash =====
if not exist splits\pv_field\train_seg.csv python prepare_field.py --pd-train ..\data\PlantDoc_full\train || goto :err

echo ===== 2. Taklif etilgan algoritm: U2-Net + EfficientNetV2-S + dala moslashtirish =====
python train.py --model efficientnetv2_s --segment --splits splits\pv_field --init runs\efficientnetv2_s_seg --run-name field_effv2s_seg %ARGS%

echo ===== 3. Adolatli solishtirish: oddiy modellar ham xuddi shu dala rasmlari bilan =====
python train.py --model efficientnetv2_s --splits splits\pv_field --init runs\efficientnetv2_s --run-name field_effv2s %ARGS%
python train.py --model resnet50 --splits splits\pv_field --init runs\resnet50 --run-name field_resnet50 %ARGS%
python train.py --model convnext_tiny --splits splits\pv_field --init runs\convnext_tiny --run-name field_convnext %ARGS%
python train.py --model convnext_tiny --segment --splits splits\pv_field --init runs\convnext_tiny_seg --run-name field_convnext_seg %ARGS%

echo ===== 4. Baholash (PlantVillage testi va PlantDoc testi, TTA bilan va usiz) =====
for %%r in (field_effv2s_seg field_effv2s field_resnet50 field_convnext field_convnext_seg) do (
  python evaluate.py --run runs\%%r --splits splits\pv_field --tests test test_plantdoc --workers 4
  python evaluate.py --run runs\%%r --splits splits\pv_field --tests test test_plantdoc --workers 4 --tta
)
python compare.py --runs runs --out results
echo.
echo ===== TAYYOR =====
pause
exit /b 0
:err
echo XATO: data\PlantDoc_full\train topilmadi yoki tayyorlashda xato.
pause
exit /b 1
