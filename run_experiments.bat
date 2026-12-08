@echo off
REM Dissertatsiyaning barcha tajribalari: asos modellar, taklif etilgan gibrid modellar va ablyatsiya.
REM Batch o'lchami videokarta xotirasiga qarab avtomatik tanlanadi (6 GB va 8 GB uchun mo'ljallangan).
REM Ishga tushirish:  run_experiments.bat

set SPLITS=splits\pv
set TESTS=test test_plantdoc
set EP=30
REM Videokarta xotirasini aniqlab, batch o'lchamini avtomatik tanlash (samarali batch doim 32)
set VRAM=0
for /f %%v in ('python -c "import torch; print(round(torch.cuda.get_device_properties(0).total_memory/1e9))"') do set VRAM=%%v
echo Videokarta xotirasi: %VRAM% GB
if %VRAM% GEQ 8 (
  set BB=32& set BA=1& set HB=16& set HA=2
) else (
  set BB=16& set BA=2& set HB=8& set HA=4
)
echo Asos modellar: %BB% x %BA%, gibrid modellar: %HB% x %HA%

echo ===== 0. Segmentatsiya keshi (U2-Net, bir marta) =====
python segment_cache.py --splits %SPLITS% --workers 2 || goto :err

echo ===== 1. Asos (baseline) modellar =====
for %%M in (vgg16 resnet50 mobilenetv3 efficientnet_b0 efficientnetv2_s convnext_tiny swin_tiny vit_small) do (
  python train.py --model %%M --splits %SPLITS% --epochs %EP% --batch-size %BB% --accum %BA% || goto :err
)

echo ===== 2. Taklif etilgan gibrid modellar (segmentatsiya bilan) =====
for %%M in (hybrid hybrid_swin hybrid_lite) do (
  python train.py --model %%M --segment --splits %SPLITS% --epochs %EP% --batch-size %HB% --accum %HA% || goto :err
)

echo ===== 3. Ablyatsiya: har bir qismning hissasi =====
python train.py --model hybrid --splits %SPLITS% --epochs %EP% --batch-size %HB% --accum %HA% || goto :err
python train.py --model hybrid_noatt --segment --splits %SPLITS% --epochs %EP% --batch-size %HB% --accum %HA% || goto :err
python train.py --model efficientnetv2_s --segment --splits %SPLITS% --epochs %EP% --batch-size %BB% --accum %BA% || goto :err
python train.py --model convnext_tiny --segment --splits %SPLITS% --epochs %EP% --batch-size %BB% --accum %BA% || goto :err

echo ===== 4. Baholash =====
for /D %%R in (runs\*) do (
  python evaluate.py --run %%R --splits %SPLITS% --tests %TESTS%
  python evaluate.py --run %%R --splits %SPLITS% --tests %TESTS% --tta
)

echo ===== 5. Qiyosiy jadval =====
python compare.py --runs runs --out results
python ablation_table.py --runs runs --out results
python benchmark_m1.py --runs runs --out results
echo Tayyor! Natijalar: results\comparison.csv va results\comparison_*.png
goto :eof

:err
echo XATO yuz berdi. Yuqoridagi xabarni o'qing.
exit /b 1
