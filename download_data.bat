@echo off
REM PlantVillage va PlantDoc ma'lumotlar bazalarini yuklab olish (Windows 10/11, internet kerak).
REM Natija:  ..\data\PlantVillage_color\  (38 sinf, 54 mingdan ortiq rasm)
REM          ..\data\PlantDoc\train, ..\data\PlantDoc\test  (real dala rasmlari)
REM Hajmi: PlantVillage arxivi bir necha GB, internet tezligiga qarab 10-60 daqiqa.

set DATA=%~dp0..\data
if not exist "%DATA%" mkdir "%DATA%"
cd /d "%DATA%"

echo ===== 1/2 PlantDoc =====
if exist "PlantDoc\test" (
  echo PlantDoc allaqachon bor, o'tkazib yuborildi.
) else (
  curl -L --retry 5 -o plantdoc.zip https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip || goto :err
  tar -xf plantdoc.zip || goto :err
  robocopy "PlantDoc-Dataset-master" "PlantDoc" /E /MOVE /NFL /NDL /NJH /NJS >nul
  del plantdoc.zip
)

echo ===== 2/2 PlantVillage (faqat rangli "color" qismi ochiladi) =====
if exist "PlantVillage_color" (
  echo PlantVillage allaqachon bor, o'tkazib yuborildi.
) else (
  curl -L --retry 5 -o plantvillage.zip https://codeload.github.com/spMohanty/PlantVillage-Dataset/zip/refs/heads/master || goto :err
  echo Arxiv ochilmoqda...
  tar -xf plantvillage.zip "PlantVillage-Dataset-master/raw/color" || goto :err
  move "PlantVillage-Dataset-master\raw\color" "PlantVillage_color" >nul || goto :err
  rmdir /S /Q "PlantVillage-Dataset-master"
  del plantvillage.zip
)

echo.
echo Tayyor! Rasmlar: %DATA%
echo Keyingi qadam:
echo   python prepare_data.py split --root ..\data\PlantVillage_color --out splits\pv
echo   python prepare_data.py external --root ..\data\PlantDoc\test --train-splits splits\pv --class-map class_map_plantdoc.json --name plantdoc
pause
goto :eof

:err
echo XATO: yuklab olish yoki ochishda muammo. Internetni tekshirib, skriptni qayta ishga tushiring.
pause
exit /b 1
