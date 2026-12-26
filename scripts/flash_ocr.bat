@echo off
rem Nap firmware OCR ESP32-S3 qua COM5 (chi 1 tien trinh duoc giu COM5).
rem Cach dung:  flash_ocr.bat [COM5]
setlocal
set "ROOT=D:\01_HocTap_NghienCuu\01_DaiHoc\DoAn_MonHoc\CE340"
set "PORT=%~1"
if "%PORT%"=="" set "PORT=COM5"
set "TEMP=%ROOT%\_tmp"
set "TMP=%ROOT%\_tmp"
set "IDF_TOOLS_PATH=D:\02_CongCu_MoiTruong\Embedded\Espressif"
set "IDF_COMPONENT_CACHE_PATH=%ROOT%\_tmp\idf_component_cache"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%IDF_COMPONENT_CACHE_PATH%" mkdir "%IDF_COMPONENT_CACHE_PATH%"
call "D:\02_CongCu_MoiTruong\Embedded\Espressif\frameworks\esp-idf-v5.5.6\export.bat" >nul
if errorlevel 1 (
  echo [LOI] Khong activate duoc ESP-IDF
  exit /b 1
)
cd /d "%ROOT%\TinyML_Handwriting\OCR_ESP32-main"
idf.py -p %PORT% -b 921600 flash
exit /b %errorlevel%
