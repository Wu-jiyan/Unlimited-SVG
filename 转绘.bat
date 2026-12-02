@echo off
title Unlimited-SVG - photo to editable SVG (RTX 4090)
if "%~1"=="" (
    echo Usage: drag an image file onto this bat, or run:
    echo    unlimited-svg.bat ^<image.png^>
    echo Output SVG is saved next to the source image.
    pause
    exit /b 1
)
cd /d "%~dp0"
set "PY=%~dp0runtime\Python312\python.exe"
echo Converting "%~nx1" with baidu/Unlimited-SVG (bf16, 2048x2048, greedy) ...
echo First run takes longer to load weights into VRAM. Be patient.
echo.
"%PY%" infer_hf.py "%~1"
if errorlevel 1 (
    echo.
    echo [FAILED] See output above.
    pause
    exit /b 1
)
echo.
echo Done. SVG saved next to the source image.
pause
