@echo off
title Unlimited SVG Workbench
cd /d "%~dp0"
powershell -NoProfile -Command "try{Invoke-RestMethod http://127.0.0.1:8765/api/model -TimeoutSec 2|Out-Null;exit 0}catch{exit 1}" >nul 2>&1
if %errorlevel%==0 goto open
echo Starting workbench server (first start loads nothing, model loads on first convert) ...
start "UnlimitedSVG-Server" /min cmd /c "runtime\Python312\python.exe server.py"
set /a n=0
:wait
ping -n 2 127.0.0.1 >nul
set /a n+=1
powershell -NoProfile -Command "try{Invoke-RestMethod http://127.0.0.1:8765/api/model -TimeoutSec 2|Out-Null;exit 0}catch{exit 1}" >nul 2>&1
if %errorlevel% neq 0 if %n% lss 15 goto wait
:open
start "" http://127.0.0.1:8765
echo.
echo Workbench: http://127.0.0.1:8765  (browser opened)
echo Server runs minimized; close it from taskbar or via Task Manager to stop.
ping -n 4 127.0.0.1 >nul
