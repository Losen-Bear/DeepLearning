@echo off
setlocal
cd /d "%~dp0"
set "GUI_PY=D:\Anaconda\pythonw.exe"
if exist "%GUI_PY%" (
    start "" "%GUI_PY%" -B "tools\external_panel.py"
    exit /b
)
where pythonw.exe >nul 2>&1
if not errorlevel 1 (
    start "" pythonw.exe -B "tools\external_panel.py"
    exit /b
)
echo Python not found. Update GUI_PY in this launcher.
pause
