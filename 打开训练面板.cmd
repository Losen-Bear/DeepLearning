@echo off
setlocal
set "GUI_PY=D:\Anaconda\pythonw.exe"
if not exist "%GUI_PY%" (
    echo Python not found. Please check the Anaconda path in this launcher.
    pause
    exit /b 1
)
if not exist "%~dp0tools\training_panel.py" (
    echo Keep this launcher in the DeepLearning project root.
    pause
    exit /b 1
)
start "" "%GUI_PY%" -B "%~dp0tools\training_panel.py"
