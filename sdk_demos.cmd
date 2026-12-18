@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto failed
)
".venv\Scripts\python.exe" -c "import cv2, numpy, pyrealsense2" 2>nul || (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
)
".venv\Scripts\python.exe" -c "import openvino" 2>nul || (
    ".venv\Scripts\python.exe" -m pip install openvino==2026.5.1 || goto failed
)
".venv\Scripts\python.exe" sdk_demos.py || goto failed
exit /b 0
:failed
pause
exit /b 1
