@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto failed
)
".venv\Scripts\python.exe" -c "import importlib.util as u,sys; sys.exit(any(u.find_spec(m) is None for m in ('cv2','numpy','pyrealsense2','trimesh','scipy','skimage')))" 2>nul || (
    ".venv\Scripts\python.exe" -m pip install -r measure-requirements.txt || goto failed
)
".venv\Scripts\python.exe" measure.py || goto failed
exit /b 0
:failed
pause
exit /b 1
