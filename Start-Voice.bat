@echo off
setlocal
cd /d "%~dp0"
if exist ".voice-env\Scripts\python.exe" goto setup
py -3.12 -m venv .voice-env
if errorlevel 1 (
  python -c "import sys; assert sys.version_info[:2] == (3,12)" || goto needpython
  python -m venv .voice-env || goto failed
)
:setup
set "PY=.voice-env\Scripts\python.exe"
if exist ".voice-env\cuda128-v1.ok" goto run
echo Installing NVIDIA CUDA packages. The first download can take several minutes.
"%PY%" -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || goto failed
"%PY%" -m pip install -r requirements-local.txt || goto failed
"%PY%" -m pip check || goto failed
echo installed>".voice-env\cuda128-v1.ok"
:run
"%PY%" local_gpu.py || goto failed
set "VOICE_OPEN_BROWSER=1"
"%PY%" gpu_app.py || goto failed
exit /b 0
:needpython
echo Install Python 3.12 x64 from python.org with the Python launcher enabled.
:failed
echo Voice could not start. Check the error above and README.md.
pause
exit /b 1
