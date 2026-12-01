@echo off
REM ===== AiAmPainter style training — one-time setup for "the Legend" =====
REM Windows 11 + AMD Radeon RX 9070 XT, AMD's official PyTorch-on-Windows (ROCm 7.2.1).
REM Needs: AMD Adrenalin driver 26.2.2 or newer, Python 3.12 (python.org, tick "Add to PATH").
cd /d "%~dp0"

py -3.12 --version >nul 2>&1 || (echo Python 3.12 not found. Install it from python.org first. & pause & exit /b 1)

if not exist venv py -3.12 -m venv venv
call venv\Scripts\activate.bat
python -m pip install --upgrade pip

echo.
echo [1/3] ROCm SDK for Windows (AMD) ...
pip install --no-cache-dir ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm-7.2.1.tar.gz || goto :fail

echo.
echo [2/3] PyTorch for ROCm (AMD) — this takes a few minutes ...
pip install --no-cache-dir ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%%2Brocm7.2.1-cp312-cp312-win_amd64.whl ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchaudio-2.9.1%%2Brocm7.2.1-cp312-cp312-win_amd64.whl ^
    https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torchvision-0.24.1%%2Brocm7.2.1-cp312-cp312-win_amd64.whl || goto :fail

echo.
echo [3/3] Diffusers + LoRA tools ...
pip install diffusers transformers accelerate peft safetensors pillow || goto :fail

echo.
python -c "import torch; ok=torch.cuda.is_available(); print('GPU found:', ok, torch.cuda.get_device_name(0) if ok else '')"
echo.
echo Setup done. Next: put celestial_style_training_set.zip in this folder and run train.bat
pause
exit /b 0

:fail
echo.
echo SETUP FAILED — screenshot this window and send it to Claude.
pause
exit /b 1
