@echo off
REM ===== AiAmPainter: SDXS live-preview speed test (cloud NPU timing via Qualcomm AI Hub) =====
cd /d "%~dp0"
if not exist venv (echo Run setup_windows.bat first. & pause & exit /b 1)
call venv\Scripts\activate.bat
pip install -q qai-hub || goto :fail
python sdxs_speedtest.py %*
pause
exit /b 0
:fail
echo FAILED - screenshot this window and send it to Claude.
pause
exit /b 1
