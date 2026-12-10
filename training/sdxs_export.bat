@echo off
REM ===== AiAmPainter: export the SDXS live-preview models for the Pad (AI Hub cloud compile) =====
cd /d "%~dp0"
if not exist venv (echo Run setup_windows.bat first. & pause & exit /b 1)
call venv\Scripts\activate.bat
pip install -q qai-hub || goto :fail
python sdxs_export.py || goto :fail
explorer sdxs_512
pause
exit /b 0
:fail
echo FAILED - screenshot this window and send it to Claude.
pause
exit /b 1
