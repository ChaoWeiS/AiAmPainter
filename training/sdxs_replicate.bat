@echo off
REM ===== AiAmPainter: SDXS look test (paints box layouts in one step, on this PC) =====
cd /d "%~dp0"
if not exist venv (echo Run setup_windows.bat first. & pause & exit /b 1)
call venv\Scripts\activate.bat
python sdxs_replicate.py || (echo FAILED - screenshot this window and send it to Claude.)
explorer replicate
pause
