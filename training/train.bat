@echo off
REM ===== Train the Celestial style on the RX 9070 XT =====
cd /d "%~dp0"
call venv\Scripts\activate.bat || (echo Run setup_windows.bat first. & pause & exit /b 1)
REM The script finds the training frames next to itself (zip or folder).
python train_celestial.py %*
echo.
echo Finished (or stopped). Results are in the "output" folder.
pause
