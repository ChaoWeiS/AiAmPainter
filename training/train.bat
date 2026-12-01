@echo off
REM ===== Train the Celestial style on the RX 9070 XT =====
cd /d "%~dp0"
call venv\Scripts\activate.bat || (echo Run setup_windows.bat first. & pause & exit /b 1)
python train_celestial.py --data celestial_style_training_set.zip %*
echo.
echo Finished (or stopped). Results are in the "output" folder.
pause
