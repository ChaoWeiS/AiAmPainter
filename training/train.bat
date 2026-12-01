@echo off
REM ===== Train the Celestial style on the RX 9070 XT =====
cd /d "%~dp0"
call venv\Scripts\activate.bat || (echo Run setup_windows.bat first. & pause & exit /b 1)

REM Find the training frames whatever the download named them:
REM a zip or an unzipped folder with "celestial" or "training_set" in the name.
set "DATA="
for %%f in (*celestial*.zip *training_set*.zip) do if not defined DATA set "DATA=%%f"
if not defined DATA for /d %%d in (*celestial* *training_set*) do if not defined DATA set "DATA=%%d"
if not defined DATA (
  echo Could not find the training frames. Put celestial_style_training_set.zip
  echo ^(or its unzipped folder^) in this folder: %CD%
  pause & exit /b 1
)
echo Using training frames: %DATA%
python train_celestial.py --data "%DATA%" %*
echo.
echo Finished (or stopped). Results are in the "output" folder.
pause
