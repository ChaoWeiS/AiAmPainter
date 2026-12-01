@echo off
REM ===== Make a style-training set from video links or files =====
REM   make_dataset.bat --name celestialxianxia https://www.tiktok.com/@user/video/123
REM   (or put links in links.txt / video files in the videos folder, then run it)
REM Only use videos you have the right to use; personal use only.
cd /d "%~dp0"
call venv\Scripts\activate.bat || (echo Run setup_windows.bat first. & pause & exit /b 1)
python -c "import yt_dlp, imageio_ffmpeg" 2>nul || pip install -q yt-dlp imageio-ffmpeg
python make_dataset.py %*
pause
