@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
python aihub_jobs.py
pause
