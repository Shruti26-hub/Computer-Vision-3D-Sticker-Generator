@echo off
cd /d "%~dp0"
echo Starting Sticker3D AR Server at http://127.0.0.1:8000 ...
".\.venv\Scripts\python.exe" app.py --open
pause
