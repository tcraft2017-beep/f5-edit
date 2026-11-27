@echo off
rem Веб-редактор озвучки: http://127.0.0.1:8790 (браузер откроется сам)
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
".venv\Scripts\python.exe" app.py
pause
