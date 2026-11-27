@echo off
rem Переговорить слово в готовой озвучке:  edit.bat файл.wav "текст с [исправл+енным] словом" [число дублей]
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set TAKES=%~3
if "%TAKES%"=="" set TAKES=6
"%~dp0.venv\Scripts\python.exe" "%~dp0edit_audio.py" --audio "%~1" --target "%~2" --takes %TAKES%
