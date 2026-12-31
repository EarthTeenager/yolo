@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\labelImg.exe" "%~dp0smoke" "%~dp0smoke\classes.txt" "%~dp0smoke"
