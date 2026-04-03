@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" python -m venv venv
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Activate later with: venv\Scripts\activate.bat
echo Then run: python dnn_assignment.py
