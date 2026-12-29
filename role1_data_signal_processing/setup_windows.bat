@echo off
REM Run this ONCE: creates a private Python environment and installs everything.
python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name role1 --display-name "Role 1 (Inner Speech)"
echo.
echo Done. Next: edit DATA_ROOT in src\config.py if needed, then double-click start_jupyter.bat
pause
