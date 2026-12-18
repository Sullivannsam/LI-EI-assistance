@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo Python 3.11+ is required. Install it from https://www.python.org/downloads/windows/
  pause
  exit /b 1
)

if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if not exist .env (
  copy .env.example .env >nul
  echo Created .env from .env.example
)

echo.
echo Starting Li Ei (text chat mode). Make sure Ollama is running and li-ei:latest is installed.
echo For voice mode on Windows run: python main.py --push-to-talk --no-face
echo.
python main.py --chat --no-tts --no-face
pause
