@echo off
setlocal
cd /d "%~dp0"

where docker >nul 2>nul
if errorlevel 1 (
  echo Docker is not installed. Install Docker Desktop first: https://www.docker.com/products/docker-desktop/
  pause
  exit /b 1
)

if not exist .env (
  copy .env.example .env >nul
  echo Created .env from .env.example
)

echo Starting Ollama and Li Ei...
docker compose up -d --build ollama
docker compose run --rm ollama-pull
docker compose run --rm --build li-ei
pause
