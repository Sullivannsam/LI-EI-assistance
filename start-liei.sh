#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed. Install Docker first."
  exit 1
fi

[ -f .env ] || cp .env.example .env

echo "Starting Ollama and Li Ei..."
docker compose up -d --build ollama
docker compose run --rm ollama-pull
docker compose run --rm --build li-ei
