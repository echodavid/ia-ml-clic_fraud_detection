#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

VENV=".venv"

if [ ! -d "$VENV" ]; then
  echo "→ Creando entorno virtual..."
  python3 -m venv "$VENV"
fi

source "$VENV/bin/activate"
echo "→ Instalando dependencias..."
pip install -q -r requirements.txt

echo "→ Iniciando backend en http://localhost:8001"
echo "   Docs: http://localhost:8001/docs"
uvicorn main:app --reload --host 0.0.0.0 --port 8001
