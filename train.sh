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

echo "→ Iniciando pipeline de entrenamiento..."
python main.py
