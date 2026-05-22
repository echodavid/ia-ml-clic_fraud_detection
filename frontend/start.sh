#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

PORT=3000

echo "→ Sirviendo frontend en http://localhost:${PORT}"
echo "   Asegurate de que el backend este corriendo en :8001"

# Abre el navegador después de un momento
(sleep 1 && open "http://localhost:${PORT}") &

python3 -m http.server "$PORT"
