#!/bin/sh
# Serve the whole notes folder locally (browsers cannot load ES modules / data files from file://).
cd "$(dirname "$0")/.." || exit 1
PORT="${1:-8765}"
echo "notes : http://localhost:${PORT}/"
echo "greedy: http://localhost:${PORT}/greedy.html"
echo "demo  : http://localhost:${PORT}/demo/"
exec python3 -m http.server "$PORT" --bind 127.0.0.1
