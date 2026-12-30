#!/bin/zsh
# Starts the database and the app. Then open http://127.0.0.1:8000
set -e
cd "${0:A:h}/.."
scripts/db.sh start
[[ -d frontend/dist ]] || (cd frontend && npm install && npm run build)
exec .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port ${PORT:-8000}
