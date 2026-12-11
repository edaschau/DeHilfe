#!/usr/bin/env bash
# Launch the DeHilfe FastAPI + Web UI server using .venv
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

export HF_HOME="${REPO_ROOT}/.cache/huggingface"
export LTP_PATH="${REPO_ROOT}/.cache/languagetool"

PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"

echo "Starting DeHilfe at http://${HOST}:${PORT} ..."
exec .venv/bin/uvicorn dehilfe.app:app --host "$HOST" --port "$PORT"
