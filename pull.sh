#!/usr/bin/env bash
# DeHilfe Automated Pull & Environment Synchronization Script (Ubuntu Linux)
# Uses standard git, git submodule, git lfs, and standard Python venv (.venv).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

echo "=== [DeHilfe pull.sh] 1/6 Checking Ubuntu system prerequisites ==="
MISSING_APT=()
command -v git >/dev/null 2>&1 || MISSING_APT+=("git")
git lfs version >/dev/null 2>&1 || MISSING_APT+=("git-lfs")
command -v java >/dev/null 2>&1 || MISSING_APT+=("openjdk-21-jre-headless")
python3 -m venv --help >/dev/null 2>&1 || MISSING_APT+=("python3-venv")

if [ "${#MISSING_APT[@]}" -gt 0 ]; then
    echo "Installing missing Ubuntu packages: ${MISSING_APT[*]}"
    if command -v sudo >/dev/null 2>&1; then
        sudo -A apt-get update && sudo -A apt-get install -y "${MISSING_APT[@]}"
    else
        apt-get update && apt-get install -y "${MISSING_APT[@]}"
    fi
fi

git lfs install --local >/dev/null

echo "=== [DeHilfe pull.sh] 2/6 Pulling main Git repository & LFS assets ==="
BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "main")"
if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
    git pull --ff-only origin "$BRANCH"
    git lfs pull
else
    echo "Remote branch 'origin/$BRANCH' does not exist yet (initial bootstrap); skipping git pull."
fi

echo "=== [DeHilfe pull.sh] 3/6 Syncing nested vendor submodules & submodule LFS ==="
if [ -f .gitmodules ]; then
    git submodule sync --recursive
    git submodule update --init --recursive
    git submodule foreach --recursive 'git lfs pull || true'
fi

echo "=== [DeHilfe pull.sh] 4/6 Syncing standard Python venv (.venv) & requirements.txt ==="
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip setuptools wheel >/dev/null

if [ -s "requirements.txt" ]; then
    .venv/bin/pip install -r requirements.txt
fi

echo "=== [DeHilfe pull.sh] 5/6 Bootstrapping vendor packages, NLP models & SQLite lexicon ==="
SKIP_FLAG=()
if [ "${DEHILFE_SKIP_MODELS:-0}" = "1" ]; then
    SKIP_FLAG+=("--skip-models")
fi
.venv/bin/python scripts/sync_external.py "${SKIP_FLAG[@]}"

echo "=== [DeHilfe pull.sh] 6/6 Updating requirements.txt & Copilot cloud session index ==="
.venv/bin/pip freeze --exclude-editable | grep -Ev '^de[_-]core[_-]news[_-]' | LC_ALL=C sort > requirements.txt
.venv/bin/python scripts/sync_copilot_session.py || true

echo "=== [DeHilfe pull.sh] Complete! Environment is up to date. ==="
