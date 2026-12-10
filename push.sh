#!/usr/bin/env bash
# DeHilfe Automated Commit, LFS Verification & Push Script (Ubuntu Linux)
# Uses pure standard git + git lfs + git submodule (no gh CLI).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

COMMIT_MSG="${1:-chore: sync DeHilfe workspace ($(date -u +'%Y-%m-%d %H:%M:%S UTC'))}"

echo "=== [DeHilfe push.sh] 1/6 Exporting .venv pins to requirements.txt ==="
if [ ! -x ".venv/bin/pip" ]; then
    echo "ERROR: .venv not found. Run ./pull.sh first." >&2
    exit 1
fi
.venv/bin/pip freeze --exclude-editable | grep -Ev '^de[_-]core[_-]news[_-]' | LC_ALL=C sort > requirements.txt

echo "=== [DeHilfe push.sh] 2/6 Syncing GitHub Copilot Cloud Session lookup index ==="
.venv/bin/python scripts/sync_copilot_session.py

echo "=== [DeHilfe push.sh] 3/6 Checking large files (>= 50 MB) for Git LFS tracking ==="
git lfs install --local >/dev/null
while IFS= read -r -d '' bigfile; do
    relpath="${bigfile#./}"
    if git check-ignore -q "$relpath"; then
        continue
    fi
    attr="$(git check-attr filter -- "$relpath" | awk -F': ' '{print $3}')"
    if [ "$attr" != "lfs" ]; then
        echo "[LFS auto-track] Registering '$relpath' (>= 50 MB) in .gitattributes"
        git lfs track "$relpath"
    fi
done < <(find . -path './.git' -prune -o -path './.venv' -prune -o -path './.cache' -prune -o -path './vendor' -prune -o -path './.pubmed-search' -prune -o -type f -size +50M -print0)

echo "=== [DeHilfe push.sh] 4/6 Checking submodule state & staging changes ==="
if [ -f .gitmodules ]; then
    DIRTY_SUBMODULES="$(git submodule foreach --quiet 'if [ -n "$(git status --porcelain)" ]; then echo $name; fi')"
    if [ -n "$DIRTY_SUBMODULES" ]; then
        echo "WARNING: Uncommitted local modifications detected inside submodule(s): $DIRTY_SUBMODULES" >&2
    fi
fi

git add -A

if ! git diff --cached --quiet; then
    git commit -m "$COMMIT_MSG"
else
    echo "Working tree clean; no new commit needed."
fi

echo "=== [DeHilfe push.sh] 5/6 Reconciling with remote & pushing Git LFS objects ==="
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
    git pull --rebase --autostash origin "$BRANCH"
fi
git lfs push --all origin "$BRANCH"

echo "=== [DeHilfe push.sh] 6/6 Pushing branch '$BRANCH' to origin ==="
git push -u origin "$BRANCH"

echo "=== [DeHilfe push.sh] Push succeeded! ==="
