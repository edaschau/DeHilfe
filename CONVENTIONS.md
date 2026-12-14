# DeHilfe Repository & Engineering Conventions

> **Mandatory Reading for GitHub Copilot & Contributors**: This file defines the operational invariants for **DeHilfe** (`https://github.com/edaschau/DeHilfe`). An actionable summary and Cloud Session Recall Protocol are also placed in [`.github/copilot-instructions.md`](./.github/copilot-instructions.md) so VS Code GitHub Copilot loads them automatically at session start.

---

## 1. Platform & Git Automation (`./pull.sh` & `./push.sh`)

- **Target OS**: Ubuntu Linux (`x86_64`, CUDA GPU supported with automatic CPU fallback).
- **GPU troubleshooting**: A silent CPU fallback makes the Kasus menu/LLM extremely slow with near-zero VRAM. After a kernel update, check `nvidia-smi` and `/api/health` (`cuda_available`, `llm_status`, `llm.device`); if the GPU is missing, install `linux-modules-nvidia-<ver>-open-$(uname -r)` and run `sudo modprobe nvidia`. The live server (~4.8 GB) and `pytest` (own models) cannot share a 6 GB GPU: stop the server before running tests.
- **Pure Standard Git Only**: All automation uses standard `git`, `git submodule`, and `git lfs` commands directly — **never** `gh` CLI or browser-OAuth MCP wrappers for repository sync.
- **`./pull.sh` Responsibilities**:
  1. Verifies/installs required Ubuntu system packages declared in [`external/manifest.json`](./external/manifest.json) (e.g., `git-lfs`, `openjdk-21-jre-headless` for local LanguageTool, `python3-venv`).
  2. Runs `git pull --ff-only` (when upstream branch exists) and `git lfs pull`.
  3. Initializes and updates all nested repositories under `vendor/` (`git submodule sync --recursive && git submodule update --init --recursive`) **including** running `git lfs pull` inside submodules (such as `vendor/DEMorphy`'s 163 MB `words.dg` morphological DAWG).
  4. Creates `.venv` (`python3 -m venv .venv`, Python 3.14+) if missing, installs `requirements.txt`, installs `vendor/` editable packages declared in `external/manifest.json`, and bootstraps NLP models/lexicon assets via `scripts/sync_external.py`.
  5. Refreshes `requirements.txt` (`pip freeze --exclude-editable`) and updates `.github/copilot-sessions.json`.
- **`./push.sh` Responsibilities**:
  1. Exports exact `.venv` dependencies into `requirements.txt` (`pip freeze --exclude-editable`, excluding local editable `vendor/` paths so `requirements.txt` stays 100% portable).
  2. Syncs GitHub Copilot cloud session lookup keys via `scripts/sync_copilot_session.py` into [`.github/copilot-sessions.json`](./.github/copilot-sessions.json).
  3. **Automatic Large-File LFS Guard**: Scans workspace files `>= 50 MB` (outside `.gitignore`d paths and `vendor/`) and automatically registers matching patterns in `.gitattributes` via `git lfs track` *before* `git add`, preventing GitHub's 100 MB blob rejection.
  4. Verifies submodule cleanliness, commits staged work, rebases cleanly if remote advanced, pushes Git LFS objects, and runs `git push -u origin <branch>`.

---

## 2. GitHub Copilot True Cloud Memory Recall

DeHilfe does **not** rely on static prose markdown diaries to fake memory. Instead, it connects VS Code GitHub Copilot directly to GitHub's **Cloud Session Store**:

1. **Structured Cloud Lookup Index ([`.github/copilot-sessions.json`](./.github/copilot-sessions.json))**:
   - Automatically updated by `scripts/sync_copilot_session.py` during `./push.sh` and `./pull.sh`.
   - Stores **cloud lookup identifiers**: `sdk_session_id` (UUID synced to GitHub Copilot's cloud DuckDB store), optional `ahp_session_uri` (`ahp-session:/...` for VS Code Agent Host), git `branch`, `head_commit`, and timestamps.
2. **Cloud Recall Execution (Mandatory for Copilot)**:
   - On session start or when prior architectural context is needed, Copilot runs `session_store_sql` (`source: "cloud"`) querying `sessions`, `checkpoints`, `turns`, and `session_refs` filtered by `repository = 'edaschau/DeHilfe'` **and** `id IN (<indexed sdk_session_ids from .github/copilot-sessions.json>)`.
   - For active/recent VS Code sessions on the same host, Copilot can additionally call `list_sessions` / `get_session_context` using the recorded `ahp_session_uri`.

---

## 3. Hosting External Packages, Nested Repos & Large Files

Whenever adding a new dependency or external asset, follow this strict convention so `./pull.sh` sets up everything automatically:

1. **Standard PyPI Libraries**:
   - Install inside `.venv` (`.venv/bin/pip install <pkg>`). Never commit `.venv/`. `./push.sh` and `./pull.sh` automatically regenerate `requirements.txt`.
   - *Security Note*: Never install `demorphy` from PyPI (`999.9.9` is a dependency-confusion placeholder); `DEMorphy` is hosted via `vendor/DEMorphy` + `dawg-python`.
2. **External Git Repositories Inside This Repo (`vendor/`)**:
   - Add as a standard Git submodule under `vendor/<Name>`:
     ```bash
     git submodule add <https-git-url> vendor/<Name>
     ```
   - Register its installation rule in [`external/manifest.json`](./external/manifest.json) under `"vendor_python_packages"` (for example, `{"name": "DEMorphy", "path": "vendor/DEMorphy", "pip_args": ["--no-deps", "-e"]}`).
3. **Ubuntu System Packages, Model Weights & Lexicon Assets**:
   - Register Ubuntu `apt` packages under `"apt_packages"` in [`external/manifest.json`](./external/manifest.json).
   - Register HuggingFace / Stanza / spaCy / LanguageTool runtime assets under `"runtime_models"` in `external/manifest.json` (cached in `.cache/`, excluded by `.gitignore`, auto-downloaded by `scripts/sync_external.py`).
   - Compiled project datasets that belong to the repository (such as `data/lexicon.db`) live in `data/` and are tracked via **Git LFS** (`.gitattributes`).

---

## 4. Data & Licensing Policy (Commercial-Readiness)

All bundled code and datasets must permit **commercial use**:
- **Avoid GPL datasets** (e.g., GPL-licensed FreeDict dictionaries must **not** be bundled).
- **Approved Data Sources**:
  - **DEMorphy** (`vendor/DEMorphy`): **MIT License** (commercial-permissive).
  - **Kaikki / Wiktionary German–English Extraction** (`data/lexicon.db`): **CC-BY-SA 4.0** (explicitly allows commercial use; ShareAlike applies strictly to adaptations of the dictionary database file itself with attribution in `data/ATTRIBUTION.md`, keeping all DeHilfe Python/UI code independent).
  - **Deterministic Declension/Valency Tables** (`dehilfe/services/paradigms.py`): Original MIT-compatible code & linguistic rules.
  - **Models**: `Qwen/Qwen2.5-0.5B` (**Apache-2.0**), `Qwen/Qwen2.5-1.5B-Instruct` (**Apache-2.0**), `Qwen/Qwen3-4B-Instruct-2507` (**Apache-2.0**, GGUF via `Ollama` **MIT**, or 4-bit via `bitsandbytes` **MIT**), `dbmdz/bert-base-german-cased` (**MIT**), `intfloat/multilingual-e5-small` (**MIT**, Ctrl+E English lookup embeddings), `Helsinki-NLP/opus-mt-en-de` (**CC-BY-4.0**, fast EN→DE n-best translation), `SymSpell` / `symspellpy` (**MIT**, typo correction), `spaCy` (**MIT**), `Stanza` (**Apache-2.0**), `LanguageTool` (**LGPL-2.1**, invoked out-of-process over HTTP).
