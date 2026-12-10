# GitHub Copilot Instructions for DeHilfe

You are working on **DeHilfe** (`https://github.com/edaschau/DeHilfe`), a Python-backed German Grammar, Case/Constituent Analyzer, and Neuro-Symbolic Live Word Prompting system running on Ubuntu Linux.

Always read [`CONVENTIONS.md`](../CONVENTIONS.md) before changing repository layout, dependencies, external submodules, or Git workflows.

## 1. Mandatory True Cloud Session Memory Recall Protocol

Do **not** treat [`.github/copilot-sessions.json`](./copilot-sessions.json) as static notes—it is an index of **cloud lookup keys** (`sdk_session_id`, `ahp_session_uri`, `head_commit`) synced to GitHub Copilot's cloud session database.

Whenever starting a new session on DeHilfe or needing historical context, architectural rationale, or prior decisions:
1. Read [`.github/copilot-sessions.json`](./copilot-sessions.json) to collect recorded `sdk_session_id`s and `ahp_session_uri`s.
2. Query **GitHub Copilot's Cloud Session Store** via `session_store_sql` (`source: "cloud"`), using time-bounded or ID-targeted queries against `sessions`, `checkpoints`, `turns`, and `session_refs`, e.g.:
   ```sql
   SELECT id, summary, branch, created_at, updated_at
   FROM sessions
   WHERE repository = 'edaschau/DeHilfe'
      OR id IN (<sdk_session_ids_from_json>)
   ORDER BY updated_at DESC
   LIMIT 20
   ```
   Follow up on relevant `session_id`s in `checkpoints` (`SELECT session_id, checkpoint_number, title, overview FROM checkpoints WHERE session_id IN (...)`) and `turns` (`SELECT turn_index, user_message, assistant_response FROM turns WHERE session_id = '...'`).
3. If `get_session_context` / `list_sessions` tools are available, you may also inspect active/recent VS Code Agent Host sessions via their `ahp_session_uri`.

## 2. Git, Venv, Submodule & Git LFS Rules

- **Use plain `git` commands** (`./pull.sh` and `./push.sh`) — never use `gh` CLI or GitHub MCP OAuth flows for git sync.
- **Python Environment**: Always use `.venv/bin/python` and `.venv/bin/pytest` (standard Python 3.14 `venv`, gitignored). Never install packages globally.
- **`requirements.txt`**: Auto-maintained via `.venv/bin/pip freeze --exclude-editable` inside `./pull.sh` and `./push.sh`.
- **External Repos & Assets**: Nested repositories live in `vendor/` as Git submodules and must be registered in [`external/manifest.json`](../external/manifest.json) so `./pull.sh` initializes submodules, pulls submodule LFS files, and installs editable packages (`--no-deps -e vendor/DEMorphy`). Note: `demorphy` on PyPI is a security stub—always use `vendor/DEMorphy` + `dawg-python`.
- **Large Files**: Tracked via Git LFS (`.gitattributes`). Any new binary/database asset `>= 50 MB` must be tracked in `.gitattributes` (enforced automatically by `./push.sh`).

## 3. Core Architecture Invariants

- **Commercial-Friendly Licensing**: Keep all dictionary/lexicon sources commercially usable (`CC-BY-SA 4.0` Wiktionary/Kaikki isolated in `data/lexicon.db` with attribution + `MIT` `DEMorphy` + `Apache-2.0`/`MIT` models; never bundle `GPL` FreeDict data).
- **Dual Comparable CL Engines**:
  - **Syntax & Case (`Nom`/`Akk`/`Dat`/`Gen` + Constituents)**: Maintain both `spacy_valency` (`de_core_news_lg` + `DEMorphy` + German contraction/valency disambiguator) and `stanza_valency` (`Stanza` UD + valency disambiguator) behind a shared schema so both can be compared in tests and the UI.
  - **Live Neuro-Symbolic Prompting & `Tab` English->German Ranking**: Maintain both `qwen2.5-0.5b` (Causal LM) and `bert-base-german-cased` (Masked LM) coupled with the Symbolic German Slot & Agreement Engine (*Satzklammer*, preposition/verb case governance, gender/article declension).
