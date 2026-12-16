# DeHilfe — German Grammar, Case/Constituent & Neuro-Symbolic Writing Helper

**DeHilfe** (`https://github.com/edaschau/DeHilfe`) is a Python-first Computational Linguistics writing assistant for German on Ubuntu Linux.

## Key Capabilities

1. **Automated Open-Source Grammar Checking (`LanguageTool`)**
   - Runs a self-hosted local **LanguageTool** Java HTTP server (`de-DE`) with zero rate limits and one-click replacement fixes.
2. **Commercial-Friendly German–English Lexicon & Full Paradigm Database (`data/lexicon.db`, Git LFS)**
   - **88,000+ German lemmas** compiled from Wiktionary/Kaikki (`CC-BY-SA 4.0` isolated data file, commercial-OK with attribution; see [`data/ATTRIBUTION.md`](./data/ATTRIBUTION.md)) + [`vendor/DEMorphy`](./vendor/DEMorphy) (`MIT`, 163 MB morphological DAWG) + deterministic German declension/valency tables.
   - Stores **English senses (FTS5)**, **Noun 8-cell case/plural paradigms** (including weak *n-Deklination*), **Verb conjugations across tenses/moods + auxiliary (`haben`/`sein`) + Valenz (`+Dat`/`+Acc`/`+Gen`)**, **Adjective strong/weak/mixed declensions**, **Artikel (`der/die/das`, `ein/kein`, `mein...`)**, **Pronouns**, and **Preposition case governance**.
3. **Dual Case (`Nominativ`, `Akkusativ`, `Dativ`, `Genitiv`) & Syntactic Constituent Engines**
   - **`spacy_valency`**: `spaCy` (`de_core_news_lg` TIGER parser + Morphologizer) + Preposition/Contraction/Verb Valency disambiguator (~8 ms).
   - **`stanza_valency`**: Stanford `Stanza` Neural UD v2 pipeline (with Multi-Word Token contraction splitting like `im → in + dem`) + Valency disambiguator.
   - Live constituent & case highlighting (`Subjekt`, `Akkusativobjekt`, `Dativobjekt`, `Genitiv`, `Prädikat / Satzklammer`, `Präpositionalphrase`, `Adverbial`) + side-by-side comparison mode.
4. **Neuro-Symbolic Live Word Prompting & `Ctrl+E` English→German Context Ranking**
   - Symbolic German Clause & Slot Analyzer tracks **V2 finite verb agreement** (including **adverb topicalization / subject-verb inversion** like `Heute gehe ich` / `Gestern habe ich`), **Nebensatz Verb-Endstellung** (`weil`/`dass`/`obwohl`), **Perfekt `haben` vs `sein` auxiliary matching**, **strict modal/zu Infinitiv Satzklammer**, **Wechselpräpositionen**, **plural Dativ (`mit den Kindern`)**, **ASCII umlaut digraphs** (`fuer`, `Buech`, `moecht`), and **Article–Adjective–Noun gender/case unification**.
   - Dual GPU-accelerated lightweight Language Models (`Qwen/Qwen2.5-0.5B` Causal LM vs `dbmdz/bert-base-german-cased` Bidirectional Masked LM) rank suggestions in real time (< 65 ms on RTX 3060).
   - **Live Noun–Article/Possessive Verification & Multi-Determiner Prompting**:
     - Typing a noun after an article/possessive (`Ich kaufe das Auto` vs `Ich kaufe der Auto` or `Ich helfe mein Hund`) immediately highlights the preceding determiner **green** inline if grammatically valid, or **red** with auto-inflected replacement options (`das Auto`, `mein Auto`, `ein Auto` / `meinem Hund`, `dem Hund`) if wrong.
     - **English lookup without an LLM** (`Ctrl+E`): the English query is typo-corrected with SymSpell (`hosue` → `house`), then three fast sources are fused by reciprocal-rank fusion: the lexicon's exact/full-text match, the Marian translator `Helsinki-NLP/opus-mt-en-de` (n-best), and the cross-lingual embeddings `intfloat/multilingual-e5-small` over `lemma (pos): gloss`. The dropdown header shows the correction. The popup ranks candidates in sentence context with German BERT by default (no LLM); its selector can switch to Qwen2.5-0.5B. The embedding index is built once by `./pull.sh` (cached in `.cache/english_match/`); until it is ready the lookup runs without that source.
   - Typing a bare noun (`Aut`, `bu`, or `Ctrl+E` → `car`) automatically prompts context-ranked `das Auto`, `mein Auto`, `ein Auto`, `sein Auto` in the sentence's required case alongside the base `der / die / das` gender badge.
   - **Ergonomic Keybindings**: Press **`Tab`** to apply the #1 (or selected) suggestion; **`Enter`** creates a normal newline unless you browsed with **`↑`/`↓`**; press **`Ctrl+E`** (or **`Alt+E`**) to toggle inline **English → German** lookup mode.
5. **`Alt+K` / `Alt+C` Syntactic Constituent & Whole-Sentence Case Switcher (`Nominativ / Akkusativ / Dativ / Genitiv`)**
   - Press **`Alt+K`** (or **`Alt+C`**) anywhere in a sentence to open the **Kasus Switcher** dropdown:
     - Cycle across syntactic constituents (`←` / `→`), view exact 4-case constituent declensions + LM sentence-fit scores, or apply local-LLM whole-sentence case adaptations (`Shift+Enter` or toggle **Whole Sentence**). Every adaptation is verified (target case via the parser, no new LanguageTool/valency issues, all nouns of the original kept); if no meaning-preserving sentence passes, the option says so instead of showing an unrelated sentence.
6. **`Alt+R` Rewrite options (Grammarly / DeepL-Write style)**
   - Shows several verified alternatives for the current sentence with a word-level diff: **Korrigiert** (LanguageTool + valency fixes applied) plus **Natürlicher / Formeller / Lockerer / Kürzer / Einfacher (B1)** from a local instruct LLM. Candidates that change the meaning or add grammar issues are dropped. `↑`/`↓` browse, `Enter` or `1-6` apply, `Esc` close.
7. **Übungstexte side panel**: 10 English ≈B2 paragraphs covering Nominativ/Akkusativ/Dativ/Genitiv to translate with the helper (case hints on demand).
8. **LanguageTool corrections in the dropdown**: click a highlighted problem and its corrections appear first in the suggestion dropdown.

**Rewrite/case LLM, speed & VRAM**: sentence rewrites and case adaptation run on a local instruct LLM, fastest backend first:
1. **Ollama / llama.cpp** (default): `qwen3:4b-instruct-2507-q4_K_M` (Apache-2.0, ~2.5 GB VRAM). `./pull.sh` downloads a private Ollama binary into `.cache/ollama/` (no root needed) and the model; DeHilfe starts its own server on port 11435 with 6 parallel slots. The server runs in the app's terminal process group, so it stops with the terminal (Ctrl+C, closing the window); a server left behind by a killed app is replaced on the next start, and the app stops the server it started on exit. Several DeHilfe processes share one server. Use your own server via `DEHILFE_OLLAMA_URL`.
2. **Hugging Face transformers** fallback: `Qwen/Qwen3-4B-Instruct-2507` 4-bit NF4 via bitsandbytes (~3 GB), or `Qwen/Qwen2.5-1.5B-Instruct` without CUDA. Force a backend with `DEHILFE_LLM_BACKEND=ollama|transformers`.
LanguageTool and parser results are cached, and LanguageTool, the parser, LLM generation and the LLM judge run concurrently.

## Quick Start (Ubuntu)

```bash
# Synchronize repo, Git LFS, vendor submodules, .venv, requirements.txt, and NLP models
./pull.sh

# Launch the FastAPI + Web UI server at http://127.0.0.1:8000
./run.sh

# Run automated tests & CL engine/model comparison benchmarks
.venv/bin/pytest -v -s

# Update requirements.txt, Copilot cloud session index, verify Git LFS, commit & push
./push.sh "feat: your commit message"
```

See [`CONVENTIONS.md`](./CONVENTIONS.md) and [`.github/copilot-instructions.md`](./.github/copilot-instructions.md) for external package conventions, Git LFS rules, and GitHub Copilot Cloud Session Recall.
