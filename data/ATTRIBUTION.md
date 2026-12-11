# Data Sources & Commercial License Attribution

DeHilfe separates its application source code from external linguistic datasets so the project remains clean and usable in both personal and future commercial contexts:

1. **German–English Dictionary & Inflection Forms (`data/lexicon.db`)**
   - **Source**: Extracted from English Wiktionary German-language entries via [Kaikki.org / Wiktextract](https://kaikki.org/dictionary/German/) (by Tatu Ylonen).
   - **License**: [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/).
   - **Commercial Usage Note**: CC BY-SA 4.0 explicitly permits commercial use. The ShareAlike condition applies solely to adaptations of the dictionary database (`data/lexicon.db`), which should remain downloadable with this attribution notice if distributed commercially; independent Python backend code, neural inference code, and UI assets are separate software works.

2. **DEMorphy German Morphological Analyzer (`vendor/DEMorphy`)**
   - **Source**: [DuyguA/DEMorphy](https://github.com/DuyguA/DEMorphy) by Duygu Altinok, built on compactified German morphological paradigms.
   - **License**: **MIT License** (commercial-permissive).

3. **German Article, Pronoun, Preposition & Adjective Declension Engine (`dehilfe/services/paradigms.py`)**
   - **Source**: Original deterministic linguistic tables authored for DeHilfe.
   - **License**: **MIT License**.

4. **Language Models & NLP Engines (Downloaded to gitignored `.cache/`)**
   - `Qwen/Qwen2.5-0.5B`: **Apache-2.0 License**
   - `Qwen/Qwen2.5-1.5B-Instruct`: **Apache-2.0 License**
   - `dbmdz/bert-base-german-cased`: **MIT License**
   - `spaCy` (`de_core_news_lg`): **MIT / CC BY-SA 4.0**
   - `Stanza`: **Apache-2.0 License**
   - `LanguageTool`: **LGPL-2.1** (executed as a standalone local Java HTTP server process)
