"""High-speed SQLite + DEMorphy German-English Lexicon & Morphological Paradigm Service."""

from __future__ import annotations

import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import dawg_python

# Provide pure-Python dawg compatibility shim before importing vendor DEMorphy on Python 3.14+
sys.modules.setdefault("dawg", dawg_python)

from demorphy import Analyzer as DEMorphyAnalyzer  # noqa: E402

from dehilfe.services.paradigms import (  # noqa: E402
    ARTICLE_TABLES,
    CASE_LABELS_DE,
    PREPOSITION_VALENCY,
    PRONOUN_PARADIGMS,
    build_analytic_verb_tenses,
    decline_adjective_stem,
    inflect_adjective,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = REPO_ROOT / "data" / "lexicon.db"

FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9äöüÄÖÜß]+")
_EN_WORD_RE = re.compile(r"[a-z]{2,}")
_DE_WORD_RE = re.compile(r"[a-zäöüß]+")
_DE_FUNCTION_WORDS = frozenset(
    {"der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "eines", "ich", "du", "er",
     "sie", "es", "wir", "ihr", "mich", "dich", "sich", "nicht", "zu", "man", "und", "oder", "etwas", "jemand"}
)

# Everyday A1-B1 German core vocabulary prioritized so rare literary multi-sense words never crowd out common learner words
B1_CORE_LEMMAS = {
    # Core nouns
    "Auto", "Buch", "Hund", "Katze", "Haus", "Wohnung", "Zimmer", "Tisch", "Stuhl",
    "Mann", "Frau", "Kind", "Freund", "Freundin", "Familie", "Mutter", "Vater", "Bruder", "Schwester",
    "Lehrer", "Lehrerin", "Student", "Studentin", "Schüler", "Arzt", "Ärztin", "Chef", "Kollege", "Mensch", "Leute",
    "Arbeit", "Beruf", "Schule", "Universität", "Kurs", "Sprache", "Deutsch", "Wort", "Satz", "Frage", "Antwort",
    "Zeit", "Tag", "Woche", "Monat", "Jahr", "Stunde", "Minute", "Morgen", "Abend", "Nacht", "Wochenende",
    "Stadt", "Land", "Straße", "Weg", "Platz", "Park", "Bahnhof", "Flughafen", "Supermarkt", "Geschäft", "Restaurant", "Kino",
    "Bus", "Zug", "Fahrrad", "Flugzeug", "Ticket", "Reise", "Urlaub", "Hotel",
    "Essen", "Wasser", "Kaffee", "Tee", "Brot", "Kuchen", "Apfel", "Küche", "Frühstück", "Mittagessen", "Abendessen",
    "Geld", "Preis", "Problem", "Idee", "Plan", "Grund", "Hilfe", "Regen", "Sonne", "Wetter", "Hand", "Kopf", "Name",
    "Brief", "Nachricht", "Handy", "Computer", "Film", "Musik", "Buch", "Zeitung", "Bild", "Foto", "Geschenk", "Kleidung",
    # Core verbs
    "sein", "haben", "werden", "können", "müssen", "wollen", "sollen", "dürfen", "mögen",
    "machen", "gehen", "kommen", "fahren", "fliegen", "laufen", "bleiben", "stehen", "sitzen", "liegen",
    "sehen", "hören", "sprechen", "sagen", "fragen", "antworten", "erzählen", "erklären", "verstehen", "wissen", "kennen", "glauben", "denken",
    "essen", "trinken", "kochen", "kaufen", "verkaufen", "bezahlen", "kosten", "geben", "nehmen", "bringen", "holen", "bekommen", "finden", "suchen",
    "lesen", "schreiben", "lernen", "studieren", "arbeiten", "helfen", "danken", "gefallen", "gehören", "passen", "folgen", "gratulieren",
    "wohnen", "leben", "schlafen", "aufstehen", "anfangen", "beginnen", "enden", "spielen", "treffen", "besuchen", "einladen", "warten", "brauchen",
    "öffnen", "schließen", "zeigen", "schicken", "tragen", "legen", "stellen", "setzen", "vergessen", "verlieren", "gewinnen", "versuchen",
    # Core adjectives
    "gut", "schlecht", "groß", "klein", "neu", "alt", "jung", "schön", "hässlich", "lang", "kurz",
    "schnell", "langsam", "teuer", "billig", "günstig", "wichtig", "interessant", "langweilig", "einfach", "schwer", "leicht",
    "krank", "gesund", "müde", "wach", "glücklich", "traurig", "zufrieden", "fertig", "bereit", "frei", "voll", "leer",
    "warm", "kalt", "heiß", "kühl", "hell", "dunkel", "laut", "leise", "stark", "schwach", "reich", "arm", "nett", "freundlich", "klug",
}


def expand_umlaut_prefixes(prefix: str) -> list[str]:
    """Expand ASCII umlaut/eszett digraphs (ae/oe/ue/ss -> ä/ö/ü/ß) for non-German keyboard learners."""
    low = prefix.strip().lower()
    if not low:
        return []
    variants = [low]
    replacements = (("ae", "ä"), ("oe", "ö"), ("ue", "ü"), ("ss", "ß"))
    for src, dst in replacements:
        if src in low:
            cur_len = len(variants)
            for idx in range(cur_len):
                cand = variants[idx].replace(src, dst)
                if cand not in variants:
                    variants.append(cand)
    return variants[:8]


def matches_german_prefix(word: str, prefix: str) -> bool:
    """Return True if `word` starts with `prefix`, tolerating ASCII umlaut digraphs (ue->ü, oe->ö, ae->ä, ss->ß)."""
    if not prefix:
        return True
    w_low = word.lower()
    for v in expand_umlaut_prefixes(prefix):
        if w_low.startswith(v):
            return True
    return False


class LexiconService:
    """Thread-safe read-only query interface over data/lexicon.db + vendor/DEMorphy."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or DEFAULT_DB_PATH
        if not self.db_path.is_file():
            raise FileNotFoundError(
                f"Lexicon database not found at {self.db_path}. Run `./pull.sh` or `.venv/bin/python scripts/build_lexicon.py`."
            )
        self._demorphy: DEMorphyAnalyzer | None = None

    @property
    def demorphy(self) -> DEMorphyAnalyzer:
        if self._demorphy is None:
            self._demorphy = DEMorphyAnalyzer(char_subs_allowed=True)
        return self._demorphy

    def _connect(self) -> sqlite3.Connection:
        uri = f"file:{self.db_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def analyze_morphology(self, token: str) -> list[dict[str, str]]:
        """Analyze any German surface token using DEMorphy (MIT) 163MB DAWG dictionary."""
        if not token or not any(ch.isalpha() for ch in token):
            return []
        out: list[dict[str, str]] = []
        seen: set[tuple[str, ...]] = set()
        for cand in (token, token.capitalize(), token.lower()):
            try:
                analyses = self.demorphy.analyze(cand)
            except Exception:
                analyses = []
            for item in analyses:
                sig = (
                    str(getattr(item, "lemma", "") or ""),
                    str(getattr(item, "category", "") or ""),
                    str(getattr(item, "case", "") or ""),
                    str(getattr(item, "numerus", "") or ""),
                    str(getattr(item, "gender", "") or ""),
                    str(getattr(item, "tense", "") or ""),
                    str(getattr(item, "person", "") or ""),
                )
                if sig in seen:
                    continue
                seen.add(sig)
                out.append(
                    {
                        "lemma": sig[0],
                        "category": sig[1],
                        "case": sig[2],
                        "number": sig[3],
                        "gender": sig[4],
                        "tense": sig[5],
                        "person": sig[6],
                    }
                )
            if out:
                break
        return out[:12]

    def search_english(self, query: str, limit: int = 15) -> list[dict[str, Any]]:
        """Search German words matching an English word/phrase, returning lemmas, English explanations,
        and full morphological metadata ready for context/grammar ranking.
        """
        q = query.strip().lower()
        for prefix in ("to ", "a ", "an ", "the "):
            if q.startswith(prefix) and len(q) > len(prefix) + 1:
                q = q[len(prefix):].strip()
        tokens = FTS_TOKEN_RE.findall(q)
        if not tokens:
            return []

        fts_exact_expr = " AND ".join(f'"{t}"' for t in tokens)
        fts_prefix_expr = " AND ".join(f'"{t}"*' for t in tokens)
        results: dict[int, dict[str, Any]] = {}

        with self._connect() as conn:
            # 1. Exact / comma-list match on extracted English headwords (highest precision)
            exact_rows = conn.execute(
                """
                SELECT l.id, l.lemma, l.pos, l.gender, l.article, l.valency, l.auxiliary,
                       l.separable, l.sense_count, l.primary_gloss,
                       s.sense_idx, s.headword_en, s.gloss_en, s.grammar_note
                FROM senses s
                JOIN lexemes l ON l.id = s.lexeme_id
                WHERE lower(s.headword_en) = ?
                   OR lower(s.headword_en) LIKE ?
                   OR lower(s.headword_en) LIKE ?
                   OR lower(s.headword_en) LIKE ?
                ORDER BY
                    CASE
                        WHEN lower(s.headword_en) = ? THEN 0
                        WHEN lower(s.headword_en) LIKE ? OR lower(s.headword_en) LIKE ? THEN 1
                        ELSE 2
                    END,
                    s.sense_idx ASC,
                    length(l.lemma) ASC,
                    l.sense_count DESC
                LIMIT ?
                """,
                (q, f"{q}, %", f"%, {q}", f"%, {q}, %", q, f"{q}, %", f"%, {q}", limit * 3),
            ).fetchall()

            for r in exact_rows:
                lid = int(r["id"])
                if lid not in results:
                    hw_items = [x.strip() for x in r["headword_en"].lower().split(",")]
                    tier = 0 if (hw_items and hw_items[0] == q) else (1 if q in hw_items else 2)
                    results[lid] = {
                        "lexeme_id": lid,
                        "lemma": r["lemma"],
                        "pos": r["pos"],
                        "gender": r["gender"],
                        "article": r["article"],
                        "valency": r["valency"],
                        "auxiliary": r["auxiliary"],
                        "separable": bool(r["separable"]),
                        "sense_count": int(r["sense_count"]),
                        "sense_idx": int(r["sense_idx"]),
                        "headword_en": r["headword_en"],
                        "gloss_en": r["gloss_en"],
                        "primary_gloss": r["primary_gloss"],
                        "grammar_note": r["grammar_note"],
                        "lexical_match_tier": tier,
                    }

            # 2a. Exact-token FTS5 match (prevents 'car' from matching 'carry' or 'cards')
            if len(results) < limit:
                fts_rows = conn.execute(
                    """
                    SELECT l.id, l.lemma, l.pos, l.gender, l.article, l.valency, l.auxiliary,
                           l.separable, l.sense_count, l.primary_gloss,
                           f.headword_en, f.gloss_en, bm25(senses_fts, 5.0, 1.5, 0.5) AS rank_score
                    FROM senses_fts f
                    JOIN lexemes l ON l.id = f.lexeme_id
                    WHERE senses_fts MATCH ?
                    ORDER BY rank_score ASC, l.sense_count DESC
                    LIMIT ?
                    """,
                    (fts_exact_expr, limit * 2),
                ).fetchall()
                for r in fts_rows:
                    lid = int(r["id"])
                    if lid not in results:
                        results[lid] = {
                            "lexeme_id": lid,
                            "lemma": r["lemma"],
                            "pos": r["pos"],
                            "gender": r["gender"],
                            "article": r["article"],
                            "valency": r["valency"],
                            "auxiliary": r["auxiliary"],
                            "separable": bool(r["separable"]),
                            "sense_count": int(r["sense_count"]),
                            "headword_en": r["headword_en"],
                            "gloss_en": r["gloss_en"],
                            "primary_gloss": r["primary_gloss"],
                            "grammar_note": None,
                            "lexical_match_tier": 2,
                        }

            # 2b. Prefix-wildcard FTS5 fallback only when typing an incomplete English prefix (< 4 exact hits)
            if len(results) < 4:
                fts_pref_rows = conn.execute(
                    """
                    SELECT l.id, l.lemma, l.pos, l.gender, l.article, l.valency, l.auxiliary,
                           l.separable, l.sense_count, l.primary_gloss,
                           f.headword_en, f.gloss_en, bm25(senses_fts, 5.0, 1.5, 0.5) AS rank_score
                    FROM senses_fts f
                    JOIN lexemes l ON l.id = f.lexeme_id
                    WHERE senses_fts MATCH ?
                    ORDER BY rank_score ASC, length(f.headword_en) ASC, l.sense_count DESC
                    LIMIT ?
                    """,
                    (fts_prefix_expr, limit * 2),
                ).fetchall()
                for r in fts_pref_rows:
                    lid = int(r["id"])
                    if lid not in results:
                        results[lid] = {
                            "lexeme_id": lid,
                            "lemma": r["lemma"],
                            "pos": r["pos"],
                            "gender": r["gender"],
                            "article": r["article"],
                            "valency": r["valency"],
                            "auxiliary": r["auxiliary"],
                            "separable": bool(r["separable"]),
                            "sense_count": int(r["sense_count"]),
                            "headword_en": r["headword_en"],
                            "gloss_en": r["gloss_en"],
                            "primary_gloss": r["primary_gloss"],
                            "grammar_note": None,
                            "lexical_match_tier": 3,
                        }

            # Enrich all matched lexemes with all English senses + target inflection helpers
            items = list(results.values())[: limit * 2]
            for item in items:
                self._enrich_item(conn, item)

        items.sort(
            key=lambda x: (
                x["lexical_match_tier"],
                x.get("sense_idx", 2),
                len(x["lemma"]),
                -x["sense_count"],
            )
        )
        return items[:limit]

    def _enrich_item(self, conn: sqlite3.Connection, item: dict[str, Any]) -> None:
        """Attach all English glosses and the noun/verb paradigm needed to inflect a matched lexeme."""
        lid = item["lexeme_id"]
        s_rows = conn.execute(
            "SELECT gloss_en FROM senses WHERE lexeme_id = ? ORDER BY sense_idx ASC LIMIT 4",
            (lid,),
        ).fetchall()
        item["all_glosses"] = [sr["gloss_en"] for sr in s_rows]
        if item["pos"] == "noun":
            np = conn.execute("SELECT * FROM noun_paradigms WHERE lexeme_id = ?", (lid,)).fetchone()
            if np:
                item["noun_forms"] = dict(np)
        elif item["pos"] == "verb":
            vp = conn.execute("SELECT * FROM verb_paradigms WHERE lexeme_id = ?", (lid,)).fetchone()
            if vp:
                item["verb_forms"] = dict(vp)

    def hydrate_lexemes(self, lexeme_ids: list[int], tier: int = 2) -> dict[int, dict[str, Any]]:
        """search_english-style hit records for lexemes found by a non-lexical source (MT, embeddings)."""
        out: dict[int, dict[str, Any]] = {}
        with self._connect() as conn:
            for lid in lexeme_ids:
                row = conn.execute(
                    "SELECT id, lemma, pos, gender, article, valency, auxiliary, separable, sense_count, primary_gloss "
                    "FROM lexemes WHERE id = ?",
                    (lid,),
                ).fetchone()
                if row is None:
                    continue
                sense = conn.execute(
                    "SELECT sense_idx, headword_en, gloss_en, grammar_note FROM senses "
                    "WHERE lexeme_id = ? ORDER BY sense_idx ASC LIMIT 1",
                    (lid,),
                ).fetchone()
                gloss = (sense["gloss_en"] if sense else row["primary_gloss"]) or ""
                item: dict[str, Any] = {
                    "lexeme_id": int(row["id"]),
                    "lemma": row["lemma"],
                    "pos": row["pos"],
                    "gender": row["gender"],
                    "article": row["article"],
                    "valency": row["valency"],
                    "auxiliary": row["auxiliary"],
                    "separable": bool(row["separable"]),
                    "sense_count": int(row["sense_count"]),
                    "sense_idx": int(sense["sense_idx"]) if sense else 0,
                    "headword_en": (sense["headword_en"] if sense else gloss) or "",
                    "gloss_en": gloss,
                    "primary_gloss": row["primary_gloss"],
                    "grammar_note": sense["grammar_note"] if sense else None,
                    "lexical_match_tier": tier,
                }
                self._enrich_item(conn, item)
                out[lid] = item
        return out

    def lexeme_id_for_german(self, text: str) -> int | None:
        """Lexeme of a German phrase or inflected form: first content word, lemma match before surface forms."""
        words = _DE_WORD_RE.findall(re.sub(r"^\s*zu\s+", "", text.strip().lower()))
        with self._connect() as conn:
            for word in words:
                if word in _DE_FUNCTION_WORDS:
                    continue
                row = conn.execute(
                    "SELECT id FROM lexemes WHERE lemma_lower = ? ORDER BY sense_count DESC LIMIT 1", (word,)
                ).fetchone()
                if row is None:
                    row = conn.execute(
                        "SELECT l.id FROM surface_forms s JOIN lexemes l ON l.id = s.lexeme_id "
                        "WHERE s.form_lower = ? ORDER BY l.sense_count DESC LIMIT 1",
                        (word,),
                    ).fetchone()
                if row is not None:
                    return int(row["id"])
        return None

    def english_word_counts(self) -> Counter:
        """Word frequencies of the English headwords and glosses (the vocabulary for typo correction)."""
        counts: Counter = Counter()
        with self._connect() as conn:
            for hw, gl in conn.execute("SELECT headword_en, gloss_en FROM senses"):
                counts.update(_EN_WORD_RE.findall(f"{hw} {gl}".lower()))
        return counts

    def lexeme_embedding_rows(self) -> list[tuple[int, str, str, str]]:
        """(id, lemma, pos, English gloss) for every lexeme in id order (rows of the embedding index)."""
        with self._connect() as conn:
            return [
                (int(r[0]), r[1], r[2], r[3] or "")
                for r in conn.execute("SELECT id, lemma, pos, primary_gloss FROM lexemes ORDER BY id")
            ]

    def inflect_lexeme_for_slot(
        self,
        item: dict[str, Any],
        expected_case: str | None = None,
        expected_number: str | None = None,
        expected_gender: str | None = None,
        expected_verb_slot: str | None = None,
        det_type: str = "definite",
        include_article: bool = False,
    ) -> tuple[str, str]:
        """Return (inflected_surface_form, grammatical_form_label) matching the active sentence slot."""
        pos = item.get("pos")
        lemma = item["lemma"]

        if pos == "noun":
            nf = item.get("noun_forms") or {}
            gender = nf.get("gender") or item.get("gender") or "Masc"
            case = expected_case if expected_case in ("Nom", "Acc", "Dat", "Gen") else "Nom"
            num = "pl" if expected_number == "Plur" else "sg"
            col = f"{case.lower()}_{num}"
            word_form = nf.get(col)
            if not word_form or word_form == "—":
                word_form = lemma
            art_key = "Plur" if num == "pl" else gender
            art = ARTICLE_TABLES["definite"][case][art_key]
            label = f"{art} {word_form} ({CASE_LABELS_DE[case]} {'Pl' if num == 'pl' else 'Sg'} · {ARTICLE_TABLES['definite']['Nom'].get(gender, 'der')} {lemma})"
            if include_article:
                return f"{art} {word_form}", label
            return word_form, label

        if pos == "verb":
            vf = item.get("verb_forms") or {}
            slot = expected_verb_slot or "inf"
            slot_labels = {
                "inf": "Infinitiv",
                "pp2": "Partizip II",
                "pres_1sg": "Präsens 1.Sg (ich)",
                "pres_2sg": "Präsens 2.Sg (du)",
                "pres_3sg": "Präsens 3.Sg (er/sie/es)",
                "pres_1pl": "Präsens 1.Pl (wir)",
                "pres_2pl": "Präsens 2.Pl (ihr)",
                "pres_3pl": "Präsens 3.Pl (sie/Sie)",
                "past_1sg": "Präteritum 1.Sg",
                "past_3sg": "Präteritum 3.Sg",
            }
            col_map = {
                "inf": "infinitive",
                "pp2": "partizip_ii",
                "pres_1sg": "pres_1sg",
                "pres_2sg": "pres_2sg",
                "pres_3sg": "pres_3sg",
                "pres_1pl": "pres_1pl",
                "pres_2pl": "pres_2pl",
                "pres_3pl": "pres_3pl",
                "past_1sg": "past_1sg",
                "past_3sg": "past_3sg",
            }
            col = col_map.get(slot, "infinitive")
            word_form = vf.get(col) or lemma
            valency = item.get("valency")
            v_tag = f" · +{valency}" if valency and valency not in ("Acc", "Intrans") else ""
            return word_form, f"{slot_labels.get(slot, 'Verb')}{v_tag}"

        if pos == "adj" and expected_case in ("Nom", "Acc", "Dat", "Gen") and expected_gender:
            g_target = "Plur" if expected_number == "Plur" else expected_gender
            inflected = inflect_adjective(lemma, expected_case, g_target, det_type=det_type)
            return inflected, f"Adjektiv ({CASE_LABELS_DE[expected_case]} · {g_target})"

        return lemma, pos

    def query_adjective_candidates(self, prefix: str, limit: int = 10) -> list[dict[str, Any]]:
        """Query German adjective lemmas matching `prefix` (with ASCII umlaut expansion)."""
        variants = expand_umlaut_prefixes(prefix)
        if not variants:
            return []
        range_parts: list[str] = []
        params: list[Any] = []
        for v in variants:
            range_parts.append("(lemma_lower >= ? AND lemma_lower < ?)")
            params.extend([v, v[:-1] + chr(ord(v[-1]) + 1)])

        sql = f"""
            SELECT id AS lexeme_id, lemma, primary_gloss, sense_count
            FROM lexemes
            WHERE pos = 'adj' AND ({' OR '.join(range_parts)})
            ORDER BY length(lemma) ASC, sense_count DESC
            LIMIT ?
        """
        params.append(limit * 4)
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]

        rows.sort(
            key=lambda r: (
                0 if r["lemma"] in B1_CORE_LEMMAS else 1,
                0 if any(r["lemma"].lower() == v for v in variants) else 1,
                len(r["lemma"]),
                -int(r.get("sense_count") or 0),
            )
        )
        return rows[:limit]

    def query_german_candidates(
        self,
        prefix: str = "",
        pos_filter: str | None = None,
        gram_case: str | None = None,
        gender: str | None = None,
        number: str | None = None,
        verb_slot: str | None = None,
        auxiliary_filter: str | None = None,
        limit: int = 24,
    ) -> list[dict[str, Any]]:
        """Query candidate German surface forms satisfying grammatical constraints and optional prefix
        (supports ASCII umlaut/ß digraphs and prioritizes everyday B1 vocabulary).
        """
        variants = expand_umlaut_prefixes(prefix)
        clauses: list[str] = []
        params: list[Any] = []

        if variants:
            range_parts: list[str] = []
            for v in variants:
                range_parts.append("(sf.form_lower >= ? AND sf.form_lower < ?)")
                params.extend([v, v[:-1] + chr(ord(v[-1]) + 1)])
            clauses.append("(" + " OR ".join(range_parts) + ")")
        if pos_filter:
            clauses.append("sf.pos = ?")
            params.append(pos_filter)
        if gram_case:
            clauses.append("sf.gram_case = ?")
            params.append(gram_case)
        if gender and gender in ("Masc", "Fem", "Neut"):
            clauses.append("sf.gender = ?")
            params.append(gender)
        if number:
            clauses.append("sf.number = ?")
            params.append(number)
        if verb_slot:
            clauses.append("sf.verb_slot = ?")
            params.append(verb_slot)
        if auxiliary_filter in ("haben", "sein"):
            clauses.append("(l.auxiliary IS NULL OR l.auxiliary LIKE ?)")
            params.append(f"%{auxiliary_filter}%")

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        if variants:
            order_sql = "ORDER BY (length(sf.form) - MIN(sf.priority, 4)) ASC, sf.priority DESC, length(sf.form) ASC"
            fetch_limit = max(limit * 10, 120)
        else:
            order_sql = "ORDER BY sf.priority DESC, length(sf.form) ASC"
            fetch_limit = max(limit * 6, 80)

        sql = f"""
            SELECT sf.form, sf.pos, sf.gram_case, sf.gender, sf.number, sf.verb_slot,
                   l.id AS lexeme_id, l.lemma, l.article, l.valency, l.auxiliary, l.primary_gloss, l.sense_count
            FROM surface_forms sf
            JOIN lexemes l ON l.id = sf.lexeme_id
            {where_sql}
            {order_sql}
            LIMIT ?
        """
        params.append(fetch_limit)

        raw_rows: list[dict[str, Any]] = []
        with self._connect() as conn:
            raw_rows = [dict(r) for r in conn.execute(sql, params).fetchall()]

        # Prioritize everyday B1 core lemmas & shorter common forms before deduping
        raw_rows.sort(
            key=lambda r: (
                0 if r["lemma"] in B1_CORE_LEMMAS else 1,
                1 if r["pos"] == "propn" else 0,
                len(r["form"]) - min(int(r.get("sense_count") or 1), 4),
                -int(r.get("sense_count") or 1),
            )
        )

        out: list[dict[str, Any]] = []
        seen_forms: set[str] = set()
        for r in raw_rows:
            f_str = r["form"]
            if f_str in seen_forms:
                continue
            seen_forms.add(f_str)
            out.append(r)
            if len(out) >= limit:
                break
        return out

    def get_full_paradigm(self, word_or_lemma: str, prefer_pos: str | None = None) -> dict[str, Any]:
        """Retrieve complete Deklination / Konjugation / Artikel / Preposition tables for inspection."""
        q = word_or_lemma.strip()
        if not q:
            return {"found": False, "reference_tables": {"articles": ARTICLE_TABLES, "pronouns": PRONOUN_PARADIGMS}}

        q_low = q.lower()

        # Check if token is an article or pronoun or preposition directly
        for p_type, table in ARTICLE_TABLES.items():
            for c_key, g_map in table.items():
                if q_low in {v.lower() for v in g_map.values()}:
                    return {
                        "found": True,
                        "query": q,
                        "type": "article_table",
                        "paradigm_type": p_type,
                        "articles": ARTICLE_TABLES,
                        "pronouns": PRONOUN_PARADIGMS,
                    }

        if q_low in PREPOSITION_VALENCY:
            cases, note = PREPOSITION_VALENCY[q_low]
            return {
                "found": True,
                "query": q,
                "type": "preposition",
                "preposition": q_low,
                "governed_cases": cases,
                "usage_note_en": note,
                "all_prepositions": [
                    {"preposition": k, "cases": v[0], "note": v[1]} for k, v in PREPOSITION_VALENCY.items()
                ],
            }

        pos_pref = prefer_pos or ("noun" if q[0].isupper() else "")

        with self._connect() as conn:
            lex = conn.execute(
                """
                SELECT * FROM lexemes
                WHERE lemma = ? OR lemma_lower = ?
                ORDER BY
                    CASE WHEN ? != '' AND pos = ? THEN 0 ELSE 1 END,
                    CASE WHEN pos = 'propn' THEN 1 ELSE 0 END,
                    CASE WHEN lemma = ? THEN 0 ELSE 1 END,
                    sense_count DESC
                LIMIT 1
                """,
                (q, q_low, pos_pref, pos_pref, q),
            ).fetchone()

            if not lex:
                sf = conn.execute(
                    """
                    SELECT l.* FROM surface_forms s
                    JOIN lexemes l ON l.id = s.lexeme_id
                    WHERE s.form_lower = ?
                    ORDER BY s.priority DESC
                    LIMIT 1
                    """,
                    (q_low,),
                ).fetchone()
                lex = sf

            if not lex:
                # Fallback via DEMorphy lemmatizer
                morphs = self.analyze_morphology(q)
                for m in morphs:
                    cand = conn.execute(
                        "SELECT * FROM lexemes WHERE lemma_lower = ? ORDER BY sense_count DESC LIMIT 1",
                        (m["lemma"].lower(),),
                    ).fetchone()
                    if cand:
                        lex = cand
                        break

            if not lex:
                return {
                    "found": False,
                    "query": q,
                    "demorphy": self.analyze_morphology(q),
                    "articles": ARTICLE_TABLES["definite"],
                }

            lid = int(lex["id"])
            senses = [
                dict(r)
                for r in conn.execute(
                    "SELECT headword_en, gloss_en, grammar_note FROM senses WHERE lexeme_id = ? ORDER BY sense_idx ASC",
                    (lid,),
                ).fetchall()
            ]
            payload: dict[str, Any] = {
                "found": True,
                "query": q,
                "type": lex["pos"],
                "lexeme": dict(lex),
                "senses": senses,
                "demorphy": self.analyze_morphology(q),
            }

            if lex["pos"] == "noun":
                np = conn.execute("SELECT * FROM noun_paradigms WHERE lexeme_id = ?", (lid,)).fetchone()
                if np:
                    np_dict = dict(np)
                    g = np_dict["gender"]
                    def_sg = {c: f"{ARTICLE_TABLES['definite'][c][g]} {np_dict[c.lower() + '_sg']}" for c in ("Nom", "Acc", "Dat", "Gen")}
                    def_pl = {
                        c: (
                            f"{ARTICLE_TABLES['definite'][c]['Plur']} {np_dict[c.lower() + '_pl']}"
                            if np_dict[c.lower() + "_pl"] != "—"
                            else "—"
                        )
                        for c in ("Nom", "Acc", "Dat", "Gen")
                    }
                    payload["noun_paradigm"] = np_dict
                    payload["noun_with_definite_article"] = {"singular": def_sg, "plural": def_pl}
            elif lex["pos"] == "verb":
                vp = conn.execute("SELECT * FROM verb_paradigms WHERE lexeme_id = ?", (lid,)).fetchone()
                if vp:
                    vp_dict = dict(vp)
                    payload["verb_paradigm"] = vp_dict
                    payload["analytic_tenses"] = build_analytic_verb_tenses(vp_dict)
            elif lex["pos"] == "adj":
                ap = conn.execute("SELECT * FROM adjective_paradigms WHERE lexeme_id = ?", (lid,)).fetchone()
                if ap:
                    payload["adjective_paradigm"] = dict(ap)
                payload["adjective_declensions"] = {
                    "weak_after_der": decline_adjective_stem(lex["lemma"], "weak"),
                    "mixed_after_ein": decline_adjective_stem(lex["lemma"], "mixed"),
                    "strong_no_article": decline_adjective_stem(lex["lemma"], "strong"),
                }

            return payload
