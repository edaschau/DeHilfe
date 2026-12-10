#!/usr/bin/env python3
"""Compile data/lexicon.db from Kaikki/Wiktionary German JSONL (CC-BY-SA 4.0) + deterministic paradigms.

Creates a commercial-friendly, FTS5-indexed SQLite database storing:
  - lexemes & English senses (with headword extraction + FTS5 full-text search)
  - noun_paradigms (Nom/Acc/Dat/Gen x Sg/Pl, gender, weak n-Deklination, diminutives)
  - verb_paradigms (Präsens, Präteritum, Partizip I/II, auxiliary haben/sein, Konjunktiv I/II, Imperativ, Valenz)
  - adjective_paradigms (Positiv, Komparativ, Superlativ)
  - article_declensions, pronoun_declensions, preposition_valency
  - surface_forms (indexed inflected word lookup & prefix completion)
"""

from __future__ import annotations

import gzip
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dehilfe.services.paradigms import (  # noqa: E402
    ARTICLE_TABLES,
    COPULA_VERBS,
    DATIVE_VERBS,
    DITRANSITIVE_VERBS,
    GENDER_ARTICLES,
    GENITIVE_VERBS,
    PREPOSITION_VALENCY,
    PRONOUN_PARADIGMS,
)

KAIKKI_URL = "https://kaikki.org/dictionary/German/kaikki.org-dictionary-German.jsonl"

POS_MAP = {
    "noun": "noun",
    "name": "propn",
    "verb": "verb",
    "adj": "adj",
    "adv": "adv",
    "prep": "prep",
    "postp": "prep",
    "pron": "pron",
    "article": "det",
    "det": "det",
    "conj": "conj",
    "num": "num",
    "intj": "intj",
    "particle": "part",
}

CLEAN_PARENS_RE = re.compile(r"\([^)]*\)")
NON_WORD_RE = re.compile(r"[^a-zA-Z0-9äöüÄÖÜß\s'-]+")


def download_kaikki(cache_path: Path) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.is_file() and cache_path.stat().st_size > 20_000_000:
        print(f"[build_lexicon] Using cached Kaikki dump: {cache_path} ({cache_path.stat().st_size // (1024*1024)} MB)")
        return cache_path

    tmp_path = cache_path.with_suffix(".part")
    print(f"[build_lexicon] Downloading {KAIKKI_URL} ...")
    with httpx.stream("GET", KAIKKI_URL, timeout=120.0, follow_redirects=True) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length") or 0)
        downloaded = 0
        with tmp_path.open("wb") as out:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                out.write(chunk)
                downloaded += len(chunk)
                if total and downloaded % (10 * 1024 * 1024) < 262144:
                    pct = downloaded * 100.0 / total
                    print(f"  downloaded {downloaded // (1024*1024)} MB / {total // (1024*1024)} MB ({pct:.0f}%)")
    tmp_path.replace(cache_path)
    print(f"[build_lexicon] Download complete: {cache_path}")
    return cache_path


def iter_jsonl(path: Path):
    with path.open("rb") as fh:
        magic = fh.read(2)
    opener = gzip.open if magic == b"\x1f\x8b" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = line.strip()
            if line:
                yield json.loads(line)


def extract_english_headwords(gloss: str, pos: str) -> str:
    cleaned = CLEAN_PARENS_RE.sub(" ", gloss)
    parts = re.split(r"[;,/]", cleaned)
    heads: list[str] = []
    for raw in parts[:4]:
        item = raw.strip()
        if pos == "verb" and item.lower().startswith("to "):
            item = item[3:].strip()
        for prefix in ("a ", "an ", "the "):
            if item.lower().startswith(prefix):
                item = item[len(prefix):].strip()
        item = NON_WORD_RE.sub(" ", item).strip()
        if item and len(item) <= 40 and item.lower() not in [h.lower() for h in heads]:
            heads.append(item)
    return ", ".join(heads[:3]) if heads else gloss[:45]


def infer_gender(entry: dict[str, Any]) -> str | None:
    tag_pool: list[str] = []
    for s in entry.get("senses", []):
        tag_pool.extend(s.get("tags") or [])
    for ht in entry.get("head_templates", []):
        exp = ht.get("expansion", "")
        if " m (" in exp or exp.endswith(" m"):
            return "Masc"
        if " f (" in exp or exp.endswith(" f"):
            return "Fem"
        if " n (" in exp or exp.endswith(" n"):
            return "Neut"
    for t in tag_pool:
        if t == "masculine":
            return "Masc"
        if t == "feminine":
            return "Fem"
        if t == "neuter":
            return "Neut"
    return None


def compute_dative_plural(nom_pl: str) -> str:
    if not nom_pl or nom_pl == "—":
        return "—"
    if nom_pl.endswith(("n", "s")):
        return nom_pl
    return nom_pl + "n"


def extract_noun_paradigm(word: str, gender: str | None, entry: dict[str, Any]) -> dict[str, Any]:
    forms = entry.get("forms") or []
    sense_tags = {t for s in entry.get("senses", []) for t in (s.get("tags") or [])}
    form_table_tags = {t for f in forms for t in (f.get("tags") or []) if f.get("tags") and "table-tags" in f.get("tags", [])}

    is_weak = ("weak" in sense_tags or "weak" in form_table_tags) and gender == "Masc"
    decl_class = "weak" if is_weak else ("mixed" if "mixed" in sense_tags else "strong")

    slots: dict[tuple[str, str], str] = {}
    top_gen: str | None = None
    top_pl: str | None = None
    diminutive: str | None = None

    for f in forms:
        val = (f.get("form") or "").strip()
        if not val or val in ("-", "—", "strong", "weak", "mixed", "de-ndecl"):
            continue
        tags = set(f.get("tags") or [])
        if "table-tags" in tags or "inflection-template" in tags or "class" in tags:
            continue
        if "diminutive" in tags and not diminutive and "rare" not in tags and "archaic" not in tags:
            diminutive = val
            continue
        if tags == {"genitive"} and not top_gen:
            top_gen = val
        if tags == {"plural"} and not top_pl:
            top_pl = val

        num = "sg" if "singular" in tags else ("pl" if "plural" in tags else "")
        if not num:
            continue
        for c_tag, c_code in (("nominative", "nom"), ("accusative", "acc"), ("dative", "dat"), ("genitive", "gen")):
            if c_tag in tags and (c_code, num) not in slots:
                # Strip any leading article if Wiktionary included one
                parts = val.split()
                clean_val = parts[-1] if len(parts) > 1 and parts[0].lower() in {"der", "die", "das", "den", "dem", "des", "ein", "eine"} else val
                slots[(c_code, num)] = clean_val

    nom_sg = slots.get(("nom", "sg"), word)
    if is_weak:
        en_form = word + ("n" if word.endswith("e") else "en")
        acc_sg = slots.get(("acc", "sg"), en_form)
        dat_sg = slots.get(("dat", "sg"), en_form)
        gen_sg = slots.get(("gen", "sg"), top_gen or en_form)
    else:
        acc_sg = slots.get(("acc", "sg"), word)
        dat_sg = slots.get(("dat", "sg"), word)
        if ("gen", "sg") in slots:
            gen_sg = slots[("gen", "sg")]
        elif top_gen:
            gen_sg = top_gen
        elif gender in ("Masc", "Neut"):
            gen_sg = word + ("es" if word.endswith(("s", "ß", "x", "z")) else "s")
        else:
            gen_sg = word

    nom_pl = slots.get(("nom", "pl"), top_pl or "—")
    acc_pl = slots.get(("acc", "pl"), nom_pl)
    gen_pl = slots.get(("gen", "pl"), nom_pl)
    dat_pl = slots.get(("dat", "pl"), compute_dative_plural(nom_pl))

    return {
        "gender": gender or "Masc",
        "declension_class": decl_class,
        "nom_sg": nom_sg,
        "acc_sg": acc_sg,
        "dat_sg": dat_sg,
        "gen_sg": gen_sg,
        "nom_pl": nom_pl,
        "acc_pl": acc_pl,
        "dat_pl": dat_pl,
        "gen_pl": gen_pl,
        "diminutive": diminutive,
    }


def infer_verb_valency(word: str, entry: dict[str, Any]) -> str:
    if word in COPULA_VERBS:
        return "Nom"
    if word in DITRANSITIVE_VERBS:
        return "Dat+Acc"
    if word in DATIVE_VERBS:
        return "Dat"
    if word in GENITIVE_VERBS:
        return "Gen"

    tags: set[str] = set()
    raw_tags: set[str] = set()
    for s in entry.get("senses", []):
        tags.update(s.get("tags") or [])
        raw_tags.update(t.lower() for t in (s.get("raw_tags") or []))

    if "ditransitive" in tags:
        return "Dat+Acc"
    if "with-dative" in tags or "dative" in raw_tags or "takes the dative" in raw_tags:
        return "Dat"
    if "with-genitive" in tags or "genitive" in raw_tags:
        return "Gen"
    if "intransitive" in tags and "transitive" not in tags:
        return "Intrans"
    return "Acc"


def extract_verb_paradigm(word: str, valency: str, entry: dict[str, Any]) -> dict[str, Any]:
    forms = entry.get("forms") or []
    aux_list: list[str] = []
    partizip_i = ""
    partizip_ii = ""

    pres: dict[str, str] = {}
    past: dict[str, str] = {}
    konj1_3sg = ""
    konj2_1sg = ""
    konj2_3sg = ""
    imp_2sg = ""
    imp_2pl = ""

    person_map = {
        ("first-person", "singular"): "1sg",
        ("second-person", "singular"): "2sg",
        ("third-person", "singular"): "3sg",
        ("first-person", "plural"): "1pl",
        ("second-person", "plural"): "2pl",
        ("third-person", "plural"): "3pl",
    }

    for f in forms:
        val = (f.get("form") or "").strip()
        if not val or val in ("-", "—", "de-conj", "strong", "weak", "irregular"):
            continue
        tags = set(f.get("tags") or [])
        if "table-tags" in tags or "inflection-template" in tags or "class" in tags:
            continue
        if "multiword-construction" in tags or " subordinate-clause" in val:
            continue

        if "auxiliary" in tags and val in ("haben", "sein") and val not in aux_list:
            aux_list.append(val)
            continue
        if "participle" in tags and "present" in tags and not partizip_i:
            partizip_i = val
            continue
        if "participle" in tags and "past" in tags and not partizip_ii and " " not in val:
            partizip_ii = val
            continue
        if "imperative" in tags and "singular" in tags and not imp_2sg:
            imp_2sg = val
            continue
        if "imperative" in tags and "plural" in tags and not imp_2pl:
            imp_2pl = val
            continue

        # Subjunctive
        if ("subjunctive-i" in tags) and "third-person" in tags and "singular" in tags and not konj1_3sg:
            konj1_3sg = val
        if ("subjunctive-ii" in tags or ("past" in tags and "subjunctive" in tags)):
            if "first-person" in tags and "singular" in tags and not konj2_1sg:
                konj2_1sg = val
            elif "third-person" in tags and "singular" in tags and not konj2_3sg:
                konj2_3sg = val
            elif tags == {"past", "subjunctive"} and not konj2_3sg:
                konj2_3sg = val

        # Indicative Present & Past
        if "subjunctive" in tags or "subjunctive-i" in tags or "subjunctive-ii" in tags or "subordinate-clause" in tags:
            continue

        if tags == {"past"} and "3sg" not in past:
            past["3sg"] = val
            past.setdefault("1sg", val)
        if tags == {"present", "singular", "third-person"} and "3sg" not in pres:
            pres["3sg"] = val

        for (p_tag, n_tag), slot_key in person_map.items():
            if p_tag in tags and n_tag in tags:
                if "present" in tags and slot_key not in pres:
                    pres[slot_key] = val
                elif "past" in tags and slot_key not in past:
                    past[slot_key] = val

    # Regular stem fallbacks if Wiktionary entry only gave head principal parts
    stem = word[:-2] if word.endswith("en") else (word[:-1] if word.endswith("n") else word)
    pres.setdefault("1sg", stem + "e")
    pres.setdefault("2sg", stem + ("est" if stem.endswith(("d", "t")) else "st"))
    pres.setdefault("3sg", stem + ("et" if stem.endswith(("d", "t")) else "t"))
    pres.setdefault("1pl", word)
    pres.setdefault("2pl", stem + ("et" if stem.endswith(("d", "t")) else "t"))
    pres.setdefault("3pl", word)

    base_past = past.get("3sg") or (stem + ("ete" if stem.endswith(("d", "t")) else "te"))
    past.setdefault("1sg", base_past)
    past.setdefault("3sg", base_past)
    past.setdefault("2sg", base_past + ("st" if base_past.endswith("e") else "est"))
    past.setdefault("1pl", base_past + ("n" if base_past.endswith("e") else "en"))
    past.setdefault("2pl", base_past + ("t" if base_past.endswith("e") else "et"))
    past.setdefault("3pl", past["1pl"])

    if not partizip_i:
        partizip_i = word + "d"
    if not partizip_ii:
        if word.endswith("ieren") or word.startswith(("be", "emp", "ent", "er", "ge", "miss", "ver", "zer")):
            partizip_ii = stem + "t"
        else:
            partizip_ii = "ge" + stem + ("et" if stem.endswith(("d", "t")) else "t")

    auxiliary = "/".join(aux_list) if aux_list else "haben"
    separable = 1 if ("ge" in partizip_ii[2:] or " " in pres.get("1sg", "")) else 0

    return {
        "infinitive": word,
        "partizip_i": partizip_i,
        "partizip_ii": partizip_ii,
        "auxiliary": auxiliary,
        "valency": valency,
        "separable": separable,
        "pres_1sg": pres["1sg"],
        "pres_2sg": pres["2sg"],
        "pres_3sg": pres["3sg"],
        "pres_1pl": pres["1pl"],
        "pres_2pl": pres["2pl"],
        "pres_3pl": pres["3pl"],
        "past_1sg": past["1sg"],
        "past_2sg": past["2sg"],
        "past_3sg": past["3sg"],
        "past_1pl": past["1pl"],
        "past_2pl": past["2pl"],
        "past_3pl": past["3pl"],
        "konj1_3sg": konj1_3sg or (stem + "e"),
        "konj2_1sg": konj2_1sg or konj2_3sg or past["1sg"],
        "konj2_3sg": konj2_3sg or konj2_1sg or past["3sg"],
        "imp_2sg": imp_2sg or stem,
        "imp_2pl": imp_2pl or pres["2pl"],
    }


def extract_adj_paradigm(word: str, entry: dict[str, Any]) -> dict[str, str]:
    comp = ""
    sup = ""
    for f in entry.get("forms") or []:
        val = (f.get("form") or "").strip()
        tags = set(f.get("tags") or [])
        if "comparative" in tags and not comp and len(tags) <= 2:
            comp = val
        if "superlative" in tags and not sup:
            sup = val
    return {
        "positive": word,
        "comparative": comp or (word + "er"),
        "superlative": sup or f"am {word}sten",
    }


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;

        DROP TABLE IF EXISTS lexemes;
        DROP TABLE IF EXISTS senses;
        DROP TABLE IF EXISTS senses_fts;
        DROP TABLE IF EXISTS noun_paradigms;
        DROP TABLE IF EXISTS verb_paradigms;
        DROP TABLE IF EXISTS adjective_paradigms;
        DROP TABLE IF EXISTS article_declensions;
        DROP TABLE IF EXISTS pronoun_declensions;
        DROP TABLE IF EXISTS preposition_valency;
        DROP TABLE IF EXISTS surface_forms;

        CREATE TABLE lexemes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lemma TEXT NOT NULL,
            lemma_lower TEXT NOT NULL,
            pos TEXT NOT NULL,
            gender TEXT,
            article TEXT,
            valency TEXT,
            auxiliary TEXT,
            separable INTEGER DEFAULT 0,
            sense_count INTEGER DEFAULT 1,
            primary_gloss TEXT NOT NULL,
            UNIQUE(lemma, pos)
        );

        CREATE TABLE senses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lexeme_id INTEGER NOT NULL REFERENCES lexemes(id),
            sense_idx INTEGER NOT NULL,
            headword_en TEXT NOT NULL,
            gloss_en TEXT NOT NULL,
            grammar_note TEXT
        );

        CREATE VIRTUAL TABLE senses_fts USING fts5(
            headword_en,
            gloss_en,
            lemma,
            pos UNINDEXED,
            lexeme_id UNINDEXED,
            tokenize='porter unicode61'
        );

        CREATE TABLE noun_paradigms (
            lexeme_id INTEGER PRIMARY KEY REFERENCES lexemes(id),
            gender TEXT NOT NULL,
            declension_class TEXT NOT NULL,
            nom_sg TEXT NOT NULL,
            acc_sg TEXT NOT NULL,
            dat_sg TEXT NOT NULL,
            gen_sg TEXT NOT NULL,
            nom_pl TEXT NOT NULL,
            acc_pl TEXT NOT NULL,
            dat_pl TEXT NOT NULL,
            gen_pl TEXT NOT NULL,
            diminutive TEXT
        );

        CREATE TABLE verb_paradigms (
            lexeme_id INTEGER PRIMARY KEY REFERENCES lexemes(id),
            infinitive TEXT NOT NULL,
            partizip_i TEXT,
            partizip_ii TEXT,
            auxiliary TEXT,
            valency TEXT,
            pres_1sg TEXT,
            pres_2sg TEXT,
            pres_3sg TEXT,
            pres_1pl TEXT,
            pres_2pl TEXT,
            pres_3pl TEXT,
            past_1sg TEXT,
            past_2sg TEXT,
            past_3sg TEXT,
            past_1pl TEXT,
            past_2pl TEXT,
            past_3pl TEXT,
            konj1_3sg TEXT,
            konj2_1sg TEXT,
            konj2_3sg TEXT,
            imp_2sg TEXT,
            imp_2pl TEXT
        );

        CREATE TABLE adjective_paradigms (
            lexeme_id INTEGER PRIMARY KEY REFERENCES lexemes(id),
            positive TEXT NOT NULL,
            comparative TEXT,
            superlative TEXT
        );

        CREATE TABLE article_declensions (
            paradigm_type TEXT NOT NULL,
            gram_case TEXT NOT NULL,
            gender_num TEXT NOT NULL,
            form TEXT NOT NULL,
            PRIMARY KEY (paradigm_type, gram_case, gender_num)
        );

        CREATE TABLE pronoun_declensions (
            person TEXT PRIMARY KEY,
            en_gloss TEXT NOT NULL,
            nom TEXT NOT NULL,
            acc TEXT NOT NULL,
            dat TEXT NOT NULL,
            gen TEXT NOT NULL
        );

        CREATE TABLE preposition_valency (
            preposition TEXT PRIMARY KEY,
            governed_cases TEXT NOT NULL,
            usage_note_en TEXT NOT NULL
        );

        CREATE TABLE surface_forms (
            form_lower TEXT NOT NULL,
            form TEXT NOT NULL,
            lexeme_id INTEGER NOT NULL REFERENCES lexemes(id),
            pos TEXT NOT NULL,
            gram_case TEXT,
            gender TEXT,
            number TEXT,
            verb_slot TEXT,
            priority INTEGER DEFAULT 1
        );
        """
    )


def populate_reference_tables(conn: sqlite3.Connection) -> None:
    for p_type, case_map in ARTICLE_TABLES.items():
        for g_case, g_map in case_map.items():
            for g_num, form in g_map.items():
                conn.execute(
                    "INSERT INTO article_declensions VALUES (?, ?, ?, ?)",
                    (p_type, g_case, g_num, form),
                )
    for row in PRONOUN_PARADIGMS:
        conn.execute(
            "INSERT INTO pronoun_declensions VALUES (?, ?, ?, ?, ?, ?)",
            (row["person"], row["en"], row["Nom"], row["Acc"], row["Dat"], row["Gen"]),
        )
    for prep, (cases, note) in PREPOSITION_VALENCY.items():
        conn.execute(
            "INSERT INTO preposition_valency VALUES (?, ?, ?)",
            (prep, cases, note),
        )


def build_database(jsonl_path: Path, db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = db_path.with_suffix(".tmp.db")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(str(tmp_db))
    init_schema(conn)
    populate_reference_tables(conn)

    # First pass: aggregate homographs cleanly by (word, mapped_pos)
    aggregated: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in iter_jsonl(jsonl_path):
        if entry.get("lang_code") != "de":
            continue
        raw_pos = entry.get("pos", "")
        pos = POS_MAP.get(raw_pos)
        word = (entry.get("word") or "").strip()
        if not pos or not word or len(word) > 55 or " " in word:
            continue
        # Skip non-alphabetic fragments / affixes
        if word.startswith("-") or word.endswith("-"):
            continue

        valid_senses: list[tuple[str, list[str]]] = []
        for s in entry.get("senses") or []:
            stags = set(s.get("tags") or [])
            if "form-of" in stags or "alt-of" in stags or "misspelling" in stags or "obsolete" in stags:
                continue
            glosses = s.get("glosses") or []
            if not glosses:
                continue
            g_text = glosses[0].strip()
            if g_text and not g_text.lower().startswith(("inflection of ", "plural of ", "genitive of ", "past participle of ")):
                valid_senses.append((g_text, sorted(stags)))

        if not valid_senses:
            continue

        key = (word, pos)
        if key not in aggregated:
            aggregated[key] = {
                "entry": entry,
                "senses": valid_senses,
            }
        else:
            existing_glosses = {g for g, _ in aggregated[key]["senses"]}
            for g, st in valid_senses:
                if g not in existing_glosses and len(aggregated[key]["senses"]) < 10:
                    aggregated[key]["senses"].append((g, st))
                    existing_glosses.add(g)
            # Prefer entry that has richer inflection forms
            if len(entry.get("forms") or []) > len(aggregated[key]["entry"].get("forms") or []):
                aggregated[key]["entry"] = entry

    print(f"[build_lexicon] Aggregated {len(aggregated):,} clean German lemmas. Writing SQLite tables...")

    # Sort by sense richness & shorter canonical lemmas first so common words get highest priority
    sorted_items = sorted(
        aggregated.items(),
        key=lambda kv: (-len(kv[1]["senses"]), len(kv[0][0]), kv[0][0]),
    )

    surface_batch: list[tuple[Any, ...]] = []
    fts_batch: list[tuple[Any, ...]] = []

    for rank_idx, ((word, pos), bundle) in enumerate(sorted_items):
        entry = bundle["entry"]
        senses_list = bundle["senses"][:6]
        sense_count = len(bundle["senses"])
        primary_gloss = senses_list[0][0]

        gender: str | None = None
        article: str | None = None
        valency: str | None = None
        auxiliary: str | None = None
        separable = 0

        noun_p: dict[str, Any] | None = None
        verb_p: dict[str, Any] | None = None
        adj_p: dict[str, str] | None = None

        if pos in ("noun", "propn"):
            gender = infer_gender(entry)
            article = GENDER_ARTICLES.get(gender or "", None)
            if pos == "noun":
                noun_p = extract_noun_paradigm(word, gender, entry)
                gender = noun_p["gender"]
                article = GENDER_ARTICLES.get(gender, "der")
        elif pos == "verb":
            valency = infer_verb_valency(word, entry)
            verb_p = extract_verb_paradigm(word, valency, entry)
            auxiliary = verb_p["auxiliary"]
            separable = verb_p["separable"]
        elif pos == "adj":
            adj_p = extract_adj_paradigm(word, entry)
        elif pos == "prep":
            if word.lower() in PREPOSITION_VALENCY:
                valency = PREPOSITION_VALENCY[word.lower()][0]

        cur = conn.execute(
            """
            INSERT INTO lexemes
                (lemma, lemma_lower, pos, gender, article, valency, auxiliary, separable, sense_count, primary_gloss)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (word, word.lower(), pos, gender, article, valency, auxiliary, separable, sense_count, primary_gloss),
        )
        lex_id = int(cur.lastrowid)

        for s_idx, (gloss_en, stags) in enumerate(senses_list):
            head_en = extract_english_headwords(gloss_en, pos)
            note = ", ".join(t for t in stags if t in {"transitive", "intransitive", "ditransitive", "reflexive", "colloquial", "formal"})
            conn.execute(
                "INSERT INTO senses (lexeme_id, sense_idx, headword_en, gloss_en, grammar_note) VALUES (?, ?, ?, ?, ?)",
                (lex_id, s_idx, head_en, gloss_en, note or None),
            )
            fts_batch.append((head_en, gloss_en, word, pos, lex_id))

        if noun_p is not None:
            conn.execute(
                """
                INSERT INTO noun_paradigms VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lex_id,
                    noun_p["gender"],
                    noun_p["declension_class"],
                    noun_p["nom_sg"],
                    noun_p["acc_sg"],
                    noun_p["dat_sg"],
                    noun_p["gen_sg"],
                    noun_p["nom_pl"],
                    noun_p["acc_pl"],
                    noun_p["dat_pl"],
                    noun_p["gen_pl"],
                    noun_p["diminutive"],
                ),
            )
            # Index surface forms for top 40,000 lemmas to keep prefix completion instant and compact
            if rank_idx < 40_000:
                prio = sense_count
                for c_code, c_name in (("nom", "Nom"), ("acc", "Acc"), ("dat", "Dat"), ("gen", "Gen")):
                    sg_f = noun_p[f"{c_code}_sg"]
                    if sg_f and sg_f != "—":
                        surface_batch.append((sg_f.lower(), sg_f, lex_id, "noun", c_name, noun_p["gender"], "Sing", None, prio))
                    pl_f = noun_p[f"{c_code}_pl"]
                    if pl_f and pl_f != "—":
                        surface_batch.append((pl_f.lower(), pl_f, lex_id, "noun", c_name, noun_p["gender"], "Plur", None, prio))

        elif verb_p is not None:
            conn.execute(
                """
                INSERT INTO verb_paradigms VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?
                )
                """,
                (
                    lex_id,
                    verb_p["infinitive"],
                    verb_p["partizip_i"],
                    verb_p["partizip_ii"],
                    verb_p["auxiliary"],
                    verb_p["valency"],
                    verb_p["pres_1sg"],
                    verb_p["pres_2sg"],
                    verb_p["pres_3sg"],
                    verb_p["pres_1pl"],
                    verb_p["pres_2pl"],
                    verb_p["pres_3pl"],
                    verb_p["past_1sg"],
                    verb_p["past_2sg"],
                    verb_p["past_3sg"],
                    verb_p["past_1pl"],
                    verb_p["past_2pl"],
                    verb_p["past_3pl"],
                    verb_p["konj1_3sg"],
                    verb_p["konj2_1sg"],
                    verb_p["konj2_3sg"],
                    verb_p["imp_2sg"],
                    verb_p["imp_2pl"],
                ),
            )
            if rank_idx < 35_000:
                prio = sense_count
                v_forms = [
                    (verb_p["infinitive"], "inf"),
                    (verb_p["partizip_ii"], "pp2"),
                    (verb_p["pres_1sg"], "pres_1sg"),
                    (verb_p["pres_2sg"], "pres_2sg"),
                    (verb_p["pres_3sg"], "pres_3sg"),
                    (verb_p["pres_1pl"], "pres_1pl"),
                    (verb_p["pres_2pl"], "pres_2pl"),
                    (verb_p["pres_3pl"], "pres_3pl"),
                    (verb_p["past_1sg"], "past_1sg"),
                    (verb_p["past_3sg"], "past_3sg"),
                    (verb_p["past_1pl"], "past_1pl"),
                ]
                for vf, vslot in v_forms:
                    if vf and " " not in vf:
                        surface_batch.append((vf.lower(), vf, lex_id, "verb", None, None, None, vslot, prio))

        elif adj_p is not None:
            conn.execute(
                "INSERT INTO adjective_paradigms VALUES (?, ?, ?, ?)",
                (lex_id, adj_p["positive"], adj_p["comparative"], adj_p["superlative"]),
            )
            if rank_idx < 30_000:
                surface_batch.append((word.lower(), word, lex_id, "adj", None, None, None, None, sense_count))
        else:
            if rank_idx < 30_000:
                surface_batch.append((word.lower(), word, lex_id, pos, valency, gender, None, None, sense_count))

    conn.executemany(
        "INSERT INTO senses_fts (headword_en, gloss_en, lemma, pos, lexeme_id) VALUES (?, ?, ?, ?, ?)",
        fts_batch,
    )
    conn.executemany(
        """
        INSERT INTO surface_forms
            (form_lower, form, lexeme_id, pos, gram_case, gender, number, verb_slot, priority)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        surface_batch,
    )

    print("[build_lexicon] Creating indexes and optimizing SQLite file...")
    conn.executescript(
        """
        CREATE INDEX idx_lexemes_lower ON lexemes(lemma_lower);
        CREATE INDEX idx_lexemes_pos_sense ON lexemes(pos, sense_count DESC);
        CREATE INDEX idx_senses_lexeme ON senses(lexeme_id);
        CREATE INDEX idx_senses_head_lower ON senses(lower(headword_en));
        CREATE INDEX idx_surface_prefix ON surface_forms(form_lower, priority DESC);
        CREATE INDEX idx_surface_case ON surface_forms(pos, gram_case, gender, number, priority DESC);
        CREATE INDEX idx_surface_verbslot ON surface_forms(pos, verb_slot, priority DESC);
        INSERT INTO senses_fts(senses_fts) VALUES('optimize');
        PRAGMA journal_mode = DELETE;
        VACUUM;
        """
    )
    conn.commit()
    conn.close()

    tmp_db.replace(db_path)
    size_mb = db_path.stat().st_size / (1024 * 1024)
    print(f"[build_lexicon] Built {db_path} ({size_mb:.1f} MB) successfully!")


def main() -> None:
    cache_jsonl = REPO_ROOT / ".cache" / "kaikki.org-dictionary-German.jsonl"
    out_db = REPO_ROOT / "data" / "lexicon.db"
    download_kaikki(cache_jsonl)
    build_database(cache_jsonl, out_db)


if __name__ == "__main__":
    main()
