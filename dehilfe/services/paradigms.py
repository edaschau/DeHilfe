"""Deterministic German grammar tables: articles, pronouns, prepositions, contractions,
adjective declension (strong/weak/mixed), and verb valency governance.
"""

from __future__ import annotations

from typing import Any

CASES = ("Nom", "Acc", "Dat", "Gen")
GENDERS_AND_PLUR = ("Masc", "Fem", "Neut", "Plur")

CASE_LABELS_DE = {
    "Nom": "Nominativ",
    "Acc": "Akkusativ",
    "Dat": "Dativ",
    "Gen": "Genitiv",
}

GENDER_ARTICLES = {
    "Masc": "der",
    "Fem": "die",
    "Neut": "das",
}

# Full German Determiner / Article Declension Tables
ARTICLE_TABLES: dict[str, dict[str, dict[str, str]]] = {
    "definite": {
        "Nom": {"Masc": "der", "Fem": "die", "Neut": "das", "Plur": "die"},
        "Acc": {"Masc": "den", "Fem": "die", "Neut": "das", "Plur": "die"},
        "Dat": {"Masc": "dem", "Fem": "der", "Neut": "dem", "Plur": "den"},
        "Gen": {"Masc": "des", "Fem": "der", "Neut": "des", "Plur": "der"},
    },
    "indefinite": {
        "Nom": {"Masc": "ein", "Fem": "eine", "Neut": "ein", "Plur": "—"},
        "Acc": {"Masc": "einen", "Fem": "eine", "Neut": "ein", "Plur": "—"},
        "Dat": {"Masc": "einem", "Fem": "einer", "Neut": "einem", "Plur": "—"},
        "Gen": {"Masc": "eines", "Fem": "einer", "Neut": "eines", "Plur": "—"},
    },
    "negative": {
        "Nom": {"Masc": "kein", "Fem": "keine", "Neut": "kein", "Plur": "keine"},
        "Acc": {"Masc": "keinen", "Fem": "keine", "Neut": "kein", "Plur": "keine"},
        "Dat": {"Masc": "keinem", "Fem": "keiner", "Neut": "keinem", "Plur": "keinen"},
        "Gen": {"Masc": "keines", "Fem": "keiner", "Neut": "keines", "Plur": "keiner"},
    },
    "possessive_mein": {
        "Nom": {"Masc": "mein", "Fem": "meine", "Neut": "mein", "Plur": "meine"},
        "Acc": {"Masc": "meinen", "Fem": "meine", "Neut": "mein", "Plur": "meine"},
        "Dat": {"Masc": "meinem", "Fem": "meiner", "Neut": "meinem", "Plur": "meinen"},
        "Gen": {"Masc": "meines", "Fem": "meiner", "Neut": "meines", "Plur": "meiner"},
    },
    "possessive_dein": {
        "Nom": {"Masc": "dein", "Fem": "deine", "Neut": "dein", "Plur": "deine"},
        "Acc": {"Masc": "deinen", "Fem": "deine", "Neut": "dein", "Plur": "deine"},
        "Dat": {"Masc": "deinem", "Fem": "deiner", "Neut": "deinem", "Plur": "deinen"},
        "Gen": {"Masc": "deines", "Fem": "deiner", "Neut": "deines", "Plur": "deiner"},
    },
    "possessive_sein": {
        "Nom": {"Masc": "sein", "Fem": "seine", "Neut": "sein", "Plur": "seine"},
        "Acc": {"Masc": "seinen", "Fem": "seine", "Neut": "sein", "Plur": "seine"},
        "Dat": {"Masc": "seinem", "Fem": "seiner", "Neut": "seinem", "Plur": "seinen"},
        "Gen": {"Masc": "seines", "Fem": "seiner", "Neut": "seines", "Plur": "seiner"},
    },
    "possessive_ihr": {
        "Nom": {"Masc": "ihr", "Fem": "ihre", "Neut": "ihr", "Plur": "ihre"},
        "Acc": {"Masc": "ihren", "Fem": "ihre", "Neut": "ihr", "Plur": "ihre"},
        "Dat": {"Masc": "ihrem", "Fem": "ihrer", "Neut": "ihrem", "Plur": "ihren"},
        "Gen": {"Masc": "ihres", "Fem": "ihrer", "Neut": "ihres", "Plur": "ihrer"},
    },
    "possessive_unser": {
        "Nom": {"Masc": "unser", "Fem": "unsere", "Neut": "unser", "Plur": "unsere"},
        "Acc": {"Masc": "unseren", "Fem": "unsere", "Neut": "unser", "Plur": "unsere"},
        "Dat": {"Masc": "unserem", "Fem": "unserer", "Neut": "unserem", "Plur": "unseren"},
        "Gen": {"Masc": "unseres", "Fem": "unserer", "Neut": "unseres", "Plur": "unserer"},
    },
    "possessive_euer": {
        "Nom": {"Masc": "euer", "Fem": "eure", "Neut": "euer", "Plur": "eure"},
        "Acc": {"Masc": "euren", "Fem": "eure", "Neut": "euer", "Plur": "eure"},
        "Dat": {"Masc": "eurem", "Fem": "eurer", "Neut": "eurem", "Plur": "euren"},
        "Gen": {"Masc": "eures", "Fem": "eurer", "Neut": "eures", "Plur": "eurer"},
    },
    "demonstrative_dieser": {
        "Nom": {"Masc": "dieser", "Fem": "diese", "Neut": "dieses", "Plur": "diese"},
        "Acc": {"Masc": "diesen", "Fem": "diese", "Neut": "dieses", "Plur": "diese"},
        "Dat": {"Masc": "diesem", "Fem": "dieser", "Neut": "diesem", "Plur": "diesen"},
        "Gen": {"Masc": "dieses", "Fem": "dieser", "Neut": "dieses", "Plur": "dieser"},
    },
    "universal_jeder": {
        "Nom": {"Masc": "jeder", "Fem": "jede", "Neut": "jedes", "Plur": "alle"},
        "Acc": {"Masc": "jeden", "Fem": "jede", "Neut": "jedes", "Plur": "alle"},
        "Dat": {"Masc": "jedem", "Fem": "jeder", "Neut": "jedem", "Plur": "allen"},
        "Gen": {"Masc": "jedes", "Fem": "jeder", "Neut": "jedes", "Plur": "aller"},
    },
}

# Which determiner stems trigger weak vs mixed adjective inflection
WEAK_DET_LEMMAS = {"der", "die", "das", "dieser", "jener", "welcher", "jeder", "mancher", "solcher", "alle", "beide"}
MIXED_DET_LEMMAS = {"ein", "kein", "mein", "dein", "sein", "ihr", "unser", "euer"}

# Adjective Ending Matrices: Strong (no article), Weak (definite article), Mixed (indefinite/possessive)
ADJ_ENDINGS: dict[str, dict[str, dict[str, str]]] = {
    "strong": {
        "Nom": {"Masc": "er", "Fem": "e", "Neut": "es", "Plur": "e"},
        "Acc": {"Masc": "en", "Fem": "e", "Neut": "es", "Plur": "e"},
        "Dat": {"Masc": "em", "Fem": "er", "Neut": "em", "Plur": "en"},
        "Gen": {"Masc": "en", "Fem": "er", "Neut": "en", "Plur": "er"},
    },
    "weak": {
        "Nom": {"Masc": "e", "Fem": "e", "Neut": "e", "Plur": "en"},
        "Acc": {"Masc": "en", "Fem": "e", "Neut": "e", "Plur": "en"},
        "Dat": {"Masc": "en", "Fem": "en", "Neut": "en", "Plur": "en"},
        "Gen": {"Masc": "en", "Fem": "en", "Neut": "en", "Plur": "en"},
    },
    "mixed": {
        "Nom": {"Masc": "er", "Fem": "e", "Neut": "es", "Plur": "en"},
        "Acc": {"Masc": "en", "Fem": "e", "Neut": "es", "Plur": "en"},
        "Dat": {"Masc": "en", "Fem": "en", "Neut": "en", "Plur": "en"},
        "Gen": {"Masc": "en", "Fem": "en", "Neut": "en", "Plur": "en"},
    },
}

# Personal & Interrogative Pronoun Paradigms
PRONOUN_PARADIGMS: list[dict[str, str]] = [
    {"person": "1sg", "en": "I / me", "Nom": "ich", "Acc": "mich", "Dat": "mir", "Gen": "meiner"},
    {"person": "2sg", "en": "you (informal sg)", "Nom": "du", "Acc": "dich", "Dat": "dir", "Gen": "deiner"},
    {"person": "3sg_m", "en": "he / him", "Nom": "er", "Acc": "ihn", "Dat": "ihm", "Gen": "seiner"},
    {"person": "3sg_f", "en": "she / her", "Nom": "sie", "Acc": "sie", "Dat": "ihr", "Gen": "ihrer"},
    {"person": "3sg_n", "en": "it", "Nom": "es", "Acc": "es", "Dat": "ihm", "Gen": "seiner"},
    {"person": "1pl", "en": "we / us", "Nom": "wir", "Acc": "uns", "Dat": "uns", "Gen": "unser"},
    {"person": "2pl", "en": "you (informal pl)", "Nom": "ihr", "Acc": "euch", "Dat": "euch", "Gen": "euer"},
    {"person": "3pl", "en": "they / them", "Nom": "sie", "Acc": "sie", "Dat": "ihnen", "Gen": "ihrer"},
    {"person": "formal", "en": "you (formal)", "Nom": "Sie", "Acc": "Sie", "Dat": "Ihnen", "Gen": "Ihrer"},
    {"person": "interrogative", "en": "who / whom / whose", "Nom": "wer", "Acc": "wen", "Dat": "wem", "Gen": "wessen"},
]

# Preposition Case Governance
PREPOSITION_VALENCY: dict[str, tuple[str, str]] = {
    # Pure Dativ
    "aus": ("Dat", "from, out of (+ Dativ)"),
    "außer": ("Dat", "except for, besides (+ Dativ)"),
    "bei": ("Dat", "at, near, with (+ Dativ)"),
    "mit": ("Dat", "with, by means of (+ Dativ)"),
    "nach": ("Dat", "after, to, according to (+ Dativ)"),
    "seit": ("Dat", "since, for (+ Dativ)"),
    "von": ("Dat", "from, of, by (+ Dativ)"),
    "zu": ("Dat", "to, at (+ Dativ)"),
    "gegenüber": ("Dat", "opposite, across from (+ Dativ)"),
    "entgegen": ("Dat", "contrary to, towards (+ Dativ)"),
    "gemäß": ("Dat", "in accordance with (+ Dativ)"),
    "zufolge": ("Dat", "according to (+ Dativ)"),
    "ab": ("Dat", "starting from (+ Dativ)"),
    # Pure Akkusativ
    "bis": ("Acc", "until, up to (+ Akkusativ)"),
    "durch": ("Acc", "through, by (+ Akkusativ)"),
    "für": ("Acc", "for (+ Akkusativ)"),
    "gegen": ("Acc", "against, around (+ Akkusativ)"),
    "ohne": ("Acc", "without (+ Akkusativ)"),
    "um": ("Acc", "around, at [time] (+ Akkusativ)"),
    "wider": ("Acc", "against, contrary to (+ Akkusativ)"),
    "je": ("Acc", "per (+ Akkusativ)"),
    # Wechselpräpositionen (Two-way: Dativ location Wo? / Akkusativ direction Wohin?)
    "an": ("Dat|Acc", "at, on [vertical] — Dativ (static Wo?) / Akkusativ (motion Wohin?)"),
    "auf": ("Dat|Acc", "on [horizontal], onto — Dativ (Wo?) / Akkusativ (Wohin?)"),
    "hinter": ("Dat|Acc", "behind — Dativ (Wo?) / Akkusativ (Wohin?)"),
    "in": ("Dat|Acc", "in, into — Dativ (Wo?) / Akkusativ (Wohin?)"),
    "neben": ("Dat|Acc", "next to, beside — Dativ (Wo?) / Akkusativ (Wohin?)"),
    "über": ("Dat|Acc", "over, above, about — Dativ (Wo?) / Akkusativ (+ about / Wohin?)"),
    "unter": ("Dat|Acc", "under, among — Dativ (Wo?) / Akkusativ (Wohin?)"),
    "vor": ("Dat|Acc", "in front of, ago — Dativ (Wo?/time) / Akkusativ (Wohin?)"),
    "zwischen": ("Dat|Acc", "between — Dativ (Wo?) / Akkusativ (Wohin?)"),
    # Genitiv Prepositions
    "wegen": ("Gen", "because of (+ Genitiv; colloquial Dativ)"),
    "trotz": ("Gen", "despite, in spite of (+ Genitiv)"),
    "während": ("Gen", "during (+ Genitiv)"),
    "statt": ("Gen", "instead of (+ Genitiv)"),
    "anstatt": ("Gen", "instead of (+ Genitiv)"),
    "innerhalb": ("Gen", "inside, within (+ Genitiv)"),
    "außerhalb": ("Gen", "outside of (+ Genitiv)"),
    "oberhalb": ("Gen", "above (+ Genitiv)"),
    "unterhalb": ("Gen", "below (+ Genitiv)"),
    "diesseits": ("Gen", "on this side of (+ Genitiv)"),
    "jenseits": ("Gen", "beyond, on the other side of (+ Genitiv)"),
    "anhand": ("Gen", "on the basis of, using (+ Genitiv)"),
    "infolge": ("Gen", "as a result of (+ Genitiv)"),
    "angesichts": ("Gen", "in view of (+ Genitiv)"),
    "aufgrund": ("Gen", "due to, on the grounds of (+ Genitiv)"),
    "bezüglich": ("Gen", "regarding (+ Genitiv)"),
    "hinsichtlich": ("Gen", "with regard to (+ Genitiv)"),
    "zugunsten": ("Gen", "in favor of (+ Genitiv)"),
    "zwecks": ("Gen", "for the purpose of (+ Genitiv)"),
    "mangels": ("Gen", "for lack of (+ Genitiv)"),
    "kraft": ("Gen", "by virtue of (+ Genitiv)"),
    "laut": ("Gen", "according to (+ Genitiv/Dativ)"),
}

# German Preposition + Definite Article Contractions (crucial for resolving case & article!)
CONTRACTIONS: dict[str, dict[str, str]] = {
    "im": {"prep": "in", "art": "dem", "case": "Dat", "gender": "Masc|Neut"},
    "am": {"prep": "an", "art": "dem", "case": "Dat", "gender": "Masc|Neut"},
    "zum": {"prep": "zu", "art": "dem", "case": "Dat", "gender": "Masc|Neut"},
    "zur": {"prep": "zu", "art": "der", "case": "Dat", "gender": "Fem"},
    "vom": {"prep": "von", "art": "dem", "case": "Dat", "gender": "Masc|Neut"},
    "beim": {"prep": "bei", "art": "dem", "case": "Dat", "gender": "Masc|Neut"},
    "ins": {"prep": "in", "art": "das", "case": "Acc", "gender": "Neut"},
    "ans": {"prep": "an", "art": "das", "case": "Acc", "gender": "Neut"},
    "aufs": {"prep": "auf", "art": "das", "case": "Acc", "gender": "Neut"},
    "fürs": {"prep": "für", "art": "das", "case": "Acc", "gender": "Neut"},
    "durchs": {"prep": "durch", "art": "das", "case": "Acc", "gender": "Neut"},
    "ums": {"prep": "um", "art": "das", "case": "Acc", "gender": "Neut"},
    "übers": {"prep": "über", "art": "das", "case": "Acc", "gender": "Neut"},
    "unters": {"prep": "unter", "art": "das", "case": "Acc", "gender": "Neut"},
    "vors": {"prep": "vor", "art": "das", "case": "Acc", "gender": "Neut"},
    "hinters": {"prep": "hinter", "art": "das", "case": "Acc", "gender": "Neut"},
}

# Curated High-Precision German Verb Valency Lexicon (overrides noisy heuristics!)
# Dat = takes pure Dative object; Gen = takes Genitive object; Dat+Acc = ditransitive; Nom = copula (predicate nominative!)
COPULA_VERBS = {"sein", "werden", "bleiben", "heißen", "scheinen"}

DATIVE_VERBS = {
    "helfen", "danken", "gefallen", "gehören", "folgen", "glauben", "gratulieren",
    "passen", "passieren", "schaden", "schmecken", "vertrauen", "verzeihen",
    "weh tun", "widersprechen", "zuhören", "zustimmen", "antworten", "begegnen",
    "ähneln", "fehlen", "gelingen", "misslingen", "genügen", "gleichen", "drohen",
    "einfallen", "auffallen", "entkommen", "ausweichen", "beitreten", "dienen",
    "gehorchen", "nutzen", "nützen", "raten", "trauen", "misstrauen", "winken",
    "zuschauen", "zusehen", "beistehen", "nachgehen", "widmen",
}

GENITIVE_VERBS = {
    "gedenken", "bedürfen", "entbehren", "harren",
}

DITRANSITIVE_DAT_FIRST_VERBS = {
    "geben", "schenken", "schicken", "senden", "zeigen", "erklären", "erzählen",
    "leihen", "empfehlen", "anbieten", "versprechen", "mitteilen", "beweisen",
    "übergeben", "reichen", "servieren", "beibringen", "verbieten", "erlauben",
}

OPTIONAL_BENEFACTIVE_ACC_VERBS = {
    "kaufen", "verkaufen", "bringen", "schreiben", "wünschen",
    "stehlen", "wegnehmen", "vorlesen", "kochen", "backen", "holen", "bestellen",
}

DITRANSITIVE_VERBS = DITRANSITIVE_DAT_FIRST_VERBS | OPTIONAL_BENEFACTIVE_ACC_VERBS

MODAL_VERBS = {"können", "müssen", "wollen", "sollen", "dürfen", "mögen"}


def decline_adjective_stem(lemma: str, declension_type: str = "weak") -> dict[str, dict[str, str]]:
    """Generate full 4x4 Nom/Acc/Dat/Gen x Masc/Fem/Neut/Plur table for a German adjective."""
    stem = lemma.strip()
    if stem.endswith("e"):
        stem = stem[:-1]
    elif stem.endswith("el"):
        # e.g., dunkel -> dunkl-
        stem_alt = stem[:-2] + "l"
        stem = stem_alt
    elif stem.endswith("er") and len(stem) > 4 and stem[-3] not in "aeiouäöü":
        # e.g., teuer -> teur-, sauer -> saur-
        if stem in {"teuer", "sauer"}:
            stem = stem[:-2] + "r"

    matrix = ADJ_ENDINGS.get(declension_type, ADJ_ENDINGS["weak"])
    out: dict[str, dict[str, str]] = {}
    for case in CASES:
        out[case] = {}
        for g in GENDERS_AND_PLUR:
            if stem == "hoch":
                base = "hoh"
            else:
                base = stem
            out[case][g] = base + matrix[case][g]
    return out


def inflect_adjective(lemma: str, case: str, gender_or_plur: str, det_type: str = "definite") -> str:
    """Return single inflected German adjective surface form for given agreement slot."""
    if lemma in {"lila", "rosa", "prima", "super"}:
        return lemma
    decl_map = {"definite": "weak", "indefinite": "mixed", "none": "strong"}
    decl = decl_map.get(det_type, "weak")
    table = decline_adjective_stem(lemma, decl)
    return table.get(case, {}).get(gender_or_plur, lemma)


def build_analytic_verb_tenses(verb_row: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Construct Perfekt, Plusquamperfekt, and Futur I paradigms from auxiliary + Partizip II / Infinitiv."""
    p2 = verb_row.get("partizip_ii") or ""
    inf = verb_row.get("infinitive") or ""
    aux = (verb_row.get("auxiliary") or "haben").split("/")[0].strip()

    if aux == "sein":
        pres_aux = {"1sg": "bin", "2sg": "bist", "3sg": "ist", "1pl": "sind", "2pl": "seid", "3pl": "sind"}
        past_aux = {"1sg": "war", "2sg": "warst", "3sg": "war", "1pl": "waren", "2pl": "wart", "3pl": "waren"}
    else:
        pres_aux = {"1sg": "habe", "2sg": "hast", "3sg": "hat", "1pl": "haben", "2pl": "habt", "3pl": "haben"}
        past_aux = {"1sg": "hatte", "2sg": "hattest", "3sg": "hatte", "1pl": "hatten", "2pl": "hattet", "3pl": "hatten"}

    fut_aux = {"1sg": "werde", "2sg": "wirst", "3sg": "wird", "1pl": "werden", "2pl": "werdet", "3pl": "werden"}

    perfekt = {k: f"{v} {p2}".strip() for k, v in pres_aux.items()} if p2 else {}
    plusquam = {k: f"{v} {p2}".strip() for k, v in past_aux.items()} if p2 else {}
    futur1 = {k: f"{v} {inf}".strip() for k, v in fut_aux.items()} if inf else {}
    return {
        "perfekt": perfekt,
        "plusquamperfekt": plusquam,
        "futur_i": futur1,
    }


DETERMINER_EN_LABELS: dict[str, str] = {
    "definite": "the",
    "indefinite": "a / an",
    "negative": "no / not a",
    "possessive_mein": "my",
    "possessive_dein": "your (sg)",
    "possessive_sein": "his / its",
    "possessive_ihr": "her / their",
    "possessive_unser": "our",
    "possessive_euer": "your (pl)",
    "demonstrative_dieser": "this / these",
    "universal_jeder": "every / all",
}


def identify_determiner_family(surface_word: str) -> tuple[str, str] | None:
    """Return (table_name, det_declension_kind) for any German article/possessive/demonstrative form."""
    low = surface_word.strip().lower()
    if not low:
        return None
    for table_name, case_map in ARTICLE_TABLES.items():
        det_kind = "definite" if table_name in ("definite", "demonstrative_dieser", "universal_jeder") else "indefinite"
        for g_map in case_map.values():
            for form in g_map.values():
                if form != "—" and form.lower() == low:
                    return table_name, det_kind
    return None


def resolve_determiner_candidates(
    case: str,
    gender_or_plur: str | None = None,
    prefix: str = "",
) -> list[dict[str, str]]:
    """Return matching German articles/determiners for a target case (and optional gender/plural)."""
    results: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    targets = [gender_or_plur] if gender_or_plur in GENDERS_AND_PLUR else list(GENDERS_AND_PLUR)
    pfx = prefix.lower()

    for table_name, case_map in ARTICLE_TABLES.items():
        row = case_map.get(case, {})
        for g in targets:
            form = row.get(g)
            if not form or form == "—":
                continue
            if pfx and not form.lower().startswith(pfx):
                continue
            key = (form, case, g)
            if key in seen:
                continue
            seen.add(key)
            results.append(
                {
                    "word": form,
                    "lemma": ARTICLE_TABLES[table_name]["Nom"]["Masc"] if g != "Plur" or table_name != "indefinite" else form,
                    "pos": "det",
                    "case": case,
                    "gender": g,
                    "paradigm_type": table_name,
                    "gloss_en": f"{DETERMINER_EN_LABELS.get(table_name, 'determiner')} ({CASE_LABELS_DE.get(case, case)} · {g})",
                }
            )
    return results
