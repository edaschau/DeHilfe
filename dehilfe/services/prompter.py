"""Neuro-Symbolic German Live Word Prompting & English->German Context Ranking Service.

Combines:
  1. Symbolic German Clause & Slot Analyzer (V2 / Nebensatz / Satzklammer Partizip II & Infinitiv,
     Preposition/Contraction/Verb Case Governance, Article-Adjective-Noun Gender/Case/Number Unification)
  2. Dual Lightweight Neural Language Models (GPU FP16 accelerated with CPU fallback):
       - `qwen2.5-0.5b`: Causal Autoregressive LM (`Qwen/Qwen2.5-0.5B`, Apache-2.0)
       - `german-bert`: Bidirectional Masked LM (`dbmdz/bert-base-german-cased`, MIT)
  3. Side-by-side model comparison (`compare_prompt`) for empirical CL evaluation.
"""

from __future__ import annotations

import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_CACHE_DIR = REPO_ROOT / ".cache" / "huggingface"
HF_HUB_CACHE = HF_CACHE_DIR / "hub"
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer  # noqa: E402

from dehilfe.services.english_matcher import EnglishMatcher  # noqa: E402
from dehilfe.services.lexicon import (  # noqa: E402
    B1_CORE_LEMMAS,
    LexiconService,
    matches_german_prefix,
)
from dehilfe.services.paradigms import (  # noqa: E402
    ARTICLE_TABLES,
    CASE_LABELS_DE,
    CONTRACTIONS,
    COPULA_VERBS,
    DATIVE_VERBS,
    DETERMINER_EN_LABELS,
    DITRANSITIVE_DAT_FIRST_VERBS,
    DITRANSITIVE_VERBS,
    GENDER_ARTICLES,
    GENITIVE_VERBS,
    MIXED_DET_LEMMAS,
    MODAL_VERBS,
    PREPOSITION_VALENCY,
    PRONOUN_PARADIGMS,
    WEAK_DET_LEMMAS,
    identify_determiner_family,
    inflect_adjective,
    resolve_determiner_candidates,
)

WORD_TAIL_RE = re.compile(r"([A-Za-zÄÖÜäöüß]+)$")
WORD_HEAD_RE = re.compile(r"^\s*([A-Za-zÄÖÜäöüß]+)")
TOKEN_SPLIT_RE = re.compile(r"[A-Za-zÄÖÜäöüß]+|[.,!?;:]")
TRAILING_DET_RE = re.compile(r"(?:^|(?<=\s))(?P<det>[A-Za-zÄÖÜäöüß]+)(?:\s+(?P<adj>[a-zäöüß]+))?\s+$")
SENT_START_AFTER_PUNCT_RE = re.compile(r"[.!?\n]\s*$")


_WORD_TAIL_RE = re.compile(r"\w*")


def _is_sentence_initial(context_before: str) -> bool:
    if not context_before or not context_before.strip():
        return True
    return bool(SENT_START_AFTER_PUNCT_RE.search(context_before))


def _load_hf_with_local_cache(loader_cls: Any, model_id: str, **kwargs: Any) -> Any:
    HF_HUB_CACHE.mkdir(parents=True, exist_ok=True)
    try:
        return loader_cls.from_pretrained(
            model_id,
            cache_dir=str(HF_HUB_CACHE),
            local_files_only=True,
            **kwargs,
        )
    except Exception:
        return loader_cls.from_pretrained(
            model_id,
            cache_dir=str(HF_HUB_CACHE),
            local_files_only=False,
            **kwargs,
        )

SUBORDINATING_CONJ = {
    "weil", "dass", "obwohl", "wenn", "als", "während", "bevor",
    "nachdem", "damit", "sodass", "ob", "falls", "sobald", "solange",
}

COORDINATING_CONJ = {"und", "aber", "oder", "denn", "sondern"}

ASCII_PREP_ALIASES = {
    "fuer": "für",
    "ueber": "über",
    "waehrend": "während",
    "ausser": "außer",
    "gegenueber": "gegenüber",
    "ausserhalb": "außerhalb",
    "gemass": "gemäß",
    "gemaess": "gemäß",
}

SEIN_AUX_FORMS = {"bin", "bist", "ist", "sind", "seid", "war", "warst", "waren", "wart"}
HABEN_AUX_FORMS = {"habe", "hast", "hat", "haben", "habt", "hatte", "hattest", "hatten", "hattet"}
PERF_AUX_FORMS = HABEN_AUX_FORMS | SEIN_AUX_FORMS

V2_TOPICAL_ADVERBS = {
    "heute", "gestern", "morgen", "oft", "immer", "manchmal", "nie", "niemals",
    "leider", "deshalb", "deswegen", "trotzdem", "danach", "dann", "jetzt", "bald",
    "hier", "dort", "da", "vielleicht", "natürlich", "eigentlich", "hoffentlich",
    "normalerweise", "plötzlich", "endlich", "zuerst", "später", "früher", "meistens",
}

# Words that DEMorphy may map to archaic/homograph verbs (e.g. 'weil'->weilen, 'krank'->kranken)
NON_VERB_WORDS = (
    SUBORDINATING_CONJ
    | COORDINATING_CONJ
    | V2_TOPICAL_ADVERBS
    | {
        "ich", "du", "er", "sie", "es", "wir", "ihr", "man", "wer", "was",
        "mich", "dich", "ihn", "uns", "euch", "mir", "dir", "ihm", "ihnen",
        "viel", "viele", "alle", "beide", "einige", "wenige", "mehrere", "manche", "etwas", "nichts",
        "sehr", "nicht", "auch", "nur", "schon", "noch", "gern", "gerne", "wieder", "zusammen", "allein",
        "krank", "gesund", "müde", "glücklich", "traurig", "fertig", "bereit", "hungrig", "durstig",
        "nett", "freundlich", "groß", "klein", "alt", "neu", "jung", "schön", "wichtig", "richtig",
        "falsch", "voll", "leer", "frei", "laut", "leise", "schnell", "langsam", "teuer", "billig",
        "sicher", "klar", "stark", "schwach", "froh", "stolz", "böse", "lieb", "klug", "dumm",
        "kalt", "warm", "heiß", "dunkel", "hell", "hoch", "lang", "kurz", "gut", "schlecht", "einfach", "schwer",
    }
)

COMMA_CONJUNCTIONS = [
    ("weil", "because", "Nebensatz · Verb am Ende"),
    ("dass", "that", "Nebensatz · Verb am Ende"),
    ("aber", "but", "Hauptsatz · Verb Pos. 2"),
    ("obwohl", "although", "Nebensatz · Verb am Ende"),
    ("wenn", "if / when", "Nebensatz · Verb am Ende"),
    ("damit", "so that", "Nebensatz · Verb am Ende"),
    ("denn", "because / for", "Hauptsatz · Verb Pos. 2"),
    ("sodass", "so that / with the result that", "Nebensatz · Verb am Ende"),
    ("und", "and", "Hauptsatz · Verb Pos. 2"),
    ("oder", "or", "Hauptsatz · Verb Pos. 2"),
    ("ob", "whether / if", "Nebensatz · Verb am Ende"),
    ("bevor", "before", "Nebensatz · Verb am Ende"),
    ("nachdem", "after", "Nebensatz · Verb am Ende"),
]

FINITE_VERB_TO_SUBJECTS = {
    "habe": ["ich"], "bin": ["ich"], "war": ["ich", "er", "sie", "es"], "werde": ["ich"],
    "kann": ["ich", "er", "sie", "es"], "muss": ["ich", "er", "sie", "es"], "will": ["ich", "er", "sie", "es"], "möchte": ["ich", "er", "sie", "es"],
    "hast": ["du"], "bist": ["du"], "warst": ["du"], "wirst": ["du"], "kannst": ["du"], "musst": ["du"], "willst": ["du"],
    "hat": ["er", "sie", "es", "man"], "ist": ["er", "sie", "es", "man"], "wird": ["er", "sie", "es", "man"],
    "haben": ["wir", "sie", "Sie"], "sind": ["wir", "sie", "Sie"], "waren": ["wir", "sie", "Sie"], "werden": ["wir", "sie", "Sie"], "können": ["wir", "sie", "Sie"], "müssen": ["wir", "sie", "Sie"],
    "habt": ["ihr"], "seid": ["ihr"], "wart": ["ihr"], "werdet": ["ihr"], "könnt": ["ihr"], "müsst": ["ihr"],
}

MODAL_INF_FORMS = {
    "kann", "kannst", "können", "könnt", "konnte", "konnten", "könnte", "könnten",
    "muss", "musst", "müssen", "müsst", "musste", "mussten", "müsste", "müssten",
    "will", "willst", "wollen", "wollt", "wollte", "wollten",
    "soll", "sollst", "sollen", "sollt", "sollte", "sollten",
    "darf", "darfst", "dürfen", "dürft", "durfte", "durften", "dürfte", "dürften",
    "mag", "magst", "mögen", "mögt", "mochte", "mochten", "möchte", "möchtest", "möchten",
    "werde", "wirst", "wird", "werden", "werdet", "würde", "würdest", "würden", "würdet",
}

MOTION_VERBS = {
    "gehen", "gehe", "gehst", "geht", "ging", "gegangen",
    "fahren", "fahre", "fährst", "fährt", "fuhr", "gefahren",
    "kommen", "komme", "kommst", "kommt", "kam", "gekommen",
    "laufen", "laufe", "läufst", "läuft", "lief",
    "fliegen", "fliege", "fliegst", "fliegt", "flog",
    "legen", "lege", "legst", "legt", "legte",
    "stellen", "stelle", "stellst", "stellt", "stellte",
    "setzen", "setze", "setzt", "setzte",
    "bringen", "bringe", "bringst", "bringt", "brachte",
    "reisen", "reise", "reist", "ziehen", "ziehe", "zieht",
}

COMMON_ADJECTIVES = [
    ("gut", "good"), ("klein", "small, little"), ("groß", "big, tall, great"),
    ("neu", "new"), ("alt", "old"), ("schön", "beautiful, nice"),
    ("wichtig", "important"), ("schnell", "fast, quick"), ("jung", "jung, young"),
    ("lang", "long"), ("kurz", "short, brief"), ("stark", "strong"),
    ("eigen", "own"), ("deutsch", "German"), ("einfach", "simple, easy"),
    ("schwer", "heavy, difficult"), ("hoch", "high"), ("interessant", "interesting"),
]

# Precompute surface determiner -> list of possible (case, gender_or_plur, det_type, lemma)
DETERMINER_LOOKUP: dict[str, list[tuple[str, str, str, str]]] = {}
for _p_type, _c_map in ARTICLE_TABLES.items():
    _det_kind = "definite" if _p_type in ("definite", "demonstrative_dieser") else "indefinite"
    _base_lemma = _c_map["Nom"]["Masc"]
    for _c_code, _g_map in _c_map.items():
        for _g_code, _surf in _g_map.items():
            if _surf and _surf != "—":
                DETERMINER_LOOKUP.setdefault(_surf.lower(), []).append(
                    (_c_code, _g_code, _det_kind, _base_lemma)
                )


class SymbolicSlotAnalyzer:
    """Fast incremental German clause & agreement analyzer (< 1 ms)."""

    def __init__(self, lexicon: LexiconService) -> None:
        self.lexicon = lexicon

    def _subject_person_slot(self, first_tokens: list[str]) -> str:
        if not first_tokens:
            return "pres_3sg"
        t0 = first_tokens[0].lower()
        if t0 == "ich":
            return "pres_1sg"
        if t0 == "du":
            return "pres_2sg"
        if t0 in ("er", "sie", "es", "man", "wer", "niemand", "jemand"):
            # Note: capitalized 'Sie' non-initial is formal 3pl, handled if needed; sentence-initial 'Sie' defaults 3sg/3pl
            return "pres_3sg"
        if t0 == "wir":
            return "pres_1pl"
        if t0 == "ihr":
            return "pres_2pl"
        if t0 in ("die", "alle", "beide", "viele", "einige") and len(first_tokens) >= 2:
            # Check if noun is plural
            cand = self.lexicon.query_german_candidates(prefix=first_tokens[-1], pos_filter="noun", limit=4)
            if any(c.get("number") == "Plur" and c["form"].lower() == first_tokens[-1].lower() for c in cand):
                return "pres_3pl"
        return "pres_3sg"

    def analyze(self, left_text: str, right_text: str = "") -> dict[str, Any]:
        m_tail = WORD_TAIL_RE.search(left_text)
        if m_tail:
            current_prefix = m_tail.group(1)
            context_before_prefix = left_text[: m_tail.start()]
        else:
            current_prefix = ""
            context_before_prefix = left_text

        # Extract active sentence / clause tokens
        sent_parts = re.split(r"[.!?\n;]+", context_before_prefix)
        active_sentence = sent_parts[-1] if sent_parts else context_before_prefix
        ended_with_comma = bool(re.search(r",\s*$", active_sentence))
        clause_parts = re.split(r",\s*", active_sentence)
        active_clause = clause_parts[-1] if clause_parts else active_sentence

        words = [t for t in TOKEN_SPLIT_RE.findall(active_clause) if any(c.isalpha() for c in t)]
        words_lower = [w.lower() for w in words]

        # Split at coordinating conjunction ('und', 'aber', 'oder', 'denn', 'sondern') when a new clause starts!
        for idx_c in range(len(words_lower) - 1, 0, -1):
            if words_lower[idx_c] in COORDINATING_CONJ:
                tail_w = words[idx_c + 1 :]
                tail_l = words_lower[idx_c + 1 :]
                if tail_l and (
                    tail_l[0] in {"ich", "du", "er", "sie", "es", "wir", "ihr", "man"}
                    or tail_l[0] in V2_TOPICAL_ADVERBS
                    or len(tail_l) >= 2
                ):
                    words = tail_w
                    words_lower = tail_l
                    active_clause = " ".join(tail_w)
                    break

        # Inspect immediate right token if editing mid-sentence!
        m_right = WORD_HEAD_RE.search(right_text)
        right_word = m_right.group(1) if m_right else ""
        right_noun_info: dict[str, Any] | None = None
        if right_word and right_word[0].isupper():
            r_cands = self.lexicon.query_german_candidates(prefix=right_word, pos_filter="noun", limit=6)
            exact_r = [c for c in r_cands if c["form"] == right_word]
            if exact_r:
                right_noun_info = exact_r[0]

        is_subordinate = bool(words_lower and words_lower[0] in SUBORDINATING_CONJ)
        has_motion_verb = any(w in MOTION_VERBS for w in words_lower)

        # Detect verbal bracket (Satzklammer) & governing main verb in clause
        has_perf_aux = any(w in PERF_AUX_FORMS for w in words_lower)
        perf_aux_kind = (
            "sein"
            if any(w in SEIN_AUX_FORMS for w in words_lower)
            else ("haben" if any(w in HABEN_AUX_FORMS for w in words_lower) else None)
        )
        has_modal_aux = any(w in MODAL_INF_FORMS for w in words_lower)
        governing_verb_lemma: str | None = None
        governing_verb_valency: str | None = None
        has_any_verb = False

        for w_idx, w in enumerate(words):
            wl = w.lower()
            if wl in PERF_AUX_FORMS or wl in MODAL_INF_FORMS:
                has_any_verb = True
                if wl in SEIN_AUX_FORMS:
                    governing_verb_lemma = governing_verb_lemma or "sein"
                    governing_verb_valency = governing_verb_valency or "Nom"
                elif wl in HABEN_AUX_FORMS:
                    governing_verb_lemma = governing_verb_lemma or "haben"
                    governing_verb_valency = governing_verb_valency or "Acc"
                continue
            if wl in NON_VERB_WORDS or wl in DETERMINER_LOOKUP or wl in PREPOSITION_VALENCY or wl in ASCII_PREP_ALIASES or wl in CONTRACTIONS:
                continue
            # Inside a subordinate clause ('weil ich krank ___'), finite verbs appear at the very end, not mid-clause!
            if is_subordinate and w_idx < len(words):
                continue
            morphs = self.lexicon.analyze_morphology(w)
            verb_m = [m for m in morphs if m["category"] == "V"]
            # Avoid treating capitalized nouns (e.g. 'Hund', 'Mann') or pure adjectives as finite verbs
            if verb_m and (not w[0].isupper() or w_idx == 0):
                has_any_verb = True
                v_lemma = verb_m[0]["lemma"].lower()
                governing_verb_lemma = v_lemma
                if v_lemma in COPULA_VERBS:
                    governing_verb_valency = "Nom"
                elif v_lemma in DATIVE_VERBS:
                    governing_verb_valency = "Dat"
                elif v_lemma in GENITIVE_VERBS:
                    governing_verb_valency = "Gen"
                elif v_lemma in DITRANSITIVE_DAT_FIRST_VERBS:
                    governing_verb_valency = "Dat+Acc"
                else:
                    governing_verb_valency = "Acc"

        slot: dict[str, Any] = {
            "current_prefix": current_prefix,
            "context_before_prefix": context_before_prefix,
            "active_clause": active_clause.strip(),
            "clause_words_lower": words_lower,
            "governing_verb_lemma": governing_verb_lemma,
            "governing_verb_valency": governing_verb_valency,
            "perf_aux_kind": perf_aux_kind,
            "has_motion_verb": has_motion_verb,
            "right_word": right_word,
            "is_subordinate": is_subordinate,
            "expected_role": "open",
            "expected_case": None,
            "expected_gender": None,
            "expected_number": None,
            "expected_verb_slot": None,
            "det_type": "none",
            "include_article_on_en_noun": False,
            "slot_reason": "General clause continuation",
        }

        prev1 = words[-1] if len(words) >= 1 else ""
        prev1_l = ASCII_PREP_ALIASES.get(prev1.lower(), prev1.lower())
        prev2 = words[-2] if len(words) >= 2 else ""
        prev2_l = ASCII_PREP_ALIASES.get(prev2.lower(), prev2.lower())

        # 1. Clause-initial position (after comma -> conjunctions; start of sentence -> Subject / Topic in Nominativ)
        if not words:
            if ended_with_comma:
                slot["expected_role"] = "after_comma_clause_start"
                slot["expected_case"] = "Nom"
                slot["slot_reason"] = "After comma -> Clause connector (weil/dass/obwohl: Verb am Ende; aber/denn: Verb Pos. 2)"
                return slot
            slot["expected_role"] = "subject_start"
            slot["expected_case"] = "Nom"
            slot["include_article_on_en_noun"] = True
            if right_noun_info:
                slot["expected_gender"] = right_noun_info.get("gender")
                slot["expected_number"] = right_noun_info.get("number")
                slot["slot_reason"] = f"Sentence start before '{right_word}' -> Nominativ ({slot['expected_gender']})"
            else:
                slot["slot_reason"] = "Clause-initial position -> Subject / Topic (Nominativ)"
            return slot

        # 1b. Editing mid-sentence immediately before an already-present Determiner (e.g., 'Ich fahre ___ dem Zug')
        if right_word and right_word.lower() in DETERMINER_LOOKUP and words and prev1_l not in PREPOSITION_VALENCY:
            det_readings = DETERMINER_LOOKUP[right_word.lower()]
            det_cases = sorted({x[0] for x in det_readings})
            # Prefer oblique preposition cases (Dat/Acc/Gen) when a verb is already in the clause
            oblique = [c for c in det_cases if c in ("Dat", "Acc", "Gen")]
            slot["expected_role"] = "preposition_before_np"
            slot["allowed_prep_cases"] = oblique or det_cases
            slot["expected_case"] = (oblique[0] if len(oblique) == 1 else None)
            slot["slot_reason"] = (
                f"Before determiner '{right_word}' ({'/'.join(oblique or det_cases)}) -> "
                f"Preposition governing {'/'.join(CASE_LABELS_DE[c] for c in (oblique or det_cases))}"
            )
            return slot

        # 2. Immediately after 'zu' (infinitive particle vs preposition!)
        if prev1_l == "zu" and len(words) >= 3 and has_any_verb:
            # Heuristic: 'Ich versuche dir zu [helfen]' vs 'Ich gehe zu [dem Arzt]'
            if governing_verb_lemma not in ("gehen", "fahren", "kommen", "laufen", "bringen", "schicken", "sagen", "gehören", "passen"):
                slot["expected_role"] = "infinitive_after_zu"
                slot["expected_verb_slot"] = "inf"
                slot["slot_reason"] = "After infinitive particle 'zu' -> Infinitiv verb"
                return slot

        # 3. Immediately after a German Preposition (mit, wegen, für, durch, in, auf...)
        if prev1_l in PREPOSITION_VALENCY:
            gov_cases, _ = PREPOSITION_VALENCY[prev1_l]
            if "|" in gov_cases:
                chosen_case = "Acc" if has_motion_verb else "Dat"
                reason_detail = f"Wechselpräposition '{prev1}' ({'motion -> Akkusativ' if has_motion_verb else 'location -> Dativ'})"
            else:
                chosen_case = gov_cases
                reason_detail = f"Preposition '{prev1}' governs {CASE_LABELS_DE[chosen_case]}"

            slot["expected_role"] = "after_preposition"
            slot["expected_case"] = chosen_case
            slot["include_article_on_en_noun"] = True
            if right_noun_info:
                slot["expected_gender"] = right_noun_info.get("gender")
                slot["expected_number"] = right_noun_info.get("number")
                slot["slot_reason"] = f"{reason_detail} + upcoming noun '{right_word}' ({slot['expected_gender']})"
            else:
                slot["slot_reason"] = reason_detail
            return slot

        # 4. Immediately after a Preposition+Article Contraction (im, am, zum, zur, ins, ans, vom, beim...)
        if prev1_l in CONTRACTIONS:
            c_info = CONTRACTIONS[prev1_l]
            g_opts = c_info["gender"].split("|")
            slot["expected_role"] = "noun_or_adj_after_det"
            slot["expected_case"] = c_info["case"]
            slot["expected_gender"] = g_opts[0] if len(g_opts) == 1 else None
            slot["allowed_genders"] = g_opts
            slot["expected_number"] = "Sing"
            slot["det_type"] = "definite"
            slot["slot_reason"] = (
                f"After contraction '{prev1}' ({c_info['prep']} + {c_info['art']}) -> "
                f"{CASE_LABELS_DE[c_info['case']]} Singular ({c_info['gender']})"
            )
            return slot

        # 5. Immediately after an Article / Determiner (der, die, das, den, dem, des, ein, einen, einem, meine...)
        if prev1_l in DETERMINER_LOOKUP:
            candidates_cg = DETERMINER_LOOKUP[prev1_l]
            # Filter determiner readings using preceding preposition or governing verb!
            preferred_cases: list[str] = []
            if prev2_l in PREPOSITION_VALENCY:
                gc, _ = PREPOSITION_VALENCY[prev2_l]
                preferred_cases = gc.split("|")
            elif not has_any_verb and not is_subordinate:
                preferred_cases = ["Nom"]
            elif governing_verb_valency == "Dat":
                preferred_cases = ["Dat"]
            elif governing_verb_valency == "Gen":
                preferred_cases = ["Gen"]
            elif governing_verb_valency == "Nom":
                preferred_cases = ["Nom"]
            elif governing_verb_valency == "Dat+Acc":
                # Check if a dative argument already appeared earlier in the clause
                already_has_dat = any(w in ("mir", "dir", "ihm", "ihr", "uns", "euch", "ihnen", "dem", "einem", "meinem") for w in words_lower[:-1])
                preferred_cases = ["Acc"] if already_has_dat else ["Dat", "Acc"]
            elif has_any_verb:
                preferred_cases = ["Acc", "Dat", "Gen"]

            filtered = [x for x in candidates_cg if x[0] in preferred_cases] if preferred_cases else candidates_cg
            if not filtered:
                filtered = candidates_cg

            chosen_case, chosen_g, det_kind, _ = filtered[0]
            allowed_genders = sorted({x[1] for x in filtered if x[0] == chosen_case and x[1] != "Plur"})
            number = "Plur" if chosen_g == "Plur" and not allowed_genders else ("Sing" if chosen_g != "Plur" else None)
            gender = allowed_genders[0] if len(allowed_genders) == 1 else None

            slot["expected_role"] = "noun_or_adj_after_det"
            slot["expected_case"] = chosen_case
            slot["expected_gender"] = gender
            slot["allowed_genders"] = allowed_genders
            slot["expected_number"] = number or ("Plur" if chosen_g == "Plur" else "Sing")
            slot["det_type"] = det_kind
            g_desc = chosen_g if len(filtered) == 1 else "/".join(sorted({x[1] for x in filtered if x[0] == chosen_case}))
            slot["slot_reason"] = f"After determiner '{prev1}' -> {CASE_LABELS_DE[chosen_case]} ({g_desc}) Noun or {det_kind}-declined Adjective"
            return slot

        # 6. Immediately after Determiner + Inflected Adjective (e.g., 'dem kleinen ___', 'einen neuen ___')
        if prev2_l in DETERMINER_LOOKUP or prev2_l in CONTRACTIONS:
            if not prev1[0].isupper():
                sub_slot = self.analyze(" ".join(words[:-1]) + " ")
                sub_slot["current_prefix"] = current_prefix
                sub_slot["context_before_prefix"] = context_before_prefix
                sub_slot["expected_role"] = "noun_after_adj"
                sub_slot["slot_reason"] = f"After '{prev2} {prev1}' -> Noun agreeing in {CASE_LABELS_DE.get(sub_slot['expected_case'] or 'Nom', '')}"
                return sub_slot

        # 7. V2 Finite Verb Slot in Main Clause (e.g., 'Ich ___', 'Der kleine Hund ___', or topical adverb 'Heute ___')
        if not is_subordinate and not has_any_verb:
            if len(words) == 1 and words_lower[0] in V2_TOPICAL_ADVERBS:
                slot["expected_role"] = "v2_finite_verb_any_person"
                slot["expected_verb_slot"] = "pres_1sg"
                slot["allowed_verb_slots"] = ["pres_1sg", "pres_3sg", "pres_1pl", "pres_2sg"]
                slot["slot_reason"] = f"German V2 inversion after '{words[0]}' -> Conjugated verb in Pos. 2 (subject follows!)"
                return slot
            person_slot = self._subject_person_slot(words)
            slot["expected_role"] = "v2_finite_verb"
            slot["expected_verb_slot"] = person_slot
            slot["slot_reason"] = f"German V2 main-clause verb position -> Finite verb ({person_slot}) matching subject '{' '.join(words)}'"
            return slot

        # 7b. Subject immediately after Adverb + Verb inversion (e.g., 'Gestern habe ___', 'Heute gehe ___')
        if not is_subordinate and len(words) == 2 and words_lower[0] in V2_TOPICAL_ADVERBS and has_any_verb:
            slot["expected_role"] = "inverted_subject"
            slot["expected_case"] = "Nom"
            slot["inverted_verb"] = words_lower[1]
            slot["include_article_on_en_noun"] = True
            slot["slot_reason"] = f"Subject-verb inversion ('{words[0]} {words[1]} ...') -> Nominativ Subject in Pos. 3"
            return slot

        # 8. Subordinate Clause (Nebensatz: Verb-Endstellung! e.g. 'weil ich krank ___', 'dass er das Buch gel___')
        if is_subordinate and len(words) >= 2:
            subj_slot = self._subject_person_slot(words[1:])
            if len(words) >= 3:
                slot["expected_role"] = "nebensatz_final_verb"
                slot["expected_verb_slot"] = subj_slot
                slot["also_allow_pp2"] = True
                slot["slot_reason"] = f"Nebensatz ('{words[0]} ...') -> Verb am Ende ({subj_slot} or Partizip II + aux)"
            else:
                slot["expected_role"] = "nebensatz_midfield"
                slot["expected_verb_slot"] = subj_slot
                slot["expected_case"] = "Acc"
                slot["slot_reason"] = f"Nebensatz ('{words[0]} {words[1]} ...') -> Object/Adverbial/Adjective, then verb at the end"
            return slot

        # 9. Satzklammer Right-Bracket Check (Auxiliary -> Partizip II, Modal/werde -> Infinitiv)
        # Trigger strongly when clause already has object/adverbial material (len >= 3) or user starts typing ge-...
        if has_perf_aux and (len(words) >= 3 or current_prefix.lower().startswith("ge")):
            slot["expected_role"] = "satzklammer_pp2"
            slot["expected_verb_slot"] = "pp2"
            aux_lbl = f"mit '{perf_aux_kind}'" if perf_aux_kind else ""
            slot["slot_reason"] = f"German Satzklammer (Perfekt {aux_lbl}) -> Partizip II verb at the end"
            if not current_prefix.lower().startswith("ge") and len(words) <= 2:
                slot["expected_case"] = "Acc"
            return slot

        if has_modal_aux and len(words) >= 3:
            slot["expected_role"] = "satzklammer_inf"
            slot["expected_verb_slot"] = "inf"
            slot["slot_reason"] = "German Satzklammer (Modal/Futur in Pos. 2) -> Clause-final Infinitiv verb"
            return slot

        # 10. Immediately after Finite Verb -> Governed Case Object (Dativ after helfen, Akkusativ after sehen, etc.)
        if governing_verb_valency:
            if governing_verb_valency == "Dat":
                slot["expected_role"] = "verb_object"
                slot["expected_case"] = "Dat"
                slot["include_article_on_en_noun"] = True
                slot["slot_reason"] = f"Dativ-Verb '{governing_verb_lemma}' -> governs Dativ object"
            elif governing_verb_valency == "Gen":
                slot["expected_role"] = "verb_object"
                slot["expected_case"] = "Gen"
                slot["include_article_on_en_noun"] = True
                slot["slot_reason"] = f"Genitiv-Verb '{governing_verb_lemma}' -> governs Genitiv object"
            elif governing_verb_valency == "Nom":
                slot["expected_role"] = "predicate_nominal"
                slot["expected_case"] = "Nom"
                slot["include_article_on_en_noun"] = True
                slot["slot_reason"] = f"Copula '{governing_verb_lemma}' -> Predicate Nominativ or Adjective"
            elif governing_verb_valency == "Dat+Acc":
                already_has_dat = any(w in ("mir", "dir", "ihm", "ihr", "uns", "euch", "ihnen", "dem", "einem", "meinem", "der", "einer") for w in words_lower[1:])
                target_c = "Acc" if already_has_dat else "Dat"
                slot["expected_role"] = "verb_object"
                slot["expected_case"] = target_c
                slot["include_article_on_en_noun"] = True
                slot["slot_reason"] = (
                    f"Ditransitive verb '{governing_verb_lemma}' -> "
                    f"{'Direct Akkusativ object' if already_has_dat else 'Indirect Dativ recipient (or Akkusativ theme)'}"
                )
            else:
                slot["expected_role"] = "verb_object"
                slot["expected_case"] = "Acc"
                slot["include_article_on_en_noun"] = True
                slot["slot_reason"] = f"Transitive verb '{governing_verb_lemma}' -> Akkusativ object or adverbial"

            if right_noun_info:
                slot["expected_gender"] = right_noun_info.get("gender")
                slot["expected_number"] = right_noun_info.get("number")
            return slot

        return slot


class CausalQwenRanker:
    """Model A: Qwen/Qwen2.5-0.5B (Apache-2.0) GPU FP16 Causal Language Model Ranker & Generator."""

    model_name = "qwen2.5-0.5b"
    hf_id = "Qwen/Qwen2.5-0.5B"

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._tokenizer: Any = None
        self._model: Any = None
        self._lock = threading.Lock()
        self._space_word_tokens: list[tuple[int, str]] | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            tok = _load_hf_with_local_cache(AutoTokenizer, self.hf_id)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mdl = _load_hf_with_local_cache(
                AutoModelForCausalLM,
                self.hf_id,
                dtype=self.dtype,
                low_cpu_mem_usage=True,
            ).to(self.device)
            mdl.eval()

            # Fast vocab scan (~60 ms) for space-prefixed whole German words ('Ġ...')
            alpha_re = re.compile(r"^[A-Za-zÄÖÜäöüß]{2,20}$")
            cand_tids = [tid for tok_str, tid in tok.get_vocab().items() if tok_str.startswith("Ġ") and len(tok_str) <= 24]
            decoded_list = tok.batch_decode([[tid] for tid in cand_tids])
            word_toks: list[tuple[int, str]] = []
            for tid, dec in zip(cand_tids, decoded_list):
                if dec.startswith(" ") and alpha_re.match(dec[1:]):
                    word_toks.append((tid, dec[1:]))

            self._tokenizer = tok
            self._model = mdl
            self._space_word_tokens = word_toks

    def propose_next_words(self, left_context: str, prefix: str = "", top_k: int = 12) -> list[tuple[str, float]]:
        """Propose high-probability single-token German words directly from Qwen2.5's next-token logits."""
        self._ensure_loaded()
        prompt = left_context.rstrip()
        if not prompt:
            prompt = "Heute"
        with torch.inference_mode():
            enc = self._tokenizer(prompt, return_tensors="pt").to(self.device)
            logits = self._model(**enc).logits[0, -1, :]
            log_probs = torch.log_softmax(logits.float(), dim=-1)

        pfx = prefix.lower()
        scored: list[tuple[str, float]] = []
        assert self._space_word_tokens is not None
        # Vectorized lookup over pre-indexed word token IDs
        ids_tensor = torch.tensor([x[0] for x in self._space_word_tokens], device=self.device)
        vals = log_probs.index_select(0, ids_tensor)
        top_vals, top_idxs = torch.topk(vals, k=min(250, len(self._space_word_tokens)))
        for lp, idx in zip(top_vals.tolist(), top_idxs.tolist()):
            word = self._space_word_tokens[idx][1]
            if pfx and not matches_german_prefix(word, pfx):
                continue
            scored.append((word, float(lp)))
            if len(scored) >= top_k:
                break
        return scored

    def score_candidates(
        self,
        left_context: str,
        candidates: list[str],
        right_context: str = "",
    ) -> dict[str, float]:
        """Compute length-normalized conditional log-probabilities in one batched forward pass."""
        if not candidates:
            return {}
        self._ensure_loaded()

        base_left = left_context.rstrip()
        sep = " " if base_left else ""
        right_snip = (" " + right_context.strip()[:40]) if right_context.strip() else ""

        prefix_str = base_left if base_left else (self._tokenizer.bos_token or "Deutsch:")
        prefix_ids = self._tokenizer.encode(prefix_str, add_special_tokens=False)
        if not prefix_ids:
            prefix_ids = [self._tokenizer.eos_token_id]
        # Keep last 48 tokens for sub-15ms latency
        prefix_ids = prefix_ids[-48:]
        p_len = len(prefix_ids)

        full_seqs: list[list[int]] = []
        cand_spans: list[tuple[int, int]] = []
        for cand in candidates:
            cand_ids = self._tokenizer.encode((sep if base_left else " ") + cand, add_special_tokens=False)
            right_ids = self._tokenizer.encode(right_snip, add_special_tokens=False)[:8] if right_snip else []
            seq = prefix_ids + cand_ids + right_ids
            full_seqs.append(seq)
            cand_spans.append((p_len, p_len + max(len(cand_ids), 1)))

        max_len = max(len(s) for s in full_seqs)
        pad_id = int(self._tokenizer.pad_token_id or 0)
        input_ids = torch.full((len(full_seqs), max_len), pad_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((len(full_seqs), max_len), dtype=torch.long, device=self.device)

        for i, s in enumerate(full_seqs):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
            attn_mask[i, : len(s)] = 1

        with torch.inference_mode():
            logits = self._model(input_ids=input_ids, attention_mask=attn_mask).logits
            log_probs = torch.log_softmax(logits.float(), dim=-1)

        scores: dict[str, float] = {}
        for i, cand in enumerate(candidates):
            c_start, c_end = cand_spans[i]
            seq = full_seqs[i]
            cand_lps = [float(log_probs[i, pos - 1, seq[pos]].item()) for pos in range(c_start, c_end)]
            right_end = min(len(seq), c_end + 2)
            right_lps = [float(log_probs[i, pos - 1, seq[pos]].item()) for pos in range(c_end, right_end)]
            if cand_lps:
                # Joint log-probability P(word | left) = sum(log P(subword_t | ...)), plus right-context lookahead
                word_lp = sum(cand_lps) + (0.25 * (len(cand_lps) - 1))
                right_bonus = (0.45 * (sum(right_lps) / len(right_lps))) if right_lps else 0.0
                scores[cand] = word_lp + right_bonus
            else:
                scores[cand] = -15.0
        return scores


class MaskedGermanBertRanker:
    """Model B: dbmdz/bert-base-german-cased (MIT) Bidirectional Masked Language Model Ranker."""

    model_name = "german-bert"
    hf_id = "dbmdz/bert-base-german-cased"

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._tokenizer: Any = None
        self._model: Any = None
        self._lock = threading.Lock()
        self._whole_word_ids: list[tuple[int, str]] | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            tok = _load_hf_with_local_cache(AutoTokenizer, self.hf_id)
            mdl = _load_hf_with_local_cache(
                AutoModelForMaskedLM,
                self.hf_id,
                dtype=self.dtype,
                low_cpu_mem_usage=True,
            ).to(self.device)
            mdl.eval()

            alpha_re = re.compile(r"^[A-Za-zÄÖÜäöüß]{2,20}$")
            whole_ids: list[tuple[int, str]] = []
            vocab = tok.get_vocab()
            for token_str, tid in vocab.items():
                if not token_str.startswith("##") and alpha_re.match(token_str):
                    whole_ids.append((int(tid), token_str))

            self._tokenizer = tok
            self._model = mdl
            self._whole_word_ids = whole_ids

    def propose_next_words(self, left_context: str, right_context: str = "", prefix: str = "", top_k: int = 12) -> list[tuple[str, float]]:
        """Predict masked slot token using BOTH left and right German sentence context."""
        self._ensure_loaded()
        mask_tok = self._tokenizer.mask_token
        right_part = right_context.strip() if right_context.strip() else "."
        text = f"{left_context.rstrip()} {mask_tok} {right_part}".strip()

        with torch.inference_mode():
            enc = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=96).to(self.device)
            mask_positions = (enc["input_ids"][0] == self._tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
            if len(mask_positions) == 0:
                return []
            m_pos = int(mask_positions[0].item())
            logits = self._model(**enc).logits[0, m_pos, :]
            log_probs = torch.log_softmax(logits.float(), dim=-1)

        assert self._whole_word_ids is not None
        pfx = prefix.lower()
        ids_tensor = torch.tensor([x[0] for x in self._whole_word_ids], device=self.device)
        vals = log_probs.index_select(0, ids_tensor)
        top_vals, top_idxs = torch.topk(vals, k=min(250, len(self._whole_word_ids)))
        scored: list[tuple[str, float]] = []
        for lp, idx in zip(top_vals.tolist(), top_idxs.tolist()):
            w = self._whole_word_ids[idx][1]
            if pfx and not matches_german_prefix(w, pfx):
                continue
            scored.append((w, float(lp)))
            if len(scored) >= top_k:
                break
        return scored

    def score_candidates(
        self,
        left_context: str,
        candidates: list[str],
        right_context: str = "",
    ) -> dict[str, float]:
        """Score candidates with exact k-[MASK] bidirectional templates grouped by WordPiece length."""
        if not candidates:
            return {}
        self._ensure_loaded()

        mask_id = int(self._tokenizer.mask_token_id)
        mask_tok = self._tokenizer.mask_token
        right_part = right_context.strip()[:60] if right_context.strip() else "."
        left_part = left_context.rstrip()[-160:]

        # Group candidates by number of WordPiece tokens so every k-subword candidate uses one forward pass!
        by_k: dict[int, list[tuple[str, list[int]]]] = {}
        for cand in candidates:
            sub_ids = self._tokenizer.encode(cand, add_special_tokens=False)
            if not sub_ids:
                continue
            by_k.setdefault(len(sub_ids), []).append((cand, sub_ids))

        # Batch all unique k templates together into a single forward pass!
        unique_ks = sorted(by_k.keys())
        templates = [f"{left_part} {' '.join([mask_tok] * k)} {right_part}".strip() for k in unique_ks]

        with torch.inference_mode():
            enc = self._tokenizer(
                templates,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=112,
            ).to(self.device)
            logits = self._model(**enc).logits
            log_probs = torch.log_softmax(logits.float(), dim=-1)

        scores: dict[str, float] = {}
        for batch_idx, k in enumerate(unique_ks):
            mask_idxs = (enc["input_ids"][batch_idx] == mask_id).nonzero(as_tuple=True)[0].tolist()
            for cand, sub_ids in by_k[k]:
                if len(mask_idxs) < len(sub_ids):
                    scores[cand] = -15.0
                    continue
                lps = [float(log_probs[batch_idx, mask_idxs[j], sub_ids[j]].item()) for j in range(len(sub_ids))]
                scores[cand] = sum(lps) + (0.25 * (len(lps) - 1))
        return scores


class NeuroSymbolicPrompter:
    """Orchestrates Symbolic Slot Unification + Dual Neural Ranking (`qwen2.5-0.5b` & `german-bert`)."""

    def __init__(self, lexicon: LexiconService, english_matcher: EnglishMatcher | None = None) -> None:
        self.lexicon = lexicon
        self.english_matcher = english_matcher or EnglishMatcher(lexicon)
        self.slot_analyzer = SymbolicSlotAnalyzer(lexicon)
        self.qwen_ranker = CausalQwenRanker()
        self.bert_ranker = MaskedGermanBertRanker()

    def _get_ranker(self, model: str):
        if model == "german-bert":
            return self.bert_ranker
        return self.qwen_ranker

    def _extract_prev_det_context(self, context_before_prefix: str) -> dict[str, Any] | None:
        """Detect if an article/possessive/pronoun (+ optional adjective) immediately precedes the cursor/word."""
        if not context_before_prefix or not context_before_prefix[-1].isspace():
            return None
        # Do not cross sentence/clause punctuation right before the cursor
        if re.search(r"[.,!?;:\n]\s*$", context_before_prefix):
            return None

        # Isolate active clause tail from the right
        last_punct = None
        for pm in re.finditer(r"[.,!?;:\n]", context_before_prefix):
            last_punct = pm
        clause_offset = last_punct.end() if last_punct else 0
        clause_tail = context_before_prefix[clause_offset:]

        tok_matches = list(re.finditer(r"[A-Za-zÄÖÜäöüß]+", clause_tail))
        if not tok_matches:
            return None

        accidental_pron_to_poss = {
            "ich": "possessive_mein",
            "mich": "possessive_mein",
            "du": "possessive_dein",
            "dich": "possessive_dein",
            "er": "possessive_sein",
            "ihn": "possessive_sein",
            "es": "possessive_sein",
            "wir": "possessive_unser",
        }

        last_m = tok_matches[-1]
        last_w = last_m.group(0)
        last_l = last_w.lower()

        det_m = None
        adj_m = None
        is_accidental_pronoun = False

        if last_l in DETERMINER_LOOKUP:
            det_m = last_m
        elif (
            len(tok_matches) >= 2
            and tok_matches[-2].group(0).lower() in DETERMINER_LOOKUP
            and last_w[0].islower()
            and last_l not in PREPOSITION_VALENCY
            and last_l not in PERF_AUX_FORMS
            and last_l not in MODAL_INF_FORMS
        ):
            det_m = tok_matches[-2]
            adj_m = last_m
        elif len(tok_matches) >= 2 and last_l in accidental_pron_to_poss:
            det_m = last_m
            is_accidental_pronoun = True
        else:
            return None

        det_word = det_m.group(0)
        adj_word = adj_m.group(0) if adj_m else None
        det_start = clause_offset + det_m.start()
        det_end = clause_offset + (adj_m.end() if adj_m else det_m.end())
        context_before_det = context_before_prefix[:det_start]
        outer_slot = self.slot_analyzer.analyze(context_before_det, "")

        outer_case = outer_slot.get("expected_case") or "Nom"
        allowed_cases = [outer_case]

        before_words = outer_slot.get("clause_words_lower") or []
        last_before = ASCII_PREP_ALIASES.get(before_words[-1], before_words[-1]) if before_words else ""
        if last_before in PREPOSITION_VALENCY:
            gov_c, _ = PREPOSITION_VALENCY[last_before]
            if "|" in gov_c and not outer_slot.get("has_motion_verb"):
                allowed_cases = ["Dat", "Acc"]
            else:
                allowed_cases = gov_c.split("|")
        elif outer_slot.get("governing_verb_valency") == "Dat+Acc":
            has_prior_dat = any(
                w in ("mir", "dir", "ihm", "ihr", "uns", "euch", "ihnen", "dem", "einem", "meinem", "der", "einer")
                for w in before_words[1:]
            )
            if not has_prior_dat:
                allowed_cases = ["Dat", "Acc"]

        if is_accidental_pronoun:
            det_family = accidental_pron_to_poss[last_l]
            det_kind = "indefinite"
        else:
            fam = identify_determiner_family(det_word)
            det_family = fam[0] if fam else "definite"
            det_kind = fam[1] if fam else "definite"

        return {
            "det_text": f"{det_word} {adj_word}" if adj_word else det_word,
            "det_only_text": det_word,
            "det_span": [det_start, det_end],
            "adj_text": adj_word,
            "is_accidental_pronoun": is_accidental_pronoun,
            "context_before_det": context_before_det,
            "is_clause_start": _is_sentence_initial(context_before_det),
            "primary_case": allowed_cases[0],
            "allowed_cases": allowed_cases,
            "det_family": det_family,
            "det_kind": det_kind,
            "outer_reason": outer_slot.get("slot_reason", ""),
        }

    def _preferred_determiner_families(self, clause_words_lower: list[str], is_plural: bool) -> list[str]:
        """Select context-appropriate determiner & possessive families (e.g., das Auto, mein Auto, ein Auto, sein Auto)."""
        fams = ["definite", "possessive_mein"]
        if not is_plural:
            fams.append("indefinite")
        if clause_words_lower:
            subj = clause_words_lower[0]
            if subj == "du":
                fams.append("possessive_dein")
            elif subj in ("er", "es", "man", "der", "ein"):
                fams.append("possessive_sein")
            elif subj in ("sie", "die", "eine"):
                fams.append("possessive_ihr")
            elif subj == "wir":
                fams.append("possessive_unser")
            elif subj == "ihr":
                fams.append("possessive_euer")
        if "possessive_sein" not in fams and len(fams) < 4:
            fams.append("possessive_sein")
        return fams

    def _build_contextual_np_variants(
        self,
        noun_paradigm: dict[str, Any],
        lemma: str,
        gloss_en: str,
        target_case: str,
        is_plural: bool,
        is_sentence_start: bool,
        det_families: list[str],
        adj_lemma: str | None = None,
        fixes_wrong_det: str | None = None,
    ) -> list[dict[str, Any]]:
        """Generate inflected (Determiner/Possessive + [Adj] + Noun) options along with base 'der/die/das' info."""
        gender = noun_paradigm.get("gender") or "Masc"
        g_key = "Plur" if is_plural else gender
        base_art = GENDER_ARTICLES.get(gender, "der")
        base_label = f"{base_art} {lemma}"

        n_col = f"{target_case.lower()}_{'pl' if is_plural else 'sg'}"
        noun_form = noun_paradigm.get(n_col)
        if not noun_form or noun_form == "—":
            noun_form = lemma

        variants: list[dict[str, Any]] = []
        seen_phrases: set[str] = set()

        for idx, fam in enumerate(det_families):
            det_form = ARTICLE_TABLES.get(fam, ARTICLE_TABLES["definite"]).get(target_case, {}).get(g_key, "—")
            if not det_form or det_form == "—":
                continue
            det_kind = "definite" if fam in ("definite", "demonstrative_dieser") else "indefinite"
            det_out = det_form[0].upper() + det_form[1:] if is_sentence_start else det_form

            parts = [det_out]
            if adj_lemma:
                parts.append(inflect_adjective(adj_lemma, target_case, g_key, det_type=det_kind))
            parts.append(noun_form)
            phrase = " ".join(parts)
            if phrase in seen_phrases:
                continue
            seen_phrases.add(phrase)

            det_en = DETERMINER_EN_LABELS.get(fam, "")
            if fixes_wrong_det:
                badge = f"Fix '{fixes_wrong_det}' → {CASE_LABELS_DE[target_case]} · Basis: {base_label}"
            else:
                badge = f"{CASE_LABELS_DE[target_case]} · Basis: {base_label}"

            variants.append(
                {
                    "phrase": phrase,
                    "lemma": lemma,
                    "base_article": base_label,
                    "gloss_en": f"({det_en}) {gloss_en}" if det_en else gloss_en,
                    "grammar_badge": badge,
                    "family_priority": 0.45 if idx == 0 else (0.25 if idx == 1 else 0.1),
                }
            )
        return variants

    def _evaluate_noun_with_prev_det(
        self,
        prev_det: dict[str, Any],
        noun_paradigm: dict[str, Any],
        lemma: str,
        typed_surface: str = "",
        typed_prefix: str = "",
    ) -> dict[str, Any]:
        """Check if the preceding article/possessive (and optional adjective) is valid for this noun in the sentence.
        Handles both Singular and Plural agreement (e.g. 'mit den Kind' -> Dativ Plural 'Kindern' is VALID!).
        """
        gender = noun_paradigm.get("gender") or "Masc"
        nom_pl = noun_paradigm.get("nom_pl") or "—"
        dat_pl = noun_paradigm.get("dat_pl") or "—"
        base_art = GENDER_ARTICLES.get(gender, "der")
        base_label = f"{base_art} {lemma}"

        det_low = prev_det.get("det_only_text", prev_det["det_text"]).lower()
        det_readings = [] if prev_det.get("is_accidental_pronoun") else DETERMINER_LOOKUP.get(det_low, [])
        allowed_cases = prev_det["allowed_cases"]

        # Determine if surface or prefix matches plural form
        explicit_plur = bool(
            typed_surface
            and nom_pl != "—"
            and (typed_surface.lower() == nom_pl.lower() or typed_surface.lower() == dat_pl.lower())
            and typed_surface.lower() != lemma.lower()
        )
        prefix_can_be_plur = bool(
            nom_pl != "—"
            and (nom_pl.lower() != lemma.lower() or "Gen" not in allowed_cases)
            and (
                not typed_prefix
                or matches_german_prefix(nom_pl, typed_prefix)
                or matches_german_prefix(dat_pl, typed_prefix)
            )
        )

        # Try matching determiner readings against Singular first (unless explicit_plur), then Plural if prefix fits!
        check_order = [("Plur", True), (gender, False)] if explicit_plur else [(gender, False), ("Plur", True)]
        matched_case: str | None = None
        is_plur = explicit_plur
        g_key = "Plur" if explicit_plur else gender

        for cand_g, cand_plur in check_order:
            if cand_plur and not prefix_can_be_plur:
                continue
            for r_case, r_g, _, _ in det_readings:
                if r_case in allowed_cases and r_g == cand_g:
                    matched_case = r_case
                    is_plur = cand_plur
                    g_key = cand_g
                    break
            if matched_case is not None:
                break

        # Also check adjective ending if an adjective stands between det and noun!
        adj_ok = True
        adj_lemma: str | None = None
        if prev_det.get("adj_text"):
            adj_raw = prev_det["adj_text"]
            morphs = self.lexicon.analyze_morphology(adj_raw)
            adj_m = [m for m in morphs if m["category"] == "ADJ"]
            adj_lemma = (adj_m[0]["lemma"] if adj_m else adj_raw).lower()
            if matched_case is not None:
                expected_adj = inflect_adjective(adj_lemma, matched_case, g_key, det_type=prev_det["det_kind"])
                if expected_adj.lower() != adj_raw.lower():
                    adj_ok = False

        if matched_case is not None and adj_ok:
            n_col = f"{matched_case.lower()}_{'pl' if is_plur else 'sg'}"
            inflected_noun = noun_paradigm.get(n_col)
            if not inflected_noun or inflected_noun == "—":
                inflected_noun = lemma
            num_lbl = "Plur" if is_plur else "Sing"
            return {
                "valid": True,
                "matched_case": matched_case,
                "is_plural": is_plur,
                "gender": gender,
                "base_article": base_label,
                "adj_lemma": adj_lemma,
                "inflected_noun": inflected_noun,
                "check_info": {
                    "status": "valid",
                    "det_text": prev_det["det_text"],
                    "span": prev_det["det_span"],
                    "noun_lemma": lemma,
                    "base_article": base_label,
                    "case": matched_case,
                    "case_label": CASE_LABELS_DE[matched_case],
                    "message": f"✓ '{prev_det['det_text']}' ist korrekt ({CASE_LABELS_DE[matched_case]} {num_lbl} · Basis: {base_label})",
                },
            }

        target_c = prev_det["primary_case"]
        return {
            "valid": False,
            "matched_case": target_c,
            "is_plural": is_plur,
            "gender": gender,
            "base_article": base_label,
            "adj_lemma": adj_lemma,
            "inflected_noun": noun_paradigm.get(f"{target_c.lower()}_{'pl' if is_plur else 'sg'}") or lemma,
            "check_info": {
                "status": "invalid",
                "det_text": prev_det["det_text"],
                "span": prev_det["det_span"],
                "noun_lemma": lemma,
                "base_article": base_label,
                "case": target_c,
                "case_label": CASE_LABELS_DE[target_c],
                "message": f"✗ '{prev_det['det_text']}' ist falsch für {base_label} im {CASE_LABELS_DE[target_c]} — Korrektur unten wählen",
            },
        }

    def _fits_slot(self, role: str, exp_case: str | None, word: str, pos: str, prefix: str) -> bool:
        """Strict grammar gate for lexicon-prefix and LM-proposed words (symbolic candidates bypass it).

        Prevents grammatically impossible words (verbs/adverbs/bare nouns after a preposition, English
        LM leakage, finite non-verbs right after the subject) from showing up in the dropdown.
        """
        wl = word.lower()
        lower_prefix = bool(prefix) and prefix[0].islower()
        if pos == "noun" and lower_prefix and role != "subject_start":
            return False  # a lowercase prefix cannot start a bare noun
        if role == "after_preposition" and exp_case:
            if pos == "noun":
                return True
            if wl in DETERMINER_LOOKUP:
                return any(r[0] == exp_case for r in DETERMINER_LOOKUP[wl])
            if pos in ("pron", "pronoun"):
                return any(pr.get(exp_case) == wl for pr in PRONOUN_PARADIGMS)
            if pos in ("num", "numeral"):
                return wl != "eins"
            if pos in ("adj", "adjective"):
                case_low = exp_case.lower()
                return any(
                    m["category"] == "ADJ" and m["case"] == case_low
                    for m in self.lexicon.analyze_morphology(word)
                )
            return False
        if role == "verb_object" and exp_case:
            if pos == "verb":
                return False
            if pos != "noun" and wl in DETERMINER_LOOKUP:
                ok_cases = {exp_case} | ({"Dat"} if exp_case == "Acc" else set())
                return any(r[0] in ok_cases for r in DETERMINER_LOOKUP[wl])
        if role in ("v2_finite_verb", "v2_finite_verb_any_person"):
            return pos == "verb"
        if role in ("satzklammer_pp2", "satzklammer_inf", "infinitive_after_zu", "nebensatz_final_verb") and pos == "noun":
            return False
        if role == "satzklammer_pp2" and pos == "verb":
            return any(m["category"] == "V" and m["tense"] == "ppast" for m in self.lexicon.analyze_morphology(word))
        return True

    def _collect_german_candidates(
        self,
        slot: dict[str, Any],
        ranker: Any,
        right_text: str,
    ) -> list[dict[str, Any]]:
        prefix: str = slot["current_prefix"]
        pfx_low = prefix.lower()
        role = slot["expected_role"]
        exp_case = slot.get("expected_case")
        exp_gender = slot.get("expected_gender")
        allowed_genders = slot.get("allowed_genders") or ([exp_gender] if exp_gender else [])
        exp_num = slot.get("expected_number")
        exp_vslot = slot.get("expected_verb_slot")
        det_type = slot.get("det_type", "definite")

        pool: dict[str, dict[str, Any]] = {}

        def _add(
            word: str,
            pos: str,
            gloss_en: str,
            grammar_badge: str,
            lemma: str = "",
            grammar_bonus: float = 0.0,
            lexical_prior: float = 0.0,
        ) -> None:
            if not word or word == "—":
                return
            if pfx_low and not matches_german_prefix(word, pfx_low):
                return
            if pfx_low and word.lower() == pfx_low and len(pfx_low) <= 3 and pos not in ("article", "pronoun", "preposition", "conjunction"):
                return
            # Capitalize sentence-initial tokens automatically
            if role == "subject_start" and _is_sentence_initial(slot["context_before_prefix"]):
                word = word[0].upper() + word[1:]
            if word in pool:
                if grammar_bonus > pool[word]["grammar_bonus"]:
                    pool[word]["grammar_bonus"] = grammar_bonus
                    pool[word]["grammar_badge"] = grammar_badge
                return
            pool[word] = {
                "word": word,
                "lemma": lemma or word,
                "pos": pos,
                "gloss_en": gloss_en,
                "grammar_badge": grammar_badge,
                "grammar_bonus": grammar_bonus,
                "lexical_prior": lexical_prior,
            }

        # -1. Comma Clause Connectors ('Ich lerne Deutsch, ___' -> weil, dass, aber, obwohl, wenn...)
        if role == "after_comma_clause_start":
            for conj, en_gl, c_note in COMMA_CONJUNCTIONS:
                _add(conj, "conjunction", en_gl, c_note, lemma=conj, grammar_bonus=3.8, lexical_prior=1.1)

        # -0.5. Subject-Verb Inversion ('Gestern habe ___' -> ich matched to 'habe'!)
        if role == "inverted_subject":
            inv_v = slot.get("inverted_verb") or ""
            matched_pro = FINITE_VERB_TO_SUBJECTS.get(inv_v, ["ich", "wir", "er", "sie", "du"])
            for p_w in matched_pro:
                _add(p_w, "pronoun", "Nominativ Subject (Inversion)", f"Subjekt · Nominativ (nach '{inv_v}')", lemma=p_w, grammar_bonus=4.2, lexical_prior=1.3)
            for det in resolve_determiner_candidates("Nom", None, prefix=prefix):
                _add(det["word"], "article", det["gloss_en"], f"Subjekt · Nominativ ({det['gender']})", lemma=det["lemma"], grammar_bonus=2.6, lexical_prior=0.9)

        # 0. Prepositions when editing mid-sentence before an already-present determiner (e.g., '___ dem Zug')
        if role == "preposition_before_np":
            allowed_p_cases = set(slot.get("allowed_prep_cases") or ["Dat", "Acc", "Gen"])
            for prep, (gov_c, note) in PREPOSITION_VALENCY.items():
                prep_cases = set(gov_c.split("|"))
                if prep_cases & allowed_p_cases:
                    _add(
                        prep,
                        "preposition",
                        note,
                        f"Präposition · +{gov_c}",
                        lemma=prep,
                        grammar_bonus=3.4,
                        lexical_prior=1.0,
                    )

        # 1. Articles / Determiners & Personal Pronouns when expecting a full NP (Subject, Preposition, Verb Object)
        if role in ("subject_start", "after_preposition", "verb_object", "predicate_nominal") and exp_case:
            g_target = "Plur" if exp_num == "Plur" else exp_gender
            for det in resolve_determiner_candidates(exp_case, g_target, prefix=prefix):
                _add(
                    det["word"],
                    "article",
                    det["gloss_en"],
                    f"{CASE_LABELS_DE[exp_case]} · {det['gender']}",
                    lemma=det["lemma"],
                    grammar_bonus=3.5 if g_target else 2.6,
                    lexical_prior=1.0,
                )
            if not exp_gender:  # Pronouns apply when not locked to an immediately following noun!
                for pr in PRONOUN_PARADIGMS:
                    p_form = pr.get(exp_case, "")
                    if p_form:
                        _add(
                            p_form,
                            "pronoun",
                            pr["en"],
                            f"Pronomen · {CASE_LABELS_DE[exp_case]} ({pr['person']})",
                            lemma=pr["Nom"],
                            grammar_bonus=2.5,
                            lexical_prior=0.9,
                        )

        # 2. Nouns + Inflected Adjectives after an Article / Contraction / Adjective!
        if role in ("noun_or_adj_after_det", "noun_after_adj") and exp_case:
            # When typing a lowercase prefix after a determiner ('ein neu', 'dem neu', 'dem alt'),
            # prioritize attributive adjectives FIRST so they are never truncated by the noun pool!
            if role == "noun_or_adj_after_det" and (prefix and prefix[0].islower()):
                adj_targets = (
                    ["Plur"]
                    if exp_num == "Plur"
                    else (allowed_genders if allowed_genders else ["Masc"])
                )
                decl_lbl = "schwach" if det_type == "definite" else ("gemischt" if det_type == "indefinite" else "stark")
                adj_pool: list[tuple[str, str]] = [
                    (ar["lemma"], ar["primary_gloss"])
                    for ar in self.lexicon.query_adjective_candidates(prefix, limit=10)
                ]
                for a_lem, a_en in COMMON_ADJECTIVES:
                    if not any(x[0] == a_lem for x in adj_pool):
                        adj_pool.append((a_lem, a_en))
                for adj_lemma, adj_en in adj_pool:
                    for tg in adj_targets:
                        inf_adj = inflect_adjective(adj_lemma, exp_case, tg, det_type=det_type)
                        _add(
                            inf_adj,
                            "adjective",
                            adj_en,
                            f"Adjektiv ({decl_lbl} · {CASE_LABELS_DE[exp_case]} {tg})",
                            lemma=adj_lemma,
                            grammar_bonus=4.2,
                            lexical_prior=1.0,
                        )

            genders_to_query = allowed_genders if allowed_genders else [None]
            per_g_limit = max(6, 12 // max(len(genders_to_query), 1))
            for g_q in genders_to_query:
                n_rows = self.lexicon.query_german_candidates(
                    prefix=prefix,
                    pos_filter="noun",
                    gram_case=exp_case,
                    gender=g_q,
                    number=exp_num,
                    limit=per_g_limit,
                )
                for r in n_rows:
                    art_nom = r.get("article") or "der"
                    _add(
                        r["form"],
                        "noun",
                        r["primary_gloss"],
                        f"{CASE_LABELS_DE[exp_case]} {r.get('number') or ''} · {art_nom} {r['lemma']}",
                        lemma=r["lemma"],
                        grammar_bonus=3.6 if not (prefix and prefix[0].islower()) else 2.2,
                        lexical_prior=min(1.5, math.log1p(int(r.get("sense_count") or 1)) * 0.4),
                    )
            if role == "noun_or_adj_after_det" and not (prefix and prefix[0].islower()):
                target_g = "Plur" if exp_num == "Plur" else (allowed_genders[0] if allowed_genders else "Masc")
                decl_lbl = "schwach" if det_type == "definite" else ("gemischt" if det_type == "indefinite" else "stark")
                for adj_lemma, adj_en in COMMON_ADJECTIVES:
                    inf_adj = inflect_adjective(adj_lemma, exp_case, target_g, det_type=det_type)
                    _add(
                        inf_adj,
                        "adjective",
                        adj_en,
                        f"Adjektiv ({decl_lbl} · {CASE_LABELS_DE[exp_case]} {target_g})",
                        lemma=adj_lemma,
                        grammar_bonus=2.8,
                        lexical_prior=0.8,
                    )

        # 3. Conjugated V2 Verb, Nebensatz Verb-Final, Infinitiv, or Partizip II (Satzklammer!)
        if exp_vslot:
            v_slots_to_query = slot.get("allowed_verb_slots") or [exp_vslot]
            if slot.get("also_allow_pp2") and "pp2" not in v_slots_to_query:
                v_slots_to_query = list(v_slots_to_query) + ["pp2"]
            aux_filt = slot.get("perf_aux_kind") if role == "satzklammer_pp2" else None

            slot_nice_map = {
                "inf": "Infinitiv (Satzklammer)",
                "pp2": f"Partizip II (Perfekt mit '{aux_filt}')" if aux_filt else "Partizip II (Satzklammer)",
                "pres_1sg": "Präsens 1.Sg (ich)",
                "pres_2sg": "Präsens 2.Sg (du)",
                "pres_3sg": "Präsens 3.Sg",
                "pres_1pl": "Präsens 1.Pl (wir)",
                "pres_2pl": "Präsens 2.Pl (ihr)",
                "pres_3pl": "Präsens 3.Pl (sie/Sie)",
            }

            for vs in v_slots_to_query:
                v_rows = self.lexicon.query_german_candidates(
                    prefix=prefix,
                    pos_filter="verb",
                    verb_slot=vs,
                    auxiliary_filter=(aux_filt if vs == "pp2" else None),
                    limit=18,
                )
                slot_nice = slot_nice_map.get(vs, vs)
                for r in v_rows:
                    val_badge = f" · +{r['valency']}" if r.get("valency") in ("Dat", "Gen", "Dat+Acc") else ""
                    core_boost = 0.6 if r["lemma"] in B1_CORE_LEMMAS else 0.0
                    base_b = (
                        3.7
                        if role in ("v2_finite_verb", "v2_finite_verb_any_person", "infinitive_after_zu", "satzklammer_pp2", "satzklammer_inf", "nebensatz_final_verb")
                        else 2.2
                    )
                    _add(
                        r["form"],
                        "verb",
                        r["primary_gloss"],
                        f"{slot_nice}{val_badge}",
                        lemma=r["lemma"],
                        grammar_bonus=base_b + core_boost,
                        lexical_prior=min(1.5, math.log1p(int(r.get("sense_count") or 1)) * 0.4),
                    )

            # Include auxiliaries, copulas & modals in V2 and Nebensatz Verb-Endstellung!
            if role in ("v2_finite_verb", "v2_finite_verb_any_person", "nebensatz_final_verb"):
                v2_helpers = {
                    "pres_1sg": [("bin", "sein", "am (copula / Perfekt)"), ("war", "sein", "was"), ("habe", "haben", "have"), ("bleibe", "bleiben", "stay"), ("kann", "können", "can"), ("möchte", "mögen", "would like to"), ("muss", "müssen", "must"), ("will", "wollen", "want to"), ("werde", "werden", "will / become")],
                    "pres_2sg": [("bist", "sein", "are"), ("warst", "sein", "were"), ("hast", "haben", "have"), ("kannst", "können", "can"), ("möchtest", "mögen", "would like to"), ("musst", "müssen", "must"), ("wirst", "werden", "will")],
                    "pres_3sg": [("ist", "sein", "is"), ("war", "sein", "was"), ("hat", "haben", "has"), ("bleibt", "bleiben", "stays"), ("kann", "können", "can"), ("möchte", "mögen", "would like to"), ("muss", "müssen", "must"), ("wird", "werden", "will / becomes")],
                    "pres_1pl": [("sind", "sein", "are"), ("waren", "sein", "were"), ("haben", "haben", "have"), ("können", "können", "can"), ("möchten", "mögen", "would like to"), ("müssen", "müssen", "must"), ("werden", "werden", "will")],
                    "pres_2pl": [("seid", "sein", "are"), ("habt", "haben", "have"), ("könnt", "können", "can"), ("müsst", "müssen", "must")],
                    "pres_3pl": [("sind", "sein", "are"), ("waren", "sein", "were"), ("haben", "haben", "have"), ("können", "können", "can"), ("müssen", "müssen", "must")],
                }
                for vs in v_slots_to_query:
                    if vs not in v2_helpers:
                        continue
                    slot_nice = slot_nice_map.get(vs, vs)
                    for wf, lem, gl in v2_helpers[vs]:
                        _add(wf, "verb", gl, f"Aux/Modal · {slot_nice}", lemma=lem, grammar_bonus=3.9, lexical_prior=1.3)

        # 4. General Prefix Completion from SQLite Lexicon when user is mid-word
        if prefix and len(pool) < 18 and role not in ("satzklammer_inf", "infinitive_after_zu"):
            gen_rows = self.lexicon.query_german_candidates(prefix=prefix, limit=16)
            for r in gen_rows:
                # Filter out nouns of incompatible gender/case right after an unambiguous determiner!
                if role in ("noun_or_adj_after_det", "noun_after_adj") and r["pos"] == "noun":
                    if exp_case and r.get("gram_case") and r["gram_case"] != exp_case:
                        continue
                    if allowed_genders and r.get("gender") and r["gender"] not in allowed_genders:
                        continue
                # In Nebensatz verb-final, avoid noise nouns when typing lowercase verb prefix
                if role == "nebensatz_final_verb" and r["pos"] == "noun" and prefix[0].islower():
                    continue
                if not self._fits_slot(role, exp_case, r["form"], r["pos"], prefix):
                    continue
                badge_bits = [r["pos"]]
                if r.get("gram_case"):
                    badge_bits.append(CASE_LABELS_DE.get(r["gram_case"], r["gram_case"]))
                if r.get("article"):
                    badge_bits.append(f"{r['article']} {r['lemma']}")
                _add(
                    r["form"],
                    r["pos"],
                    r["primary_gloss"],
                    " · ".join(badge_bits),
                    lemma=r["lemma"],
                    grammar_bonus=1.2,
                    lexical_prior=min(1.2, math.log1p(int(r.get("sense_count") or 1)) * 0.35),
                )

        # 5. Direct Neural LM Contextual Proposals (verified against symbolic grammar constraints!)
        if isinstance(ranker, MaskedGermanBertRanker):
            lm_props = ranker.propose_next_words(slot["context_before_prefix"], right_text, prefix=prefix, top_k=14)
        else:
            lm_props = ranker.propose_next_words(slot["context_before_prefix"], prefix=prefix, top_k=14)

        for lm_word, _ in lm_props:
            if lm_word in pool:
                pool[lm_word]["grammar_bonus"] += 0.6
                continue
            morphs = self.lexicon.analyze_morphology(lm_word)
            lm_low = lm_word.lower()
            if not morphs and lm_low not in DETERMINER_LOOKUP and lm_low not in PREPOSITION_VALENCY and not self.lexicon.get_full_paradigm(lm_word).get("found"):
                continue
            # Strict modal/zu Infinitiv enforcement: never suggest conjugated finite forms like 'mache'/'macht'!
            if role in ("satzklammer_inf", "infinitive_after_zu"):
                is_inf = any(m["category"] == "V" and m["lemma"].lower() == lm_word.lower() for m in morphs)
                if not is_inf:
                    continue
            # Strict Perfekt auxiliary enforcement ('bin ...' -> reject haben-only participles!)
            elif role == "satzklammer_pp2" and slot.get("perf_aux_kind"):
                is_pp = any(m["category"] == "V" and m["tense"] == "ppast" for m in morphs)
                if is_pp:
                    p_chk = self.lexicon.get_full_paradigm(lm_word, prefer_pos="verb")
                    aux_s = (p_chk.get("lexeme") or {}).get("auxiliary") or ""
                    if aux_s and slot["perf_aux_kind"] not in aux_s:
                        continue
            # Check symbolic compatibility when inside a strict determiner-noun slot!
            elif role in ("noun_or_adj_after_det", "noun_after_adj") and exp_case:
                c_low = exp_case.lower()
                g_low_set = {g.lower() for g in allowed_genders} if allowed_genders else set()
                compatible = False
                for m in morphs:
                    if m["category"] in ("NN", "ADJ"):
                        case_ok = (not m["case"]) or (m["case"] == c_low)
                        gen_ok = (not g_low_set) or (not m["gender"]) or (m["gender"] in g_low_set)
                        if case_ok and gen_ok:
                            compatible = True
                            break
                if not compatible:
                    continue
            elif role == "after_preposition" and exp_case:
                # Reject wrong-case articles proposed without checking preposition valency!
                if lm_word.lower() in DETERMINER_LOOKUP:
                    if not any(x[0] == exp_case for x in DETERMINER_LOOKUP[lm_word.lower()]):
                        continue

            # Fetch concise English gloss if available
            paradigm = self.lexicon.get_full_paradigm(lm_word)
            gloss = ""
            pos_tag = "word"
            lem = lm_word
            if paradigm.get("found"):
                if "lexeme" in paradigm:
                    gloss = paradigm["lexeme"].get("primary_gloss", "")
                    pos_tag = paradigm["lexeme"].get("pos", "word")
                    lem = paradigm["lexeme"].get("lemma", lm_word)
                elif paradigm.get("type") == "preposition":
                    gloss = paradigm.get("usage_note_en", "preposition")
                    pos_tag = "prep"
            if not self._fits_slot(role, exp_case, lm_word, pos_tag, prefix):
                continue
            _add(
                lm_word,
                pos_tag,
                gloss or "contextual suggestion",
                f"Context LM · {pos_tag}",
                lemma=lem,
                grammar_bonus=2.0,
                lexical_prior=0.8,
            )

        return list(pool.values())[:24]

    def suggest_german(
        self,
        text: str,
        cursor_pos: int | None = None,
        model: str = "qwen2.5-0.5b",
        limit: int = 8,
    ) -> dict[str, Any]:
        """Live German smart word/article/verb prompting while typing, including:
        - Live verification of preceding article/possessive when typing a noun (green if valid, red + fix options if wrong)
        - Multi-determiner contextual noun prompting ('das Auto', 'mein Auto', 'ein Auto' + 'Basis: das Auto') when typing a bare noun.
        """
        t0 = time.perf_counter()
        c_pos = len(text) if cursor_pos is None else max(0, min(len(text), cursor_pos))
        left_text = text[:c_pos]
        right_text = text[c_pos:]

        slot = self.slot_analyzer.analyze(left_text, right_text)
        ranker = self._get_ranker(model)
        prefix = slot["current_prefix"]
        prefix_len = len(prefix)
        default_replace_start = c_pos - prefix_len

        prev_det = self._extract_prev_det_context(slot["context_before_prefix"])
        prev_determiner_check: dict[str, Any] | None = None
        special_noun_items: list[dict[str, Any]] = []

        # Detect if user is typing a lowercase attributive adjective after a determiner (e.g. 'einen neu', 'dem alt', 'ein schoen')
        is_lowercase_adj_after_det = False
        if prev_det is not None and prefix and prefix[0].islower() and not prev_det.get("adj_text"):
            adj_hits = self.lexicon.query_adjective_candidates(prefix, limit=5)
            is_exact_core_noun = any(w.lower() == prefix.lower() for w in B1_CORE_LEMMAS if w[0].isupper())
            if adj_hits and not is_exact_core_noun:
                top_adj = adj_hits[0]["lemma"]
                if top_adj in B1_CORE_LEMMAS or len(top_adj) <= len(prefix) + 3:
                    is_lowercase_adj_after_det = True
                    # Validate that prev_det itself is compatible with the sentence's allowed case(s)
                    det_low = prev_det.get("det_only_text", prev_det["det_text"]).lower()
                    det_readings = DETERMINER_LOOKUP.get(det_low, [])
                    valid_det_cases = [r[0] for r in det_readings if r[0] in prev_det["allowed_cases"]]
                    if valid_det_cases:
                        c_ok = valid_det_cases[0]
                        prev_determiner_check = {
                            "status": "valid",
                            "det_text": prev_det["det_text"],
                            "span": prev_det["det_span"],
                            "noun_lemma": "",
                            "base_article": "",
                            "case": c_ok,
                            "case_label": CASE_LABELS_DE[c_ok],
                            "message": f"✓ '{prev_det['det_text']}' passt ({CASE_LABELS_DE[c_ok]}) — Adjektivendung wählen",
                        }

        # Check if user is typing a German noun prefix (e.g. 'Aut', 'Hund', 'Buech', lowercase 'aut', or 2-char core noun 'bu')
        non_noun_roles = {
            "v2_finite_verb",
            "v2_finite_verb_any_person",
            "inverted_subject",
            "nebensatz_final_verb",
            "infinitive_after_zu",
            "satzklammer_pp2",
            "satzklammer_inf",
            "preposition_before_np",
            "after_comma_clause_start",
        }
        pfx_low_clean = prefix.lower()
        is_likely_noun_typing = bool(
            prefix
            and not is_lowercase_adj_after_det
            and slot["expected_role"] not in non_noun_roles
            and (
                (prefix[0].isupper() and len(prefix) >= 2)
                or (
                    len(prefix) >= 3
                    and pfx_low_clean not in DETERMINER_LOOKUP
                    and pfx_low_clean not in PREPOSITION_VALENCY
                    and pfx_low_clean not in ASCII_PREP_ALIASES
                )
                or (
                    len(prefix) == 2
                    and prev_det is None
                    and pfx_low_clean not in DETERMINER_LOOKUP
                    and pfx_low_clean not in PREPOSITION_VALENCY
                    and pfx_low_clean not in {"de", "di", "da", "ei", "me", "se", "un", "ih", "zu", "in", "im", "an", "am", "au", "mi", "vo", "be", "na", "fü", "fu", "üb", "ue"}
                    and slot["expected_role"] in ("verb_object", "after_preposition", "subject_start", "predicate_nominal")
                )
            )
        )

        if is_likely_noun_typing:
            raw_noun_hits = self.lexicon.query_german_candidates(prefix=prefix, pos_filter="noun", limit=18)
            noun_lemmas: list[dict[str, Any]] = []
            seen_n_lemmas: set[str] = set()
            for nh in raw_noun_hits:
                if len(prefix) == 2 and prefix[0].islower() and nh["lemma"] not in B1_CORE_LEMMAS:
                    continue
                if nh["lemma"] not in seen_n_lemmas:
                    seen_n_lemmas.add(nh["lemma"])
                    noun_lemmas.append(nh)
                if len(noun_lemmas) >= 4:
                    break

            if noun_lemmas:
                if prev_det is not None:
                    # CASE A: User already wrote a preceding article/possessive (e.g. 'das Aut', 'der Aut', 'mit den Kind')!
                    for n_idx, nh in enumerate(noun_lemmas):
                        p_full = self.lexicon.get_full_paradigm(nh["lemma"], prefer_pos="noun")
                        np_info = p_full.get("noun_paradigm")
                        if not np_info:
                            continue
                        eval_res = self._evaluate_noun_with_prev_det(
                            prev_det,
                            np_info,
                            nh["lemma"],
                            typed_surface=nh["form"],
                            typed_prefix=prefix,
                        )
                        if eval_res["valid"]:
                            num_lbl = "Plur" if eval_res["is_plural"] else "Sing"
                            special_noun_items.append(
                                {
                                    "word": eval_res["inflected_noun"],
                                    "score_left_ctx": slot["context_before_prefix"],
                                    "replace_range": [default_replace_start, c_pos],
                                    "_det_check": eval_res["check_info"],
                                    "lemma": nh["lemma"],
                                    "base_article": eval_res["base_article"],
                                    "pos": "noun",
                                    "gloss_en": nh["primary_gloss"],
                                    "grammar_badge": f"✓ {prev_det['det_text']} {eval_res['inflected_noun']} ({CASE_LABELS_DE[eval_res['matched_case']]} {num_lbl} · Basis: {eval_res['base_article']})",
                                    "grammar_bonus": 4.6 - (0.25 * n_idx),
                                    "lexical_prior": min(1.5, math.log1p(int(nh.get("sense_count") or 1)) * 0.4),
                                }
                            )
                        else:
                            base_fams = self._preferred_determiner_families(
                                slot.get("clause_words_lower") or [],
                                is_plural=eval_res["is_plural"],
                            )
                            ordered_fams = [prev_det["det_family"]] + [f for f in base_fams if f != prev_det["det_family"]]
                            fixes = self._build_contextual_np_variants(
                                noun_paradigm=np_info,
                                lemma=nh["lemma"],
                                gloss_en=nh["primary_gloss"],
                                target_case=eval_res["matched_case"],
                                is_plural=eval_res["is_plural"],
                                is_sentence_start=prev_det["is_clause_start"],
                                det_families=ordered_fams[:4],
                                adj_lemma=eval_res["adj_lemma"],
                                fixes_wrong_det=prev_det["det_text"],
                            )
                            for v in fixes:
                                special_noun_items.append(
                                    {
                                        "word": v["phrase"],
                                        "score_left_ctx": prev_det["context_before_det"],
                                        "replace_range": [prev_det["det_span"][0], c_pos],
                                        "_det_check": eval_res["check_info"],
                                        "lemma": nh["lemma"],
                                        "base_article": v["base_article"],
                                        "pos": "noun_phrase",
                                        "gloss_en": v["gloss_en"],
                                        "grammar_badge": v["grammar_badge"],
                                        "grammar_bonus": 4.6 + v["family_priority"] - (0.3 * n_idx),
                                        "lexical_prior": min(1.5, math.log1p(int(nh.get("sense_count") or 1)) * 0.4),
                                    }
                                )

                else:
                    # CASE B: User is typing a bare noun ('Aut' in 'Ich kaufe Aut' or 'mit Aut' or 'Aut ist schnell' or 'Ich lese bu')
                    # -> Prompt 'das Auto', 'mein Auto', 'ein Auto' in the exact sentence case alongside 'Basis: das Auto'!
                    target_case = slot.get("expected_case") or "Nom"
                    is_sent_start = _is_sentence_initial(slot["context_before_prefix"])
                    # Detect plural quantifier immediately before the bare noun (e.g. 'viele Buech' -> 'Bücher'!)
                    clause_w_l = slot.get("clause_words_lower") or []
                    after_plural_quant = bool(clause_w_l and clause_w_l[-1] in {"viele", "alle", "beide", "einige", "wenige", "mehrere", "manche", "zwei", "drei", "vier", "fünf", "sechs", "zehn"})
                    for n_idx, nh in enumerate(noun_lemmas[:3]):
                        p_full = self.lexicon.get_full_paradigm(nh["lemma"], prefer_pos="noun")
                        np_info = p_full.get("noun_paradigm")
                        if not np_info:
                            continue
                        nom_pl = np_info.get("nom_pl") or "—"
                        dat_pl = np_info.get("dat_pl") or "—"
                        is_plur = bool(
                            nom_pl != "—"
                            and (
                                after_plural_quant
                                or (
                                    nh["form"] in (nom_pl, dat_pl)
                                    and nh["form"] != np_info.get("nom_sg")
                                )
                            )
                        )
                        if after_plural_quant and is_plur:
                            # After 'viele / alle / zwei', suggest the inflected plural noun directly (no extra 'die'!)
                            pl_form = np_info.get(f"{target_case.lower()}_pl") or nom_pl
                            base_art = f"{GENDER_ARTICLES.get(np_info['gender'], 'der')} {nh['lemma']}"
                            special_noun_items.append(
                                {
                                    "word": pl_form,
                                    "score_left_ctx": slot["context_before_prefix"],
                                    "replace_range": [default_replace_start, c_pos],
                                    "lemma": nh["lemma"],
                                    "base_article": base_art,
                                    "pos": "noun",
                                    "gloss_en": nh["primary_gloss"],
                                    "grammar_badge": f"Plural ({CASE_LABELS_DE[target_case]}) · Basis: {base_art}",
                                    "grammar_bonus": 5.5 - (0.3 * n_idx),
                                    "lexical_prior": min(1.5, math.log1p(int(nh.get("sense_count") or 1)) * 0.4),
                                }
                            )
                            continue
                        fams = self._preferred_determiner_families(clause_w_l, is_plural=is_plur)
                        np_variants = self._build_contextual_np_variants(
                            noun_paradigm=np_info,
                            lemma=nh["lemma"],
                            gloss_en=nh["primary_gloss"],
                            target_case=target_case,
                            is_plural=is_plur,
                            is_sentence_start=is_sent_start,
                            det_families=fams[:4],
                        )
                        for v in np_variants:
                            special_noun_items.append(
                                {
                                    "word": v["phrase"],
                                    "score_left_ctx": slot["context_before_prefix"],
                                    "replace_range": [default_replace_start, c_pos],
                                    "lemma": nh["lemma"],
                                    "base_article": v["base_article"],
                                    "pos": "noun_phrase",
                                    "gloss_en": v["gloss_en"],
                                    "grammar_badge": v["grammar_badge"],
                                    "grammar_bonus": 5.4 + v["family_priority"] - (0.3 * n_idx),
                                    "lexical_prior": min(1.5, math.log1p(int(nh.get("sense_count") or 1)) * 0.4),
                                }
                            )

        candidates = self._collect_german_candidates(slot, ranker, right_text)

        # Score standard candidates against context_before_prefix, and any det-replacing NP fixes against context_before_det
        by_ctx: dict[str, list[str]] = {}
        for c in candidates:
            by_ctx.setdefault(slot["context_before_prefix"], []).append(c["word"])
        for sp in special_noun_items:
            by_ctx.setdefault(sp["score_left_ctx"], []).append(sp["word"])

        lm_scores_by_ctx: dict[str, dict[str, float]] = {}
        for ctx_str, w_list in by_ctx.items():
            dedup_w = list(dict.fromkeys(w_list))
            lm_scores_by_ctx[ctx_str] = ranker.score_candidates(ctx_str, dedup_w, right_text)

        ranked_map: dict[tuple[str, int, int], dict[str, Any]] = {}

        for sp in special_noun_items:
            lm_lp = lm_scores_by_ctx.get(sp["score_left_ctx"], {}).get(sp["word"], -11.0)
            total_score = lm_lp + sp["grammar_bonus"] + (0.35 * sp["lexical_prior"])
            rr = sp["replace_range"]
            key = (sp["word"], rr[0], rr[1])
            ranked_map[key] = {
                "insert_text": sp["word"],
                "display_word": sp["word"],
                "replace_range": rr,
                "_det_check": sp.get("_det_check"),
                "lemma": sp["lemma"],
                "base_article": sp.get("base_article"),
                "pos": sp["pos"],
                "gloss_en": sp["gloss_en"],
                "grammar_badge": sp["grammar_badge"],
                "lm_logprob": round(lm_lp, 3),
                "grammar_bonus": round(sp["grammar_bonus"], 2),
                "score": round(total_score, 3),
            }

        # Determine prev_determiner_check from the highest-scoring noun candidate (if not already set by adj check)
        if prev_determiner_check is None and ranked_map:
            best_sp = max(ranked_map.values(), key=lambda x: x["score"])
            if best_sp.get("_det_check") is not None:
                prev_determiner_check = best_sp["_det_check"]

        # Suppress bare singular countable nouns when we already generated full Artikel/Possessiv + Nomen options!
        generated_np_lemmas = {sp["lemma"] for sp in special_noun_items if sp["pos"] == "noun_phrase"}
        suppress_bare_invalid_noun = bool(prev_determiner_check and prev_determiner_check["status"] == "invalid")
        for c in candidates:
            if suppress_bare_invalid_noun and c["pos"] == "noun":
                continue
            if c["pos"] == "noun" and c["lemma"] in generated_np_lemmas and prev_det is None:
                continue
            lm_lp = lm_scores_by_ctx.get(slot["context_before_prefix"], {}).get(c["word"], -12.0)
            total_score = lm_lp + c["grammar_bonus"] + (0.35 * c["lexical_prior"])
            rr = [default_replace_start, c_pos]
            key = (c["word"], rr[0], rr[1])
            if key not in ranked_map or total_score > ranked_map[key]["score"]:
                ranked_map[key] = {
                    "insert_text": c["word"],
                    "display_word": c["word"],
                    "replace_range": rr,
                    "lemma": c["lemma"],
                    "base_article": None,
                    "pos": c["pos"],
                    "gloss_en": c["gloss_en"],
                    "grammar_badge": c["grammar_badge"],
                    "lm_logprob": round(lm_lp, 3),
                    "grammar_bonus": round(c["grammar_bonus"], 2),
                    "score": round(total_score, 3),
                }

        ranked = sorted(ranked_map.values(), key=lambda x: x["score"], reverse=True)
        # Caret inside a word ('ein|er'): replace the whole word, not just the part left of the caret
        word_end = c_pos + (len(_WORD_TAIL_RE.match(right_text).group(0)) if prefix else 0)
        for item in ranked:
            item.pop("_det_check", None)
            item["replace_range"] = [item["replace_range"][0], max(item["replace_range"][1], word_end)]
        top_replace_range = ranked[0]["replace_range"] if ranked else [default_replace_start, c_pos]

        return {
            "mode": "german",
            "model": ranker.model_name,
            "device": ranker.device,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "replace_range": top_replace_range,
            "current_prefix": prefix,
            "prev_determiner_check": prev_determiner_check,
            "slot": {
                "expected_role": slot["expected_role"],
                "expected_case": slot["expected_case"],
                "expected_case_label": CASE_LABELS_DE.get(slot["expected_case"] or "", None),
                "expected_gender": slot["expected_gender"],
                "expected_number": slot["expected_number"],
                "expected_verb_slot": slot["expected_verb_slot"],
                "reason": slot["slot_reason"],
            },
            "suggestions": ranked[:limit],
        }

    def suggest_from_english(
        self,
        english_query: str,
        text: str = "",
        cursor_pos: int | None = None,
        model: str = "qwen2.5-0.5b",
        limit: int = 8,
    ) -> dict[str, Any]:
        """Tab-triggered English->German lookup:
        - Finds German words matching the English meaning + explanations
        - Checks any preceding article/possessive (highlighting green if valid, or replacing wrong article if invalid)
        - For nouns without a preceding article, prompts context-ranked 'das Auto' / 'mein Auto' / 'ein Auto'
          in the exact sentence case alongside the basic 'der / die / das' gender!
        """
        t0 = time.perf_counter()
        c_pos = len(text) if cursor_pos is None else max(0, min(len(text), cursor_pos))
        left_text = text[:c_pos]
        right_text = text[c_pos:]

        slot = self.slot_analyzer.analyze(left_text, right_text)
        match = self.english_matcher.search(english_query, limit=16)
        lex_hits = match["hits"]
        matcher_info = {key: match[key] for key in ("corrected_query", "changes", "sources", "index_status")}
        if not lex_hits:
            return {
                "mode": "english",
                "english_query": english_query,
                "model": model,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "replace_range": [c_pos, c_pos],
                "prev_determiner_check": None,
                "slot": {"reason": slot["slot_reason"], "expected_case": slot["expected_case"]},
                "matcher": matcher_info,
                "suggestions": [],
            }

        ranker = self._get_ranker(model)
        prepared: list[dict[str, Any]] = []
        role = slot["expected_role"]
        exp_case = slot.get("expected_case")
        exp_gender = slot.get("expected_gender")
        exp_num = slot.get("expected_number")
        exp_vslot = slot.get("expected_verb_slot")
        det_type = slot.get("det_type", "definite")

        prev_det = self._extract_prev_det_context(left_text)
        prev_determiner_check: dict[str, Any] | None = None
        is_sent_start = _is_sentence_initial(left_text)

        noun_rank_counter = 0
        for hit in lex_hits:
            lexical_bonus = (2.2 if hit["lexical_match_tier"] == 0 else (1.2 if hit["lexical_match_tier"] == 1 else 0.0)) + min(
                1.4, math.log1p(hit["sense_count"]) * 0.35
            ) + float(hit.get("match_bonus", 0.0))

            # Specialized multi-determiner & prev-article verification path for NOUNS!
            if hit["pos"] == "noun" and hit.get("noun_forms"):
                np_info = hit["noun_forms"]
                noun_rank_counter += 1

                if prev_det is not None:
                    eval_res = self._evaluate_noun_with_prev_det(prev_det, np_info, hit["lemma"])

                    if eval_res["valid"]:
                        prepared.append(
                            {
                                "insert_text": eval_res["inflected_noun"],
                                "display_word": eval_res["inflected_noun"],
                                "replace_range": [c_pos, c_pos],
                                "score_left_ctx": left_text,
                                "_det_check": eval_res["check_info"],
                                "lemma": hit["lemma"],
                                "base_article": eval_res["base_article"],
                                "article": hit.get("article"),
                                "pos": "noun",
                                "valency": None,
                                "gloss_en": hit["gloss_en"],
                                "all_glosses": hit.get("all_glosses", [hit["gloss_en"]]),
                                "grammar_badge": f"✓ {prev_det['det_text']} {eval_res['inflected_noun']} ({CASE_LABELS_DE[eval_res['matched_case']]} · Basis: {eval_res['base_article']})",
                                "pos_bonus": 3.2,
                                "lexical_bonus": lexical_bonus,
                            }
                        )
                    else:
                        base_fams = self._preferred_determiner_families(slot.get("clause_words_lower") or [], is_plural=False)
                        ordered_fams = [prev_det["det_family"]] + [f for f in base_fams if f != prev_det["det_family"]]
                        fixes = self._build_contextual_np_variants(
                            noun_paradigm=np_info,
                            lemma=hit["lemma"],
                            gloss_en=hit["gloss_en"],
                            target_case=eval_res["matched_case"],
                            is_plural=False,
                            is_sentence_start=prev_det["is_clause_start"],
                            det_families=ordered_fams[: (3 if noun_rank_counter <= 2 else 1)],
                            adj_lemma=eval_res["adj_lemma"],
                            fixes_wrong_det=prev_det["det_text"],
                        )
                        for v in fixes:
                            prepared.append(
                                {
                                    "insert_text": v["phrase"],
                                    "display_word": v["phrase"],
                                    "replace_range": [prev_det["det_span"][0], c_pos],
                                    "score_left_ctx": prev_det["context_before_det"],
                                    "_det_check": eval_res["check_info"],
                                    "lemma": hit["lemma"],
                                    "base_article": v["base_article"],
                                    "article": hit.get("article"),
                                    "pos": "noun_phrase",
                                    "valency": None,
                                    "gloss_en": v["gloss_en"],
                                    "all_glosses": hit.get("all_glosses", [hit["gloss_en"]]),
                                    "grammar_badge": v["grammar_badge"],
                                    "pos_bonus": 3.1 + v["family_priority"],
                                    "lexical_bonus": lexical_bonus,
                                }
                            )
                    continue

                # No preceding determiner -> generate 'das Auto', 'mein Auto', 'ein Auto' in target case for top nouns!
                if role not in ("v2_finite_verb", "infinitive_after_zu", "satzklammer_pp2", "satzklammer_inf"):
                    target_case = exp_case or "Nom"
                    fams = self._preferred_determiner_families(slot.get("clause_words_lower") or [], is_plural=(exp_num == "Plur"))
                    np_variants = self._build_contextual_np_variants(
                        noun_paradigm=np_info,
                        lemma=hit["lemma"],
                        gloss_en=hit["gloss_en"],
                        target_case=target_case,
                        is_plural=(exp_num == "Plur"),
                        is_sentence_start=is_sent_start,
                        det_families=fams[: (3 if noun_rank_counter <= 3 else 1)],
                    )
                    for v in np_variants:
                        prepared.append(
                            {
                                "insert_text": v["phrase"],
                                "display_word": v["phrase"],
                                "replace_range": [c_pos, c_pos],
                                "score_left_ctx": left_text,
                                "lemma": hit["lemma"],
                                "base_article": v["base_article"],
                                "article": hit.get("article"),
                                "pos": "noun_phrase",
                                "valency": None,
                                "gloss_en": v["gloss_en"],
                                "all_glosses": hit.get("all_glosses", [hit["gloss_en"]]),
                                "grammar_badge": v["grammar_badge"],
                                "pos_bonus": 2.4 + v["family_priority"],
                                "lexical_bonus": lexical_bonus,
                            }
                        )
                    continue

            # Non-noun lexemes (verbs, adjectives, adverbs, prepositions...)
            allowed_g_list = slot.get("allowed_genders") or []
            fallback_g = exp_gender or (allowed_g_list[0] if allowed_g_list else "Masc")
            insert_word, form_badge = self.lexicon.inflect_lexeme_for_slot(
                hit,
                expected_case=exp_case,
                expected_number=exp_num,
                expected_gender=fallback_g,
                expected_verb_slot=exp_vslot,
                det_type=det_type if det_type != "none" else "strong",
                include_article=False,
            )
            if is_sent_start and insert_word:
                insert_word = insert_word[0].upper() + insert_word[1:]

            pos_bonus = 0.0
            if role in ("v2_finite_verb", "infinitive_after_zu", "satzklammer_pp2", "satzklammer_inf") and hit["pos"] == "verb":
                pos_bonus = 3.2
            elif role in ("noun_or_adj_after_det", "noun_after_adj") and hit["pos"] == "adj":
                pos_bonus = 2.6

            prepared.append(
                {
                    "insert_text": insert_word,
                    "display_word": insert_word,
                    "replace_range": [c_pos, c_pos],
                    "score_left_ctx": left_text,
                    "lemma": hit["lemma"],
                    "base_article": f"{hit['article']} {hit['lemma']}" if hit.get("article") else None,
                    "article": hit.get("article"),
                    "pos": hit["pos"],
                    "valency": hit.get("valency"),
                    "gloss_en": hit["gloss_en"],
                    "all_glosses": hit.get("all_glosses", [hit["gloss_en"]]),
                    "grammar_badge": form_badge,
                    "pos_bonus": pos_bonus,
                    "lexical_bonus": lexical_bonus,
                }
            )

        by_ctx: dict[str, list[str]] = {}
        for p in prepared:
            by_ctx.setdefault(p["score_left_ctx"], []).append(p["insert_text"])

        lm_scores_by_ctx: dict[str, dict[str, float]] = {}
        for ctx_s, c_list in by_ctx.items():
            lm_scores_by_ctx[ctx_s] = ranker.score_candidates(ctx_s, list(dict.fromkeys(c_list)), right_text)

        for p in prepared:
            lp = lm_scores_by_ctx.get(p["score_left_ctx"], {}).get(p["insert_text"], -12.0)
            p["lm_logprob"] = round(lp, 3)
            p["score"] = round(lp + p["pos_bonus"] + p["lexical_bonus"], 3)
            p.pop("score_left_ctx", None)

        prepared.sort(key=lambda x: x["score"], reverse=True)
        for p in prepared:
            dc = p.pop("_det_check", None)
            if prev_determiner_check is None and dc is not None:
                prev_determiner_check = dc
        top_rr = prepared[0]["replace_range"] if prepared else [c_pos, c_pos]

        return {
            "mode": "english",
            "english_query": english_query,
            "model": ranker.model_name,
            "device": ranker.device,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "replace_range": top_rr,
            "prev_determiner_check": prev_determiner_check,
            "matcher": matcher_info,
            "slot": {
                "expected_role": slot["expected_role"],
                "expected_case": exp_case,
                "expected_case_label": CASE_LABELS_DE.get(exp_case or "", None),
                "expected_verb_slot": exp_vslot,
                "reason": slot["slot_reason"],
            },
            "suggestions": prepared[:limit],
        }

    def compare_models(
        self,
        text: str,
        cursor_pos: int | None = None,
        english_query: str | None = None,
        limit: int = 6,
    ) -> dict[str, Any]:
        """Run both `qwen2.5-0.5b` (Causal LM) and `german-bert` (Bidirectional Masked LM) side by side."""
        if english_query and english_query.strip():
            qwen_res = self.suggest_from_english(english_query, text=text, cursor_pos=cursor_pos, model="qwen2.5-0.5b", limit=limit)
            bert_res = self.suggest_from_english(english_query, text=text, cursor_pos=cursor_pos, model="german-bert", limit=limit)
        else:
            qwen_res = self.suggest_german(text=text, cursor_pos=cursor_pos, model="qwen2.5-0.5b", limit=limit)
            bert_res = self.suggest_german(text=text, cursor_pos=cursor_pos, model="german-bert", limit=limit)

        q_words = [s["insert_text"] for s in qwen_res["suggestions"]]
        b_words = [s["insert_text"] for s in bert_res["suggestions"]]
        overlap = sorted(set(q_words) & set(b_words))

        return {
            "mode": "english" if (english_query and english_query.strip()) else "german",
            "text": text,
            "cursor_pos": cursor_pos,
            "english_query": english_query,
            "slot": qwen_res["slot"],
            "qwen2_5_0_5b": qwen_res,
            "german_bert": bert_res,
            "comparison_summary": {
                "qwen_latency_ms": qwen_res["latency_ms"],
                "bert_latency_ms": bert_res["latency_ms"],
                "qwen_top1": q_words[0] if q_words else None,
                "bert_top1": b_words[0] if b_words else None,
                "top1_agree": (q_words[0] == b_words[0]) if (q_words and b_words) else False,
                "top_k_overlap": overlap,
            },
        }
