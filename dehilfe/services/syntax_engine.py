"""Dual German Syntactic Constituent & Morphological Case Recognition Engines.

Implements and compares two Computational Linguistics pipelines behind one unified schema:
  1. `spacy_valency`: spaCy (`de_core_news_lg`, TIGER dependency labels + Morphologizer)
     enriched with DEMorphy + German Preposition/Contraction/Verb Valency disambiguation.
  2. `stanza_valency`: Stanford Stanza (`de`, neural Multi-Word Token splitter + Universal Dependencies v2)
     enriched with German Preposition/Contraction/Verb Valency disambiguation.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from dehilfe.services.text_utils import ResultCache

import spacy
import stanza
import torch

from dehilfe.services.paradigms import (
    CASE_LABELS_DE,
    CONTRACTIONS,
    COPULA_VERBS,
    DATIVE_VERBS,
    GENITIVE_VERBS,
    PREPOSITION_VALENCY,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STANZA_CACHE_DIR = REPO_ROOT / ".cache" / "stanza"

UPOS_FRIENDLY = {
    "DET": "article",
    "NOUN": "noun",
    "PROPN": "noun",
    "PRON": "pronoun",
    "VERB": "verb",
    "AUX": "verb",
    "ADJ": "adjective",
    "ADP": "preposition",
    "ADV": "adverb",
    "CCONJ": "conjunction",
    "SCONJ": "conjunction",
    "PART": "particle",
    "NUM": "numeral",
    "INTJ": "interjection",
    "PUNCT": "punct",
}

CONSTITUENT_LABELS = {
    "subject": "Subjekt (Subject)",
    "direct_object": "Akkusativobjekt (Direct Object)",
    "indirect_object": "Dativobjekt (Indirect Object)",
    "genitive_phrase": "Genitivattribut / -objekt (Genitive)",
    "predicate_nominal": "Prädikativ (Predicate Nominal)",
    "verb_complex": "Prädikat / Satzklammer (Verb Complex)",
    "prepositional_phrase": "Präpositionalphrase (Prep. Phrase)",
    "adverbial": "Adverbial (Adverbial)",
    "other": "Sonstiges / Struktur",
}


def _first_feat(feat_dict: dict[str, str], key: str) -> str | None:
    val = feat_dict.get(key)
    if not val:
        return None
    return val.split(",")[0]


def _parse_morph_str(morph_str: str) -> dict[str, str]:
    if not morph_str:
        return {}
    out: dict[str, str] = {}
    for pair in morph_str.split("|"):
        if "=" in pair:
            k, v = pair.split("=", 1)
            out[k] = v
    return out


def _apply_valency_refinement(
    tokens: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Refine syncretic German cases using Preposition/Contraction governance & Verb Valenz."""
    by_id = {t["id"]: t for t in tokens}

    for tok in tokens:
        low = tok["text"].lower()

        # 1. Explicit contraction annotation (im -> in + dem, ins -> in + das, zur -> zu + der, ...)
        if low in CONTRACTIONS:
            c_info = CONTRACTIONS[low]
            tok["contraction"] = f"{c_info['prep']} + {c_info['art']}"
            tok["gram_case"] = tok["gram_case"] or c_info["case"]
            tok["constituent"] = "prepositional_phrase"

        # 2. Check ancestor chain for prepositional phrase, genitive modifier, or object role
        cur = tok
        visited: set[int] = set()
        governing_prep: dict[str, Any] | None = None
        np_role_ancestor: dict[str, Any] | None = None

        while cur and cur["id"] not in visited:
            visited.add(cur["id"])
            if cur["pos"] == "preposition" or cur["text"].lower() in CONTRACTIONS:
                governing_prep = cur
                break
            if cur["constituent"] in (
                "subject",
                "direct_object",
                "indirect_object",
                "genitive_phrase",
                "predicate_nominal",
                "prepositional_phrase",
            ) and np_role_ancestor is None:
                np_role_ancestor = cur
            head_id = cur.get("head_id")
            if not head_id or head_id == cur["id"]:
                break
            cur = by_id.get(head_id)

        # In UD (Stanza), `case` preposition is a child (`dep_label == "case"`) of the noun rather than its head!
        # (Whereas in TIGER/spaCy, `mnr` is a post-nominal PP modifier and must NOT overwrite the matrix noun's case.)
        if governing_prep is None and tok["pos"] in ("noun", "pronoun", "article", "adjective"):
            noun_head = tok if tok["pos"] in ("noun", "pronoun") else by_id.get(tok.get("head_id", -1))
            if noun_head:
                for child in tokens:
                    if child.get("head_id") == noun_head["id"] and child["dep_label"] == "case":
                        governing_prep = child
                        break

        if governing_prep is not None and tok["pos"] in ("article", "adjective", "noun", "pronoun", "preposition"):
            tok["constituent"] = "prepositional_phrase"
            prep_low = governing_prep["text"].lower()
            if prep_low in CONTRACTIONS:
                forced_case = CONTRACTIONS[prep_low]["case"]
                if tok["pos"] != "preposition" or prep_low in CONTRACTIONS:
                    tok["gram_case"] = forced_case
                tok["governance_reason"] = f"contraction '{governing_prep['text']}' ({CONTRACTIONS[prep_low]['prep']} + {CONTRACTIONS[prep_low]['art']}) -> {CASE_LABELS_DE[forced_case]}"
            elif prep_low in PREPOSITION_VALENCY:
                gov_cases, _ = PREPOSITION_VALENCY[prep_low]
                if "|" not in gov_cases and tok["pos"] in ("article", "adjective", "noun", "pronoun"):
                    tok["gram_case"] = gov_cases
                    tok["governance_reason"] = f"preposition '{governing_prep['text']}' governs {CASE_LABELS_DE[gov_cases]}"
                elif "|" in gov_cases and tok["gram_case"] in ("Dat", "Acc"):
                    tok["governance_reason"] = (
                        f"two-way preposition '{governing_prep['text']}' ({CASE_LABELS_DE[tok['gram_case']]})"
                    )
        elif np_role_ancestor is not None and tok["constituent"] == "other" and tok["pos"] in ("article", "adjective", "noun", "numeral"):
            tok["constituent"] = np_role_ancestor["constituent"]

        # 3. Verb Valenz check on verbal arguments (e.g. helfen/danken/folgen -> Dativobjekt)
        head_tok = by_id.get(tok.get("head_id", -1))
        if head_tok and head_tok["pos"] == "verb" and tok["constituent"] in ("direct_object", "indirect_object"):
            v_lemma = (head_tok.get("lemma") or head_tok["text"]).lower()
            if v_lemma in DATIVE_VERBS:
                tok["constituent"] = "indirect_object"
                if tok["pos"] in ("noun", "pronoun"):
                    tok["gram_case"] = "Dat"
                tok["governance_reason"] = f"verb '{v_lemma}' governs Dativ"
            elif v_lemma in GENITIVE_VERBS:
                tok["constituent"] = "genitive_phrase"
                if tok["pos"] in ("noun", "pronoun"):
                    tok["gram_case"] = "Gen"
                tok["governance_reason"] = f"verb '{v_lemma}' governs Genitiv"
            elif v_lemma in COPULA_VERBS and tok["gram_case"] == "Nom":
                tok["constituent"] = "predicate_nominal"

    # Second pass: propagate disambiguated noun head case/constituent down to its determiner & adjectives
    for tok in tokens:
        if tok["pos"] in ("article", "adjective"):
            head_tok = by_id.get(tok.get("head_id", -1))
            if head_tok and head_tok["pos"] in ("noun", "pronoun"):
                if tok["constituent"] == "other" or head_tok["constituent"] != "other":
                    tok["constituent"] = head_tok["constituent"]
                if head_tok.get("gram_case") and head_tok.get("governance_reason") and tok["gram_case"] != head_tok["gram_case"]:
                    # Do not overwrite a genitive attribute determiner inside another NP
                    if tok["dep_label"] not in ("ag", "nmod"):
                        tok["gram_case"] = head_tok["gram_case"]
                        tok["governance_reason"] = head_tok["governance_reason"]

    # Build human-readable grammatical explanation per token
    for tok in tokens:
        c_code = tok.get("gram_case")
        tok["case_label"] = CASE_LABELS_DE.get(c_code, None) if c_code else None
        tok["constituent_label"] = CONSTITUENT_LABELS.get(tok["constituent"], tok["constituent"])

        parts: list[str] = [tok["pos"].capitalize()]
        if tok.get("contraction"):
            parts.append(f"[{tok['contraction']}]")
        if tok["case_label"]:
            morph_bits = [tok["case_label"]]
            if tok.get("gender"):
                morph_bits.append(tok["gender"])
            if tok.get("number"):
                morph_bits.append(tok["number"])
            parts.append(" · ".join(morph_bits))
        if tok["constituent"] != "other":
            parts.append(tok["constituent_label"])
        if tok.get("governance_reason"):
            parts.append(f"({tok['governance_reason']})")
        tok["explanation"] = " — ".join(parts)

    return tokens


class SpacyValencyEngine:
    """Engine 1: spaCy de_core_news_lg (TIGER dependency graph + Morphologizer) + Valency Disambiguator."""

    name = "spacy_valency"

    def __init__(self, model_name: str = "de_core_news_lg") -> None:
        self.model_name = model_name
        self._nlp: spacy.Language | None = None
        self._lock = threading.Lock()

    def _get_nlp(self) -> spacy.Language:
        if self._nlp is None:
            with self._lock:
                if self._nlp is None:
                    self._nlp = spacy.load(self.model_name)
        return self._nlp

    @staticmethod
    def _map_tiger_constituent(dep: str, upos: str, tag: str, gram_case: str | None) -> str:
        if upos == "PUNCT":
            return "other"
        if tag == "PTKVZ" or dep in ("svp", "cvc") or upos in ("VERB", "AUX"):
            if dep not in ("nk",):  # participial adjectives stay inside NP (`nk`)
                return "verb_complex"
        if dep in ("sb", "sbp", "ep"):
            return "subject"
        if dep == "oa":
            return "direct_object"
        if dep in ("da", "og"):
            return "indirect_object" if dep == "da" else "genitive_phrase"
        if dep == "ag":
            return "genitive_phrase"
        if dep == "pd":
            return "predicate_nominal"
        if upos == "ADP" or tag in ("APPR", "APPRART", "APPO", "APZR") or dep in ("op", "mnr"):
            return "prepositional_phrase"
        if dep == "mo":
            return "adverbial" if upos == "ADV" else "prepositional_phrase"
        if upos == "ADV":
            return "adverbial"
        if gram_case == "Gen":
            return "genitive_phrase"
        return "other"

    def analyze(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not text:
            return {"engine": self.name, "tokens": [], "latency_ms": 0.0}

        nlp = self._get_nlp()
        doc = nlp(text)
        raw_tokens: list[dict[str, Any]] = []

        for tok in doc:
            feats = _parse_morph_str(str(tok.morph))
            gram_case = _first_feat(feats, "Case")
            gender = _first_feat(feats, "Gender")
            number = _first_feat(feats, "Number")
            friendly_pos = "particle" if tok.tag_ == "PTKVZ" else UPOS_FRIENDLY.get(tok.pos_, "other")
            if tok.tag_ == "PTKVZ":
                constituent = "verb_complex"
            else:
                constituent = self._map_tiger_constituent(tok.dep_, tok.pos_, tok.tag_, gram_case)

            raw_tokens.append(
                {
                    "id": tok.i + 1,
                    "text": tok.text,
                    "lemma": tok.lemma_,
                    "start": tok.idx,
                    "end": tok.idx + len(tok.text),
                    "pos": friendly_pos,
                    "upos": tok.pos_,
                    "xpos": tok.tag_,
                    "dep_label": tok.dep_,
                    "head_id": (tok.head.i + 1) if tok.head.i != tok.i else 0,
                    "head_text": tok.head.text,
                    "gram_case": gram_case,
                    "gender": gender,
                    "number": number,
                    "tense": _first_feat(feats, "Tense"),
                    "verb_form": _first_feat(feats, "VerbForm"),
                    "constituent": constituent,
                }
            )

        refined = _apply_valency_refinement(raw_tokens)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "engine": self.name,
            "tokens": refined,
            "latency_ms": latency_ms,
        }


class StanzaValencyEngine:
    """Engine 2: Stanford Stanza Neural UD v2 Pipeline (with MWT contraction expansion) + Valency Disambiguator."""

    name = "stanza_valency"

    def __init__(self, use_gpu: bool | None = None) -> None:
        self.use_gpu = torch.cuda.is_available() if use_gpu is None else use_gpu
        self._nlp: stanza.Pipeline | None = None
        self._lock = threading.Lock()

    def _get_nlp(self) -> stanza.Pipeline:
        if self._nlp is None:
            with self._lock:
                if self._nlp is None:
                    STANZA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    stanza.download(
                        "de",
                        model_dir=str(STANZA_CACHE_DIR),
                        processors="tokenize,mwt,pos,lemma,depparse",
                        verbose=False,
                    )
                    self._nlp = stanza.Pipeline(
                        lang="de",
                        dir=str(STANZA_CACHE_DIR),
                        processors="tokenize,mwt,pos,lemma,depparse",
                        use_gpu=self.use_gpu,
                        verbose=False,
                    )
        return self._nlp

    @staticmethod
    def _map_ud_constituent(
        deprel: str,
        upos: str,
        xpos: str,
        gram_case: str | None,
        has_case_prep: bool = False,
    ) -> str:
        base_dep = deprel.split(":")[0]
        if upos == "PUNCT":
            return "other"
        if deprel == "compound:prt" or upos in ("VERB", "AUX"):
            if base_dep not in ("amod", "acl"):
                return "verb_complex"
        if base_dep in ("nsubj", "csubj", "expl"):
            return "subject"
        if base_dep == "obj":
            return "direct_object"
        if base_dep == "iobj":
            return "indirect_object"
        if base_dep == "obl":
            if has_case_prep:
                return "prepositional_phrase"
            if deprel == "obl:arg" or gram_case == "Dat":
                return "indirect_object"
            if gram_case == "Gen":
                return "genitive_phrase"
            return "adverbial"
        if base_dep == "nmod":
            return "genitive_phrase" if gram_case == "Gen" and not has_case_prep else "prepositional_phrase"
        if base_dep == "case" or upos == "ADP":
            return "prepositional_phrase"
        if base_dep == "advmod" or upos == "ADV":
            return "adverbial"
        if gram_case == "Gen":
            return "genitive_phrase"
        return "other"

    def analyze(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not text:
            return {"engine": self.name, "tokens": [], "latency_ms": 0.0}

        nlp = self._get_nlp()
        doc = nlp(text)
        raw_tokens: list[dict[str, Any]] = []
        mwt_expansions: list[dict[str, Any]] = []

        global_offset = 0
        for sent in doc.sentences:
            word_id_offset = global_offset
            # Map syntactic word id -> surface token span (handles multi-word contractions like im -> in + dem!)
            word_to_span: dict[int, tuple[int, int, str, bool]] = {}
            for surf_tok in sent.tokens:
                s_char = int(surf_tok.start_char or 0)
                e_char = int(surf_tok.end_char or s_char + len(surf_tok.text))
                is_mwt = len(surf_tok.words) > 1
                if is_mwt:
                    mwt_expansions.append(
                        {
                            "surface": surf_tok.text,
                            "start": s_char,
                            "end": e_char,
                            "expanded": [w.text for w in surf_tok.words],
                        }
                    )
                for w in surf_tok.words:
                    word_to_span[int(w.id)] = (s_char, e_char, surf_tok.text, is_mwt)

            words_having_case_prep = {
                int(cw.head)
                for cw in sent.words
                if (cw.deprel or "").split(":")[0] == "case" or cw.upos == "ADP"
            }

            for w in sent.words:
                wid = int(w.id)
                s_char, e_char, surf_text, is_mwt = word_to_span.get(wid, (0, len(w.text), w.text, False))
                feats = _parse_morph_str(w.feats or "")
                gram_case = _first_feat(feats, "Case")
                gender = _first_feat(feats, "Gender")
                number = _first_feat(feats, "Number")
                deprel = w.deprel or "dep"
                xpos = w.xpos or ""
                friendly_pos = "particle" if deprel == "compound:prt" else UPOS_FRIENDLY.get(w.upos or "", "other")
                constituent = self._map_ud_constituent(
                    deprel,
                    w.upos or "",
                    xpos,
                    gram_case,
                    has_case_prep=(wid in words_having_case_prep),
                )

                head_global = (word_id_offset + int(w.head)) if int(w.head or 0) > 0 else 0
                head_text = sent.words[int(w.head) - 1].text if int(w.head or 0) > 0 else w.text

                tok_entry: dict[str, Any] = {
                    "id": word_id_offset + wid,
                    "text": w.text,
                    "surface_text": surf_text,
                    "is_mwt_part": is_mwt,
                    "lemma": w.lemma or w.text,
                    "start": s_char,
                    "end": e_char,
                    "pos": friendly_pos,
                    "upos": w.upos or "",
                    "xpos": xpos,
                    "dep_label": deprel,
                    "head_id": head_global,
                    "head_text": head_text,
                    "gram_case": gram_case,
                    "gender": gender,
                    "number": number,
                    "tense": _first_feat(feats, "Tense"),
                    "verb_form": _first_feat(feats, "VerbForm"),
                    "constituent": constituent,
                }
                if is_mwt and surf_text.lower() in CONTRACTIONS:
                    c_info = CONTRACTIONS[surf_text.lower()]
                    tok_entry["contraction"] = f"{c_info['prep']} + {c_info['art']}"
                raw_tokens.append(tok_entry)

            global_offset += len(sent.words)

        refined = _apply_valency_refinement(raw_tokens)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "engine": self.name,
            "tokens": refined,
            "mwt_expansions": mwt_expansions,
            "latency_ms": latency_ms,
        }


class DualSyntaxService:
    """Unified facade providing `spacy_valency`, `stanza_valency`, and side-by-side comparison."""

    def __init__(self) -> None:
        self.spacy_engine = SpacyValencyEngine()
        self.stanza_engine = StanzaValencyEngine()
        self._cache = ResultCache(256)

    def analyze(self, text: str, engine: str = "spacy_valency") -> dict[str, Any]:
        # The same sentence is parsed repeatedly (live typing, rewrite candidates, verification) -> cache
        if engine == "stanza_valency":
            return self._cache.get_or_compute((engine, text), lambda: self.stanza_engine.analyze(text))
        return self._cache.get_or_compute(("spacy_valency", text), lambda: self.spacy_engine.analyze(text))

    def compare(self, text: str) -> dict[str, Any]:
        spacy_res = self.spacy_engine.analyze(text)
        stanza_res = self.stanza_engine.analyze(text)

        # Align tokens by character span (start, end) to compute agreement & highlight differences
        stanza_by_span: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for st_tok in stanza_res["tokens"]:
            stanza_by_span.setdefault((st_tok["start"], st_tok["end"]), []).append(st_tok)

        aligned: list[dict[str, Any]] = []
        case_comparable = 0
        case_agreed = 0
        const_comparable = 0
        const_agreed = 0

        for sp_tok in spacy_res["tokens"]:
            span = (sp_tok["start"], sp_tok["end"])
            st_group = stanza_by_span.get(span, [])
            if not st_group:
                continue

            # For MWT contractions (e.g. 'im' -> 'in' + 'dem'), pick the article/case-bearing piece for case comparison
            st_primary = next((x for x in st_group if x.get("gram_case")), st_group[-1])
            sp_case = sp_tok.get("gram_case")
            st_case = st_primary.get("gram_case")
            sp_const = sp_tok.get("constituent")
            st_const = st_primary.get("constituent")

            if sp_tok["pos"] != "punct":
                const_comparable += 1
                if sp_const == st_const:
                    const_agreed += 1
            if sp_case or st_case:
                case_comparable += 1
                if sp_case == st_case:
                    case_agreed += 1

            aligned.append(
                {
                    "text": sp_tok["text"],
                    "span": [sp_tok["start"], sp_tok["end"]],
                    "spacy": {
                        "pos": sp_tok["pos"],
                        "case": sp_case,
                        "constituent": sp_const,
                        "dep": sp_tok["dep_label"],
                    },
                    "stanza": {
                        "expanded": [x["text"] for x in st_group] if len(st_group) > 1 else None,
                        "pos": st_primary["pos"],
                        "case": st_case,
                        "constituent": st_const,
                        "dep": st_primary["dep_label"],
                    },
                    "case_match": sp_case == st_case,
                    "constituent_match": sp_const == st_const,
                }
            )

        return {
            "text": text,
            "spacy_valency": spacy_res,
            "stanza_valency": stanza_res,
            "summary": {
                "spacy_latency_ms": spacy_res["latency_ms"],
                "stanza_latency_ms": stanza_res["latency_ms"],
                "speedup_factor_spacy_vs_stanza": round(
                    stanza_res["latency_ms"] / max(spacy_res["latency_ms"], 0.1), 2
                ),
                "case_agreement_rate": round(case_agreed / max(case_comparable, 1), 4),
                "constituent_agreement_rate": round(const_agreed / max(const_comparable, 1), 4),
                "mwt_contractions_expanded_by_stanza": stanza_res.get("mwt_expansions", []),
            },
            "aligned_tokens": aligned,
        }
