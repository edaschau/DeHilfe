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

import torch
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

from dehilfe.services.lexicon import LexiconService
from dehilfe.services.paradigms import (
    ARTICLE_TABLES,
    CASE_LABELS_DE,
    CONTRACTIONS,
    COPULA_VERBS,
    DATIVE_VERBS,
    DITRANSITIVE_VERBS,
    GENITIVE_VERBS,
    MIXED_DET_LEMMAS,
    MODAL_VERBS,
    PREPOSITION_VALENCY,
    PRONOUN_PARADIGMS,
    WEAK_DET_LEMMAS,
    inflect_adjective,
    resolve_determiner_candidates,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_CACHE_DIR = REPO_ROOT / ".cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))

WORD_TAIL_RE = re.compile(r"([A-Za-zÄÖÜäöüß]+)$")
WORD_HEAD_RE = re.compile(r"^\s*([A-Za-zÄÖÜäöüß]+)")
TOKEN_SPLIT_RE = re.compile(r"[A-Za-zÄÖÜäöüß]+|[.,!?;:]")

SUBORDINATING_CONJ = {
    "weil", "dass", "obwohl", "wenn", "als", "während", "bevor",
    "nachdem", "damit", "sodass", "ob", "falls", "sobald", "solange",
}

PERF_AUX_FORMS = {
    "habe", "hast", "hat", "haben", "habt", "hatte", "hattest", "hatten", "hattet",
    "bin", "bist", "ist", "sind", "seid", "war", "warst", "waren", "wart",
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
        clause_parts = re.split(r",\s*", active_sentence)
        active_clause = clause_parts[-1] if clause_parts else active_sentence

        words = [t for t in TOKEN_SPLIT_RE.findall(active_clause) if any(c.isalpha() for c in t)]
        words_lower = [w.lower() for w in words]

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
        has_modal_aux = any(w in MODAL_INF_FORMS for w in words_lower)
        governing_verb_lemma: str | None = None
        governing_verb_valency: str | None = None
        has_any_verb = False

        for w in words:
            wl = w.lower()
            if wl in PERF_AUX_FORMS or wl in MODAL_INF_FORMS:
                has_any_verb = True
                if wl in ("bin", "bist", "ist", "sind", "seid", "war", "waren", "werde", "wird"):
                    governing_verb_lemma = governing_verb_lemma or ("sein" if wl != "werde" and wl != "wird" else "werden")
                continue
            morphs = self.lexicon.analyze_morphology(w)
            verb_m = [m for m in morphs if m["category"] == "V"]
            # Avoid treating capitalized nouns (e.g. 'Hund', 'Mann') or articles as verbs
            if verb_m and (not w[0].isupper() or w == words[0]):
                if wl not in DETERMINER_LOOKUP and wl not in PREPOSITION_VALENCY and wl not in CONTRACTIONS:
                    has_any_verb = True
                    v_lemma = verb_m[0]["lemma"].lower()
                    governing_verb_lemma = v_lemma
                    if v_lemma in COPULA_VERBS:
                        governing_verb_valency = "Nom"
                    elif v_lemma in DATIVE_VERBS:
                        governing_verb_valency = "Dat"
                    elif v_lemma in GENITIVE_VERBS:
                        governing_verb_valency = "Gen"
                    elif v_lemma in DITRANSITIVE_VERBS:
                        governing_verb_valency = "Dat+Acc"
                    else:
                        governing_verb_valency = "Acc"

        slot: dict[str, Any] = {
            "current_prefix": current_prefix,
            "context_before_prefix": context_before_prefix,
            "active_clause": active_clause.strip(),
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
        prev1_l = prev1.lower()
        prev2 = words[-2] if len(words) >= 2 else ""
        prev2_l = prev2.lower()

        # 1. Clause-initial position (empty clause -> Subject / Topic in Nominativ)
        if not words:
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

        # 7. V2 Finite Verb Slot in Main Clause (e.g., 'Ich ___', 'Der kleine Hund ___')
        if not is_subordinate and not has_any_verb:
            person_slot = self._subject_person_slot(words)
            slot["expected_role"] = "v2_finite_verb"
            slot["expected_verb_slot"] = person_slot
            slot["slot_reason"] = f"German V2 main-clause verb position -> Finite verb ({person_slot}) matching subject '{' '.join(words)}'"
            return slot

        # 8. Satzklammer Right-Bracket Check (Auxiliary -> Partizip II, Modal/werde -> Infinitiv)
        # Trigger strongly when clause already has object/adverbial material (len >= 3) or user starts typing ge-...
        if has_perf_aux and (len(words) >= 3 or current_prefix.lower().startswith("ge")):
            slot["expected_role"] = "satzklammer_pp2"
            slot["expected_verb_slot"] = "pp2"
            slot["slot_reason"] = "German Satzklammer (perfect auxiliary in V2) -> Partizip II verb or object/adverbial"
            if not current_prefix.lower().startswith("ge") and len(words) <= 2:
                slot["expected_case"] = "Acc"
            return slot

        if has_modal_aux and len(words) >= 3:
            slot["expected_role"] = "satzklammer_inf"
            slot["expected_verb_slot"] = "inf"
            slot["slot_reason"] = "German Satzklammer (modal/future auxiliary in V2) -> Clause-final Infinitiv or complement"
            return slot

        # 9. Immediately after Finite Verb -> Governed Case Object (Dativ after helfen, Akkusativ after sehen, etc.)
        if governing_verb_valency:
            if governing_verb_valency == "Dat":
                slot["expected_role"] = "verb_object"
                slot["expected_case"] = "Dat"
                slot["include_article_on_en_noun"] = True
                slot["slot_reason"] = f"Verb '{governing_verb_lemma}' governs Dativ object"
            elif governing_verb_valency == "Gen":
                slot["expected_role"] = "verb_object"
                slot["expected_case"] = "Gen"
                slot["include_article_on_en_noun"] = True
                slot["slot_reason"] = f"Verb '{governing_verb_lemma}' governs Genitiv object"
            elif governing_verb_valency == "Nom":
                slot["expected_role"] = "predicate_nominal"
                slot["expected_case"] = "Nom"
                slot["include_article_on_en_noun"] = True
                slot["slot_reason"] = f"Copula '{governing_verb_lemma}' takes Predicate Nominativ / Adjective"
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

        if is_subordinate and len(words) >= 2:
            slot["expected_verb_slot"] = self._subject_person_slot(words[1:])
            slot["slot_reason"] = f"Subordinate clause ('{words[0]} ...') -> Arguments followed by clause-final conjugated verb"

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
            HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tok = AutoTokenizer.from_pretrained(self.hf_id)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mdl = AutoModelForCausalLM.from_pretrained(
                self.hf_id,
                dtype=self.dtype,
            ).to(self.device)
            mdl.eval()

            # Pre-index whole-word space-prefixed German tokens for instant open-ended next-word proposals
            word_toks: list[tuple[int, str]] = []
            alpha_re = re.compile(r"^[A-Za-zÄÖÜäöüß]{2,20}$")
            for tid in range(min(len(tok), 152000)):
                decoded = tok.decode([tid])
                if decoded.startswith(" ") and alpha_re.match(decoded[1:]):
                    word_toks.append((tid, decoded[1:]))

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
            if pfx and not word.lower().startswith(pfx):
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
            HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tok = AutoTokenizer.from_pretrained(self.hf_id)
            mdl = AutoModelForMaskedLM.from_pretrained(
                self.hf_id,
                dtype=self.dtype,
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
            if pfx and not w.lower().startswith(pfx):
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

    def __init__(self, lexicon: LexiconService) -> None:
        self.lexicon = lexicon
        self.slot_analyzer = SymbolicSlotAnalyzer(lexicon)
        self.qwen_ranker = CausalQwenRanker()
        self.bert_ranker = MaskedGermanBertRanker()

    def _get_ranker(self, model: str):
        if model == "german-bert":
            return self.bert_ranker
        return self.qwen_ranker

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
            if pfx_low and not word.lower().startswith(pfx_low):
                return
            if pfx_low and word.lower() == pfx_low and len(pfx_low) <= 3 and pos not in ("article", "pronoun", "preposition"):
                return
            # Capitalize sentence-initial tokens automatically
            if role == "subject_start" and not slot["context_before_prefix"].strip():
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
            genders_to_query = allowed_genders if allowed_genders else [None]
            for g_q in genders_to_query:
                n_rows = self.lexicon.query_german_candidates(
                    prefix=prefix,
                    pos_filter="noun",
                    gram_case=exp_case,
                    gender=g_q,
                    number=exp_num,
                    limit=12,
                )
                for r in n_rows:
                    art_nom = r.get("article") or "der"
                    _add(
                        r["form"],
                        "noun",
                        r["primary_gloss"],
                        f"{CASE_LABELS_DE[exp_case]} {r.get('number') or ''} · {art_nom} {r['lemma']}",
                        lemma=r["lemma"],
                        grammar_bonus=3.6,
                        lexical_prior=min(1.5, math.log1p(int(r.get("sense_count") or 1)) * 0.4),
                    )
            if role == "noun_or_adj_after_det":
                target_g = "Plur" if exp_num == "Plur" else (allowed_genders[0] if allowed_genders else "Masc")
                for adj_lemma, adj_en in COMMON_ADJECTIVES:
                    inf_adj = inflect_adjective(adj_lemma, exp_case, target_g, det_type=det_type)
                    _add(
                        inf_adj,
                        "adjective",
                        adj_en,
                        f"Adjektiv ({det_type} · {CASE_LABELS_DE[exp_case]})",
                        lemma=adj_lemma,
                        grammar_bonus=2.8,
                        lexical_prior=0.7,
                    )

        # 3. Conjugated V2 Verb, Infinitiv, or Partizip II (Satzklammer!)
        if exp_vslot:
            v_rows = self.lexicon.query_german_candidates(
                prefix=prefix,
                pos_filter="verb",
                verb_slot=exp_vslot,
                limit=14,
            )
            slot_nice = {
                "inf": "Infinitiv",
                "pp2": "Partizip II (Satzklammer)",
                "pres_1sg": "Präsens 1.Sg",
                "pres_2sg": "Präsens 2.Sg",
                "pres_3sg": "Präsens 3.Sg",
                "pres_1pl": "Präsens 1.Pl",
                "pres_2pl": "Präsens 2.Pl",
                "pres_3pl": "Präsens 3.Pl",
            }.get(exp_vslot, exp_vslot)
            for r in v_rows:
                val_badge = f" · +{r['valency']}" if r.get("valency") in ("Dat", "Gen", "Dat+Acc") else ""
                _add(
                    r["form"],
                    "verb",
                    r["primary_gloss"],
                    f"{slot_nice}{val_badge}",
                    lemma=r["lemma"],
                    grammar_bonus=3.4 if role in ("v2_finite_verb", "infinitive_after_zu", "satzklammer_pp2", "satzklammer_inf") else 2.2,
                    lexical_prior=min(1.5, math.log1p(int(r.get("sense_count") or 1)) * 0.4),
                )
            # Also include auxiliaries & modals in V2!
            if role == "v2_finite_verb":
                v2_helpers = {
                    "pres_1sg": [("habe", "haben", "have (Perfekt aux)"), ("bin", "sein", "am (Perfekt aux / copula)"), ("kann", "können", "can"), ("möchte", "mögen", "would like to"), ("muss", "müssen", "must"), ("werde", "werden", "will (Futur I)")],
                    "pres_2sg": [("hast", "haben", "have"), ("bist", "sein", "are"), ("kannst", "können", "can"), ("musst", "müssen", "must"), ("wirst", "werden", "will")],
                    "pres_3sg": [("hat", "haben", "has"), ("ist", "sein", "is"), ("kann", "können", "can"), ("muss", "müssen", "must"), ("wird", "werden", "will / becomes")],
                    "pres_1pl": [("haben", "haben", "have"), ("sind", "sein", "are"), ("können", "können", "can"), ("müssen", "müssen", "must"), ("werden", "werden", "will")],
                    "pres_2pl": [("habt", "haben", "have"), ("seid", "sein", "are"), ("könnt", "können", "can"), ("müsst", "müssen", "must")],
                    "pres_3pl": [("haben", "haben", "have"), ("sind", "sein", "are"), ("können", "können", "can"), ("müssen", "müssen", "must")],
                }
                for wf, lem, gl in v2_helpers.get(exp_vslot, []):
                    _add(wf, "verb", gl, f"Aux/Modal · {slot_nice}", lemma=lem, grammar_bonus=3.5, lexical_prior=1.3)

        # 4. General Prefix Completion from SQLite Lexicon when user is mid-word
        if prefix and len(pool) < 18:
            gen_rows = self.lexicon.query_german_candidates(prefix=prefix, limit=14)
            for r in gen_rows:
                # Filter out nouns of incompatible gender/case right after an unambiguous determiner!
                if role in ("noun_or_adj_after_det", "noun_after_adj") and r["pos"] == "noun":
                    if exp_case and r.get("gram_case") and r["gram_case"] != exp_case:
                        continue
                    if allowed_genders and r.get("gender") and r["gender"] not in allowed_genders:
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
            # Check symbolic compatibility when inside a strict determiner-noun slot!
            if role in ("noun_or_adj_after_det", "noun_after_adj") and exp_case:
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
            _add(
                lm_word,
                pos_tag,
                gloss or "contextual suggestion",
                f"Context LM · {pos_tag}",
                lemma=lem,
                grammar_bonus=2.0,
                lexical_prior=0.8,
            )

        return list(pool.values())[:20]

    def suggest_german(
        self,
        text: str,
        cursor_pos: int | None = None,
        model: str = "qwen2.5-0.5b",
        limit: int = 8,
    ) -> dict[str, Any]:
        """Live German smart word/article/verb prompting while typing."""
        t0 = time.perf_counter()
        c_pos = len(text) if cursor_pos is None else max(0, min(len(text), cursor_pos))
        left_text = text[:c_pos]
        right_text = text[c_pos:]

        slot = self.slot_analyzer.analyze(left_text, right_text)
        ranker = self._get_ranker(model)
        candidates = self._collect_german_candidates(slot, ranker, right_text)

        cand_words = [c["word"] for c in candidates]
        lm_scores = ranker.score_candidates(slot["context_before_prefix"], cand_words, right_text)

        ranked: list[dict[str, Any]] = []
        for c in candidates:
            lm_lp = lm_scores.get(c["word"], -12.0)
            total_score = lm_lp + c["grammar_bonus"] + (0.35 * c["lexical_prior"])
            ranked.append(
                {
                    "insert_text": c["word"],
                    "display_word": c["word"],
                    "lemma": c["lemma"],
                    "pos": c["pos"],
                    "gloss_en": c["gloss_en"],
                    "grammar_badge": c["grammar_badge"],
                    "lm_logprob": round(lm_lp, 3),
                    "grammar_bonus": round(c["grammar_bonus"], 2),
                    "score": round(total_score, 3),
                }
            )

        ranked.sort(key=lambda x: x["score"], reverse=True)
        prefix_len = len(slot["current_prefix"])
        replace_start = c_pos - prefix_len

        return {
            "mode": "german",
            "model": ranker.model_name,
            "device": ranker.device,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "replace_range": [replace_start, c_pos],
            "current_prefix": slot["current_prefix"],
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
        """Tab-triggered English->German lookup: finds German words matching the English meaning,
        auto-inflects them for the active sentence grammar slot, and ranks them in context via LM!
        """
        t0 = time.perf_counter()
        c_pos = len(text) if cursor_pos is None else max(0, min(len(text), cursor_pos))
        left_text = text[:c_pos]
        right_text = text[c_pos:]

        slot = self.slot_analyzer.analyze(left_text, right_text)
        lex_hits = self.lexicon.search_english(english_query, limit=16)
        if not lex_hits:
            return {
                "mode": "english",
                "english_query": english_query,
                "model": model,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "replace_range": [c_pos, c_pos],
                "slot": {"reason": slot["slot_reason"], "expected_case": slot["expected_case"]},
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
        include_art = bool(slot.get("include_article_on_en_noun"))

        for hit in lex_hits:
            allowed_g_list = slot.get("allowed_genders") or []
            fallback_g = exp_gender or (allowed_g_list[0] if allowed_g_list else "Masc")
            insert_word, form_badge = self.lexicon.inflect_lexeme_for_slot(
                hit,
                expected_case=exp_case,
                expected_number=exp_num,
                expected_gender=fallback_g,
                expected_verb_slot=exp_vslot,
                det_type=det_type if det_type != "none" else "strong",
                include_article=include_art,
            )
            if role == "subject_start" and not left_text.strip() and insert_word:
                insert_word = insert_word[0].upper() + insert_word[1:]

            # Compute grammatical POS alignment bonus
            pos_bonus = 0.0
            if role in ("v2_finite_verb", "infinitive_after_zu", "satzklammer_pp2", "satzklammer_inf") and hit["pos"] == "verb":
                pos_bonus = 3.0
            elif role in ("noun_or_adj_after_det", "noun_after_adj") and hit["pos"] in ("noun", "adj"):
                allowed_g = slot.get("allowed_genders") or ([exp_gender] if exp_gender else [])
                if hit["pos"] == "noun" and allowed_g and hit.get("gender") not in allowed_g:
                    pos_bonus = -2.5  # Demote noun whose grammatical gender clashes with already-typed article!
                else:
                    pos_bonus = 2.8
            elif role in ("subject_start", "after_preposition", "verb_object") and hit["pos"] == "noun":
                pos_bonus = 2.0

            lexical_bonus = (2.2 if hit["lexical_match_tier"] == 0 else (1.2 if hit["lexical_match_tier"] == 1 else 0.0)) + min(
                1.4, math.log1p(hit["sense_count"]) * 0.35
            )

            prepared.append(
                {
                    "insert_text": insert_word,
                    "display_word": insert_word,
                    "lemma": hit["lemma"],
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

        lm_scores = ranker.score_candidates(left_text, [p["insert_text"] for p in prepared], right_text)
        for p in prepared:
            lp = lm_scores.get(p["insert_text"], -12.0)
            p["lm_logprob"] = round(lp, 3)
            p["score"] = round(lp + p["pos_bonus"] + p["lexical_bonus"], 3)

        prepared.sort(key=lambda x: x["score"], reverse=True)

        return {
            "mode": "english",
            "english_query": english_query,
            "model": ranker.model_name,
            "device": ranker.device,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "replace_range": [c_pos, c_pos],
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
