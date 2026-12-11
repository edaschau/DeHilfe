"""Syntactic Constituent & Whole-Sentence German Case Transformer (`Nom / Acc / Dat / Gen`).

Powered by:
  1. Symbolic Constituent Extractor & Declension Engine (exact 4-case inflection across
     Determiner/Possessive + Weak/Mixed/Strong Adjectives + Strong/Weak/Plural Noun or Pronoun)
  2. Contextual Case Fit Scorer (`Qwen2.5-0.5B` / `German BERT` on GPU)
  3. Batched GPU `Qwen/Qwen2.5-1.5B-Instruct` Whole-Sentence Case Rewriter (adapts verb/voice/preposition
     so the entire German sentence becomes grammatical with the constituent in the chosen case).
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
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from dehilfe.services.lexicon import LexiconService  # noqa: E402
from dehilfe.services.paradigms import (  # noqa: E402
    ARTICLE_TABLES,
    CASE_LABELS_DE,
    CASES,
    CONTRACTIONS,
    COPULA_VERBS,
    DATIVE_VERBS,
    DITRANSITIVE_VERBS,
    GENDER_ARTICLES,
    GENITIVE_VERBS,
    PREPOSITION_VALENCY,
    PRONOUN_PARADIGMS,
    identify_determiner_family,
    inflect_adjective,
)
from dehilfe.services.syntax_engine import DualSyntaxService  # noqa: E402

SENT_BOUNDARY_RE = re.compile(r"[^.!?\n]+[.!?]?")


def _find_active_sentence_span(text: str, cursor_pos: int) -> tuple[int, int, str]:
    if not text:
        return 0, 0, ""
    c_pos = max(0, min(len(text), cursor_pos))
    spans: list[tuple[int, int, str]] = []
    for m in SENT_BOUNDARY_RE.finditer(text):
        s, e = m.start(), m.end()
        if m.group(0).strip():
            spans.append((s, e, text[s:e]))
    if not spans:
        return 0, len(text), text
    for s, e, seg in spans:
        if s <= c_pos <= e:
            return s, e, seg
    return spans[-1]


def _match_pronoun_paradigm(word: str, is_sentence_start: bool) -> dict[str, str] | None:
    low = word.strip().lower()
    # Preserve formal 'Sie' / 'Ihnen' / 'Ihrer' when capitalized mid-sentence
    if not is_sentence_start and word in ("Sie", "Ihnen", "Ihrer"):
        for row in PRONOUN_PARADIGMS:
            if row["person"] == "formal":
                return row
    for row in PRONOUN_PARADIGMS:
        if row["person"] == "formal":
            continue
        for c in CASES:
            if row[c].lower() == low:
                return row
    return None


class InstructSentenceRewriter:
    """Small GPU Instruction-Tuned LM (`Qwen/Qwen2.5-1.5B-Instruct`, Apache-2.0) for whole-sentence case adaptation."""

    hf_id = "Qwen/Qwen2.5-1.5B-Instruct"

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._tokenizer: Any = None
        self._model: Any = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            HF_HUB_CACHE.mkdir(parents=True, exist_ok=True)
            # Check free GPU VRAM before placing 1.5B (~3.1 GB FP16) on CUDA so we never starve live typing rankers
            target_device = self.device
            target_dtype = self.dtype
            if target_device == "cuda":
                try:
                    free_bytes, _total_bytes = torch.cuda.mem_get_info()
                    if free_bytes < int(3.4 * 1024**3):
                        target_device = "cpu"
                        target_dtype = torch.float32
                except Exception:
                    pass

            def _load_pair(local_only: bool):
                t = AutoTokenizer.from_pretrained(
                    self.hf_id,
                    cache_dir=str(HF_HUB_CACHE),
                    local_files_only=local_only,
                    padding_side="left",
                )
                m = AutoModelForCausalLM.from_pretrained(
                    self.hf_id,
                    cache_dir=str(HF_HUB_CACHE),
                    local_files_only=local_only,
                    dtype=target_dtype,
                    low_cpu_mem_usage=True,
                )
                return t, m

            try:
                tok, mdl = _load_pair(local_only=True)
            except Exception:
                tok, mdl = _load_pair(local_only=False)

            try:
                mdl = mdl.to(target_device)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                target_device = "cpu"
                target_dtype = torch.float32
                mdl = mdl.to(dtype=torch.float32, device="cpu")

            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mdl.eval()
            self.device = target_device
            self.dtype = target_dtype
            self._tokenizer = tok
            self._model = mdl

    def rewrite_batch(
        self,
        original_sentence: str,
        constituent_forms: dict[str, str],
        optimal_case: str,
        patched_original_for_optimal: str,
    ) -> dict[str, str]:
        """Generate whole-sentence German adaptations for all 4 cases in one parallel GPU batch."""
        self._ensure_loaded()

        results: dict[str, str] = {}
        cases_to_generate: list[str] = []
        prompts: list[str] = []

        case_hints = {
            "Nom": (
                "als Subjekt im Nominativ! Mache den Ausdruck zum grammatischen Subjekt des Satzes "
                "(z. B. durch Vorgangspassiv mit 'wird/werden ... + Partizip II' oder einen passenden Aktivsatz)."
            ),
            "Acc": (
                "als direktes Objekt im Akkusativ! Verwende ein transitives Akkusativ-Verb "
                "(z. B. sehen, kaufen, besuchen, suchen, beobachten) oder eine Akkusativ-Präposition (für, ohne, durch)."
            ),
            "Dat": (
                "im Dativ! WICHTIG: Behalte KEIN reines Akkusativ-Verb (wie 'sehen', 'kaufen', 'haben') ohne Präposition bei! "
                "Ersetze das Verb durch ein echtes Dativ-Verb (z. B. helfen, folgen, begegnen, danken, zuhören, gefallen) "
                "ODER füge eine Dativ-Präposition (mit, bei, zu) vor dem Ausdruck ein!"
            ),
            "Gen": (
                "im Genitiv! Verwende eine Genitiv-Präposition (wegen, trotz, während) vor dem Ausdruck "
                "ODER binde ihn als Genitivattribut an ein Nomen an!"
            ),
        }

        for c in CASES:
            if c == optimal_case:
                results[c] = patched_original_for_optimal
                continue
            target_np = constituent_forms[c]
            target_np_mid = (
                target_np[0].lower() + target_np[1:]
                if c != "Nom" and len(target_np) > 1 and target_np.split()[0].lower() in {
                    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "eines",
                    "mein", "meine", "meinen", "meinem", "meines", "dein", "sein", "ihr", "unser", "kein",
                    "dieser", "diese", "dieses", "diesen", "diesem", "er", "ihn", "ihm", "seiner",
                    "ich", "mich", "mir", "meiner", "du", "dich", "dir", "wir", "uns", "sie", "ihnen",
                }
                else target_np
            )
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Du bist ein präziser deutscher Grammatik-Assistent. "
                        "Schreibe den gegebenen deutschen Satz minimal um, sodass der angegebene Ausdruck exakt "
                        "im gewünschten Kasus vorkommt und der gesamte Satz grammatisch korrekt und natürlich klingt. "
                        "Gib NUR den einen umgeschriebenen deutschen Satz ohne Erklärung aus."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Originalsatz: {original_sentence.strip()}\n"
                        f"Ziel-Kasus: {CASE_LABELS_DE[c]} ({case_hints[c]})\n"
                        f"Pflicht-Ausdruck im Satz: »{target_np_mid}«\n"
                        "Umgeschriebener Satz:"
                    ),
                },
            ]
            rendered = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            cases_to_generate.append(c)
            prompts.append(rendered)

        if prompts:
            with torch.inference_mode():
                enc = self._tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
                gen_ids = self._model.generate(
                    **enc,
                    max_new_tokens=38,
                    do_sample=False,
                    pad_token_id=int(self._tokenizer.pad_token_id or self._tokenizer.eos_token_id),
                )
            in_len = enc["input_ids"].shape[1]
            for idx, c in enumerate(cases_to_generate):
                out_tokens = gen_ids[idx, in_len:]
                raw_out = self._tokenizer.decode(out_tokens, skip_special_tokens=True).strip()
                first_line = raw_out.splitlines()[0].strip().strip("»«\"' ")
                # Keep only first sentence if model emitted more than one
                m_sent = SENT_BOUNDARY_RE.search(first_line)
                cleaned = m_sent.group(0).strip() if m_sent else first_line
                results[c] = (cleaned[0].upper() + cleaned[1:]) if cleaned else ""

        return results

    @staticmethod
    def _symbolic_sentence_fallback(case: str, target_np: str) -> str:
        np_mid = (
            target_np[0].lower() + target_np[1:]
            if target_np and target_np.split()[0].lower() in {
                "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "eines",
                "mein", "meine", "meinen", "meinem", "meines", "ich", "mich", "mir", "du", "dich", "dir",
                "er", "ihn", "ihm", "sie", "ihr", "wir", "uns",
            }
            else target_np
        )
        np_cap = target_np[0].upper() + target_np[1:] if target_np else target_np
        if case == "Nom":
            return f"{np_cap} steht hier im Mittelpunkt."
        if case == "Acc":
            return f"Wir sehen {np_mid} heute."
        if case == "Dat":
            return f"Wir helfen {np_mid} gerne."
        return f"Wegen {np_mid} ändert sich der Plan."


class CaseTransformerService:
    """Extracts syntactic constituents around the cursor and transforms them across Nom/Acc/Dat/Gen."""

    def __init__(
        self,
        lexicon: LexiconService,
        syntax: DualSyntaxService,
        prompter: Any,
    ) -> None:
        self.lexicon = lexicon
        self.syntax = syntax
        self.prompter = prompter
        self.rewriter = InstructSentenceRewriter()

    def extract_constituents(self, text: str, cursor_pos: int, syntax_engine: str = "spacy_valency") -> dict[str, Any]:
        sent_start, sent_end, sent_text = _find_active_sentence_span(text, cursor_pos)
        if not sent_text.strip():
            return {
                "sentence": "",
                "sentence_span": [sent_start, sent_end],
                "constituents": [],
                "active_index": -1,
            }

        parsed = self.syntax.analyze(sent_text, engine=syntax_engine)
        raw_tokens = parsed["tokens"]
        # Deduplicate surface spans (in case Stanza MWT expanded a contraction)
        tokens: list[dict[str, Any]] = []
        seen_sp: set[tuple[int, int]] = set()
        for t in raw_tokens:
            sp = (t["start"], t["end"])
            if sp not in seen_sp:
                seen_sp.add(sp)
                tokens.append(t)

        constituents: list[dict[str, Any]] = []
        used_ids: set[int] = set()

        for idx, tok in enumerate(tokens):
            if tok["id"] in used_ids:
                continue

            # 1. Noun Phrase headed by a Noun
            if tok["pos"] == "noun":
                np_toks = [tok]
                # Collect preceding determiner(s) and adjective(s) modifying this noun (by dep head or contiguous NP pattern)
                j = idx - 1
                while j >= 0:
                    prev_t = tokens[j]
                    if prev_t["id"] in used_ids:
                        break
                    if prev_t["pos"] in ("adjective", "article", "numeral") and (
                        prev_t.get("head_id") == tok["id"] or prev_t["pos"] in ("article", "adjective")
                    ):
                        # Stop if another determiner already started the NP
                        if prev_t["pos"] == "article" and any(x["pos"] == "article" for x in np_toks):
                            break
                        np_toks.insert(0, prev_t)
                        if prev_t["pos"] == "article":
                            break
                        j -= 1
                    else:
                        break

                for x in np_toks:
                    used_ids.add(x["id"])

                c_start_rel = np_toks[0]["start"]
                c_end_rel = np_toks[-1]["end"]
                gov_prep = None
                if idx - len(np_toks) >= 0:
                    maybe_prep = tokens[idx - len(np_toks)]
                    if maybe_prep["pos"] == "preposition":
                        gov_prep = maybe_prep["text"]

                constituents.append(
                    {
                        "kind": "np",
                        "text": sent_text[c_start_rel:c_end_rel],
                        "span": [sent_start + c_start_rel, sent_start + c_end_rel],
                        "rel_span": [c_start_rel, c_end_rel],
                        "is_sentence_start": c_start_rel == 0,
                        "current_case": tok.get("gram_case") or np_toks[0].get("gram_case") or "Nom",
                        "constituent_role": tok.get("constituent", "other"),
                        "constituent_label": tok.get("constituent_label", "Nominalphrase"),
                        "governing_preposition": gov_prep,
                        "tokens": np_toks,
                    }
                )

            # 2. Standalone Personal / Interrogative Pronoun (not a possessive determiner inside an NP)
            elif tok["pos"] == "pronoun":
                p_row = _match_pronoun_paradigm(tok["text"], is_sentence_start=(tok["start"] == 0))
                if p_row is not None:
                    used_ids.add(tok["id"])
                    c_start_rel, c_end_rel = tok["start"], tok["end"]
                    constituents.append(
                        {
                            "kind": "pronoun",
                            "text": sent_text[c_start_rel:c_end_rel],
                            "span": [sent_start + c_start_rel, sent_start + c_end_rel],
                            "rel_span": [c_start_rel, c_end_rel],
                            "is_sentence_start": c_start_rel == 0,
                            "current_case": tok.get("gram_case") or "Nom",
                            "constituent_role": tok.get("constituent", "other"),
                            "constituent_label": tok.get("constituent_label", "Pronomen"),
                            "governing_preposition": None,
                            "pronoun_row": p_row,
                            "tokens": [tok],
                        }
                    )

        constituents.sort(key=lambda c: c["span"][0])

        # Pick active constituent covering cursor_pos, or closest to cursor_pos
        active_idx = -1
        if constituents:
            for i, c in enumerate(constituents):
                if c["span"][0] <= cursor_pos <= c["span"][1]:
                    active_idx = i
                    break
            if active_idx == -1:
                active_idx = min(
                    range(len(constituents)),
                    key=lambda i: min(abs(cursor_pos - constituents[i]["span"][0]), abs(cursor_pos - constituents[i]["span"][1])),
                )

        return {
            "sentence": sent_text,
            "sentence_span": [sent_start, sent_end],
            "tokens": tokens,
            "constituents": constituents,
            "active_index": active_idx,
        }

    def _is_rewrite_grammatically_valid(self, sentence: str, target_case: str, target_np: str) -> bool:
        """Verify with spaCy + valency rules that `sentence` actually uses `target_np` grammatically in `target_case`."""
        if not sentence or len(sentence.strip()) < 4:
            return False
        low_sent = sentence.lower()
        low_np = target_np.lower()
        idx = low_sent.find(low_np)
        if idx < 0:
            return False
        end_idx = idx + len(target_np)

        parsed = self.syntax.analyze(sentence, engine="spacy_valency")["tokens"]
        span_toks = [t for t in parsed if t["start"] >= idx and t["end"] <= end_idx]
        if not span_toks:
            return False

        head_tok = span_toks[-1]
        detected_case = head_tok.get("gram_case") or span_toks[0].get("gram_case")
        if detected_case != target_case:
            return False

        # Guard against ungrammatical bare case swaps under incompatible verbs (e.g. *'Ich sehe dem Hund')
        first_idx = next((i for i, t in enumerate(parsed) if t["id"] == span_toks[0]["id"]), 0)
        prev_tok = parsed[first_idx - 1] if first_idx > 0 else None
        has_governing_prep = bool(prev_tok and (prev_tok["pos"] == "preposition" or prev_tok["text"].lower() in CONTRACTIONS))

        if not has_governing_prep:
            # Find main finite verb lemma in the sentence
            verb_lemmas = [
                (t.get("lemma") or t["text"]).lower()
                for t in parsed
                if t["pos"] == "verb" and t.get("verb_form") != "Part"
            ]
            main_v = next((v for v in verb_lemmas if v not in ("haben", "sein", "werden")), verb_lemmas[0] if verb_lemmas else None)
            if target_case == "Dat" and main_v and main_v not in DATIVE_VERBS and main_v not in DITRANSITIVE_VERBS and main_v != "sein":
                return False
            if target_case == "Acc" and main_v and (main_v in DATIVE_VERBS or main_v in COPULA_VERBS or main_v in GENITIVE_VERBS):
                return False
            if target_case == "Gen" and head_tok.get("dep_label") not in ("ag", "nmod", "og") and (not main_v or main_v not in GENITIVE_VERBS):
                # Bare Genitiv without governing noun or Genitiv verb/preposition is ungrammatical
                return False

        return True

    def _synthesize_contextual_rewrite(
        self,
        target_case: str,
        target_np: str,
        active_constituent: dict[str, Any],
        parsed_tokens: list[dict[str, Any]],
    ) -> str:
        """Construct a natural, meaning-preserving German sentence placing `target_np` in `target_case`."""
        np_cap = target_np[0].upper() + target_np[1:] if target_np else target_np
        first_word_low = target_np.split()[0].lower() if target_np else ""
        lower_determiners = {
            "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "eines",
            "kein", "keine", "keinen", "keinem", "keines", "mein", "meine", "meinen", "meinem", "meines",
            "dein", "deine", "deinen", "deinem", "deines", "sein", "seine", "seinen", "seinem", "seines",
            "ihr", "ihre", "ihren", "ihrem", "ihres", "unser", "unsere", "unseren", "unserem", "unseres",
            "dieser", "diese", "dieses", "diesen", "diesem", "jeder", "jede", "jedes", "jeden", "jedem",
            "ich", "mich", "mir", "meiner", "du", "dich", "dir", "deiner", "er", "ihn", "ihm", "seiner",
            "sie", "ihnen", "ihrer", "es", "wir", "uns", "euch", "euer", "wer", "wen", "wem", "wessen",
        }
        np_mid = (target_np[0].lower() + target_np[1:]) if first_word_low in lower_determiners else target_np

        # Extract any trailing prepositional/adverbial adjunct (e.g. 'im Park', 'heute') outside the active constituent
        c_rel_s, c_rel_e = active_constituent["rel_span"]
        adjunct_tokens = [
            t["text"]
            for t in parsed_tokens
            if (t["end"] <= c_rel_s or t["start"] >= c_rel_e)
            and t["constituent"] in ("prepositional_phrase", "adverbial")
            and t["start"] > 0
        ]
        # Avoid keeping active constituent's own governing preposition!
        gov_p = active_constituent.get("governing_preposition")
        if gov_p and adjunct_tokens and adjunct_tokens[0] == gov_p:
            adjunct_tokens = adjunct_tokens[1:]
        adjunct_str = (" " + " ".join(adjunct_tokens)) if adjunct_tokens else ""

        # Extract main verb lemma + Partizip II from lexicon if transitive -> enables real German Passiv for Nom!
        verb_tok = next((t for t in parsed_tokens if t["pos"] == "verb" and (t.get("lemma") or "").lower() not in ("haben", "sein", "werden")), None)
        v_lemma = (verb_tok.get("lemma") or verb_tok["text"]).lower() if verb_tok else ""
        is_plur = any(t.get("number") == "Plur" for t in active_constituent.get("tokens", [])) or first_word_low in ("wir", "ihr", "alle")

        if target_case == "Nom":
            if v_lemma and v_lemma not in COPULA_VERBS and v_lemma not in DATIVE_VERBS and active_constituent.get("current_case") == "Acc":
                vp = self.lexicon.get_full_paradigm(v_lemma).get("verb_paradigm")
                if vp and vp.get("partizip_ii"):
                    aux_wird = "werden" if is_plur else ("werde" if first_word_low == "ich" else ("wirst" if first_word_low == "du" else "wird"))
                    return f"{np_cap} {aux_wird}{adjunct_str} {vp['partizip_ii']}."
            cop = "sind" if is_plur else ("bin" if first_word_low == "ich" else ("bist" if first_word_low == "du" else "ist"))
            return f"{np_cap} {cop}{adjunct_str} hier."

        if target_case == "Acc":
            return f"Ich sehe {np_mid}{adjunct_str}."

        if target_case == "Dat":
            return f"Ich helfe {np_mid}{adjunct_str}."

        gen_prep = "Trotz" if "wegen" in adjunct_str.lower() else "Wegen"
        return f"{gen_prep} {np_mid} bleiben wir{adjunct_str} hier."

    def _verify_and_repair_rewrites(
        self,
        raw_rewrites: dict[str, str],
        original_sentence: str,
        constituent_forms: dict[str, str],
        optimal_case: str,
        active_constituent: dict[str, Any],
        parsed_tokens: list[dict[str, Any]],
    ) -> dict[str, str]:
        verified: dict[str, str] = {}
        for c in CASES:
            cand = raw_rewrites.get(c, "")
            if c == optimal_case and cand:
                verified[c] = cand
                continue
            if self._is_rewrite_grammatically_valid(cand, c, constituent_forms[c]):
                verified[c] = cand
            else:
                verified[c] = self._synthesize_contextual_rewrite(
                    target_case=c,
                    target_np=constituent_forms[c],
                    active_constituent=active_constituent,
                    parsed_tokens=parsed_tokens,
                )
        return verified

    def _decline_constituent_all_cases(self, comp: dict[str, Any]) -> tuple[dict[str, str], str]:
        """Return ({Nom: ..., Acc: ..., Dat: ..., Gen: ...}, base_form_label)."""
        is_start = bool(comp["is_sentence_start"])

        if comp["kind"] == "pronoun":
            p_row = comp["pronoun_row"]
            forms: dict[str, str] = {}
            for c in CASES:
                val = p_row[c]
                if is_start and val:
                    val = val[0].upper() + val[1:]
                forms[c] = val
            return forms, f"{p_row['Nom']} ({p_row['en']})"

        # Noun Phrase: [det?] + [adjectives*] + [head_noun]
        np_toks = comp["tokens"]
        noun_tok = np_toks[-1]
        det_tok = np_toks[0] if len(np_toks) >= 2 and np_toks[0]["pos"] == "article" else None
        adj_toks = [t for t in np_toks[:-1] if t["pos"] == "adjective"]

        paradigm = self.lexicon.get_full_paradigm(noun_tok["text"])
        np_info = paradigm.get("noun_paradigm")
        lex_info = paradigm.get("lexeme") or {}

        if np_info:
            gender = np_info["gender"]
            is_plur = (
                noun_tok.get("number") == "Plur"
                and np_info.get("nom_pl") not in (None, "—")
                and noun_tok["text"] in (np_info.get("nom_pl"), np_info.get("dat_pl"))
            )
            base_lemma = lex_info.get("lemma") or np_info["nom_sg"]
        else:
            gender = noun_tok.get("gender") or "Masc"
            is_plur = noun_tok.get("number") == "Plur"
            base_lemma = noun_tok.get("lemma") or noun_tok["text"]

        g_key = "Plur" if is_plur else gender
        base_art = GENDER_ARTICLES.get(gender, "der")
        base_label = f"{base_art} {base_lemma}" + (" (Plural)" if is_plur else "")

        det_family = "definite"
        det_decl_kind = "none"
        has_det = det_tok is not None
        if det_tok is not None:
            fam = identify_determiner_family(det_tok["text"])
            if fam:
                det_family, det_decl_kind = fam
            else:
                det_family, det_decl_kind = "definite", "definite"

        forms = {}
        for c in CASES:
            pieces: list[str] = []
            effective_det_kind = det_decl_kind
            if has_det:
                det_form = ARTICLE_TABLES[det_family][c][g_key]
                if det_form == "—":
                    # Plural indefinite ('ein') has zero article in German -> strong adjective declension!
                    effective_det_kind = "none"
                else:
                    if is_start:
                        det_form = det_form[0].upper() + det_form[1:]
                    elif det_tok and det_tok["text"] in ("Ihr", "Ihre", "Ihren", "Ihrem", "Ihres"):
                        det_form = det_form[0].upper() + det_form[1:]
                    pieces.append(det_form)

            for idx_a, a_tok in enumerate(adj_toks):
                a_lem = (a_tok.get("lemma") or a_tok["text"]).lower()
                a_inf = inflect_adjective(a_lem, c, g_key, det_type=effective_det_kind)
                if is_start and not pieces and idx_a == 0:
                    a_inf = a_inf[0].upper() + a_inf[1:]
                pieces.append(a_inf)

            if np_info:
                n_col = f"{c.lower()}_{'pl' if is_plur else 'sg'}"
                n_form = np_info.get(n_col)
                if not n_form or n_form == "—":
                    n_form = noun_tok["text"]
            else:
                n_form = noun_tok["text"]
                if c == "Gen" and not is_plur and gender in ("Masc", "Neut") and not n_form.endswith("s"):
                    n_form = n_form + "s"

            pieces.append(n_form)
            forms[c] = " ".join(pieces)

        return forms, base_label

    def transform(
        self,
        text: str,
        cursor_pos: int,
        constituent_index: int | None = None,
        include_sentence_rewrites: bool = False,
        model: str = "qwen2.5-0.5b",
        syntax_engine: str = "spacy_valency",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        extracted = self.extract_constituents(text, cursor_pos, syntax_engine=syntax_engine)
        constituents = extracted["constituents"]
        if not constituents:
            return {
                "found": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "message": "No nominal or pronominal constituent found in the current sentence.",
                "constituents": [],
                "cases": [],
            }

        c_idx = extracted["active_index"] if constituent_index is None else max(0, min(len(constituents) - 1, constituent_index))
        active = constituents[c_idx]
        forms_by_case, base_label = self._decline_constituent_all_cases(active)

        sent_text: str = extracted["sentence"]
        rel_s, rel_e = active["rel_span"]
        left_in_sent = sent_text[:rel_s]
        right_in_sent = sent_text[rel_e:]

        # Score all 4 case variants inside the current sentence using the GPU LM
        ranker = self.prompter._get_ranker(model)
        unique_forms = list(dict.fromkeys(forms_by_case.values()))
        raw_lps = ranker.score_candidates(left_in_sent, unique_forms, right_in_sent)

        case_lps = {c: raw_lps.get(forms_by_case[c], -12.0) for c in CASES}
        # Add mild symbolic governance prior if preceded by a strict single-case preposition
        gov_p = (active.get("governing_preposition") or "").lower()
        from dehilfe.services.paradigms import PREPOSITION_VALENCY
        if gov_p in PREPOSITION_VALENCY:
            gc, _ = PREPOSITION_VALENCY[gov_p]
            if "|" not in gc and gc in case_lps:
                case_lps[gc] += 2.5

        max_lp = max(case_lps.values())
        exps = {c: math.exp(max(-20.0, case_lps[c] - max_lp)) for c in CASES}
        denom = sum(exps.values()) or 1.0
        probs = {c: round(exps[c] / denom, 4) for c in CASES}
        optimal_case = max(CASES, key=lambda c: probs[c])

        patched_optimal_sentence = left_in_sent + forms_by_case[optimal_case] + right_in_sent
        sentence_rewrites: dict[str, str] = {}
        if include_sentence_rewrites:
            raw_rewrites = self.rewriter.rewrite_batch(
                original_sentence=sent_text,
                constituent_forms=forms_by_case,
                optimal_case=optimal_case,
                patched_original_for_optimal=patched_optimal_sentence,
            )
            sentence_rewrites = self._verify_and_repair_rewrites(
                raw_rewrites=raw_rewrites,
                original_sentence=sent_text,
                constituent_forms=forms_by_case,
                optimal_case=optimal_case,
                active_constituent=active,
                parsed_tokens=extracted.get("tokens") or [],
            )

        case_options: list[dict[str, Any]] = []
        for c in CASES:
            case_options.append(
                {
                    "case": c,
                    "case_label": CASE_LABELS_DE[c],
                    "constituent_form": forms_by_case[c],
                    "constituent_replace_range": active["span"],
                    "fit_probability": probs[c],
                    "lm_logprob": round(case_lps[c], 3),
                    "is_optimal_for_sentence": c == optimal_case,
                    "is_current_surface": forms_by_case[c] == active["text"],
                    "adapted_sentence": sentence_rewrites.get(c),
                    "sentence_replace_range": extracted["sentence_span"],
                }
            )

        return {
            "found": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "model": ranker.model_name,
            "rewriter_model": self.rewriter.hf_id if include_sentence_rewrites else None,
            "sentence": sent_text,
            "sentence_span": extracted["sentence_span"],
            "active_constituent_index": c_idx,
            "constituent_summary": [
                {
                    "index": i,
                    "text": item["text"],
                    "span": item["span"],
                    "current_case": item["current_case"],
                    "role_label": item["constituent_label"],
                }
                for i, item in enumerate(constituents)
            ],
            "active_constituent": {
                "text": active["text"],
                "span": active["span"],
                "kind": active["kind"],
                "base_form": base_label,
                "current_case": active["current_case"],
                "role_label": active["constituent_label"],
                "optimal_case": optimal_case,
            },
            "cases": case_options,
        }
