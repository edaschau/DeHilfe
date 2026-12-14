"""Syntactic Constituent & Whole-Sentence German Case Transformer (`Nom / Acc / Dat / Gen`).

Powered by:
  1. Symbolic Constituent Extractor & Declension Engine (exact 4-case inflection across
     Determiner/Possessive + Weak/Mixed/Strong Adjectives + Strong/Weak/Plural Noun or Pronoun)
  2. Contextual Case Fit Scorer (`Qwen2.5-0.5B` / `German BERT` on GPU)
  3. Local instruct LLM (`dehilfe.services.llm.InstructLLM`: Qwen3-4B-Instruct 4-bit, or Qwen2.5-1.5B fallback)
     Whole-Sentence Case Rewriter. It keeps the sentence's meaning and only adapts verb/voice/preposition so the
     whole sentence is grammatical with the constituent in the chosen case. Every candidate is verified
     (target case via the parser, no new grammar issues, content words preserved); if nothing passes, the plain
     constituent substitution is returned and flagged instead of an invented, unrelated sentence.
"""

from __future__ import annotations

import math
import re
import time
from typing import Any, Callable

from dehilfe.services.lexicon import LexiconService  # noqa: E402
from dehilfe.services.llm import InstructLLM  # noqa: E402
from dehilfe.services.text_utils import CHECK_POOL, content_overlap, noun_overlap  # noqa: E402
from dehilfe.services.paradigms import (  # noqa: E402
    ARTICLE_TABLES,
    CASE_LABELS_DE,
    CASES,
    GENDER_ARTICLES,
    PREPOSITION_VALENCY,
    PRONOUN_PARADIGMS,
    identify_determiner_family,
    inflect_adjective,
)
from dehilfe.services.syntax_engine import DualSyntaxService  # noqa: E402

JUDGE_MIN_PROB = 0.5
JUDGE_SUBSTITUTION_PROB = 0.85  # plain substitutions must convince the judge more strongly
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


_LOWER_DETERMINERS = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "eines",
    "kein", "keine", "keinen", "keinem", "keines", "mein", "meine", "meinen", "meinem", "meines",
    "dein", "deine", "deinen", "deinem", "deines", "sein", "seine", "seinen", "seinem", "seines",
    "ihr", "ihre", "ihren", "ihrem", "ihres", "unser", "unsere", "unseren", "unserem", "unseres",
    "dieser", "diese", "dieses", "diesen", "diesem", "jeder", "jede", "jedes", "jeden", "jedem",
    "ich", "mich", "mir", "meiner", "du", "dich", "dir", "deiner", "er", "ihn", "ihm", "seiner",
    "sie", "ihnen", "ihrer", "es", "wir", "uns", "euch", "euer", "wer", "wen", "wem", "wessen",
}


def _lower_first_if_determiner(np_text: str) -> str:
    first = np_text.split()[0].lower() if np_text.split() else ""
    return (np_text[0].lower() + np_text[1:]) if first in _LOWER_DETERMINERS and np_text else np_text


_CASE_SYSTEM_PROMPT = (
    "Du bist ein präziser Assistent für deutsche Grammatik. Du bekommst einen Satz und einen Ausdruck darin. "
    "Schreibe den Satz so um, dass der Ausdruck in der gewünschten Form und im gewünschten Kasus vorkommt. "
    "STRENGE REGELN: 1) Die Bedeutung des Satzes bleibt gleich. 2) Behalte alle anderen Wörter, Personen und Dinge bei; "
    "erfinde nichts Neues und ersetze keine Nomen. 3) Ändere nur, was für die Grammatik nötig ist: das Verb "
    "(z. B. durch ein bedeutungsgleiches Verb mit anderem Kasus), das Passiv oder eine Präposition. "
    "4) Der gesamte Satz muss grammatisch korrekt sein. 5) Gib NUR den einen umgeschriebenen Satz aus."
)

# One worked example per target case (meaning-preserving restructuring)
_CASE_SHOTS: dict[str, tuple[str, str, str, str]] = {
    "Nom": ("Die Katze beobachtet den kleinen Vogel.", "den kleinen Vogel", "der kleine Vogel",
            "Der kleine Vogel wird von der Katze beobachtet."),
    "Acc": ("Der Lehrer hilft dem neuen Schüler.", "dem neuen Schüler", "den neuen Schüler",
            "Der Lehrer unterstützt den neuen Schüler."),
    "Dat": ("Wir besuchen den alten Freund.", "den alten Freund", "dem alten Freund",
            "Wir statten dem alten Freund einen Besuch ab."),
    "Gen": ("Die Kinder bleiben bei dem schlechten Wetter zu Hause.", "dem schlechten Wetter",
            "des schlechten Wetters", "Die Kinder bleiben wegen des schlechten Wetters zu Hause."),
}

_CASE_HINTS = {
    "Nom": "Der Ausdruck wird Subjekt des Satzes (z. B. durch Passiv oder einen passenden Aktivsatz).",
    "Acc": "Der Ausdruck wird direktes Objekt eines Akkusativ-Verbs oder steht nach einer Akkusativ-Präposition.",
    "Dat": "Der Ausdruck steht nach einem Dativ-Verb oder einer Dativ-Präposition (mit, bei, zu, nach, von, aus).",
    "Gen": "Der Ausdruck steht nach einer Genitiv-Präposition (wegen, trotz, während, statt) oder als Genitivattribut.",
}


def _case_user_message(sentence: str, current_np: str, target_np_mid: str, case: str) -> str:
    return (
        f"Satz: {sentence.strip()}\n"
        f"Ausdruck im Satz: »{current_np}«\n"
        f"Gewünschte Form: »{target_np_mid}« ({CASE_LABELS_DE[case]})\n"
        f"Hinweis: {_CASE_HINTS[case]}\n"
        "Umgeschriebener Satz:"
    )


class InstructSentenceRewriter:
    """Whole-sentence case adaptation with the shared local instruct LLM."""

    def __init__(self, llm: InstructLLM) -> None:
        self.llm = llm

    @property
    def hf_id(self) -> str:
        return self.llm.model_id or ""

    def rewrite_batch(
        self,
        original_sentence: str,
        current_np: str,
        constituent_forms: dict[str, str],
        cases: list[str],
        temperature: float = 0.0,
        samples: int = 1,
    ) -> dict[str, list[str]]:
        """One parallel LLM batch: `samples` candidate sentences per requested target case."""
        keys: list[str] = []
        conversations: list[list[dict[str, str]]] = []
        for c in cases:
            ex_sent, ex_cur, ex_target, ex_out = _CASE_SHOTS[c]
            conv = [
                {"role": "system", "content": _CASE_SYSTEM_PROMPT},
                {"role": "user", "content": _case_user_message(ex_sent, ex_cur, ex_target, c)},
                {"role": "assistant", "content": ex_out},
                {
                    "role": "user",
                    "content": _case_user_message(
                        original_sentence, current_np, _lower_first_if_determiner(constituent_forms[c]), c
                    ),
                },
            ]
            for _ in range(samples):
                keys.append(c)
                conversations.append(conv)
        raws = self.llm.chat_batch(conversations, max_new_tokens=60, temperature=temperature)
        results: dict[str, list[str]] = {c: [] for c in cases}
        for c, raw in zip(keys, raws):
            lines = [ln.strip().strip("»«\"' ") for ln in raw.splitlines() if ln.strip()]
            first_line = lines[0] if lines else ""
            m_sent = SENT_BOUNDARY_RE.search(first_line)
            cleaned = m_sent.group(0).strip() if m_sent else first_line
            cleaned = (cleaned[0].upper() + cleaned[1:]) if cleaned else ""
            if cleaned and cleaned not in results[c]:
                results[c].append(cleaned)
        return results


class CaseTransformerService:
    """Extracts syntactic constituents around the cursor and transforms them across Nom/Acc/Dat/Gen."""

    def __init__(
        self,
        lexicon: LexiconService,
        syntax: DualSyntaxService,
        prompter: Any,
        llm: InstructLLM | None = None,
        issue_checker: Callable[[str], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.lexicon = lexicon
        self.syntax = syntax
        self.prompter = prompter
        self.llm = llm or InstructLLM()
        self.rewriter = InstructSentenceRewriter(self.llm)
        # callable(text) -> merged LanguageTool + valency issues (injected by the app)
        self.issue_checker = issue_checker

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

    def _is_rewrite_valid(
        self,
        candidate: str,
        original: str,
        target_case: str,
        target_np: str,
        same_form_cases: set[str],
        original_issue_count: int,
        require_nominative: bool = False,
        check_roles: bool = False,
    ) -> bool:
        """A rewrite is accepted only if it keeps the meaning, shows `target_np` in `target_case` and adds no issues."""
        if not candidate or len(candidate.strip()) < 4:
            return False
        idx = candidate.lower().find(target_np.lower())
        if idx < 0:
            return False
        # Meaning guard: every noun of the original must survive; verbs/prepositions may change
        if content_overlap(original, candidate) < 0.5 or noun_overlap(original, candidate) < 1.0:
            return False

        end_idx = idx + len(target_np)
        parsed = self.syntax.analyze(candidate, engine="spacy_valency")["tokens"]
        span_toks = [t for t in parsed if t["start"] >= idx and t["end"] <= end_idx]
        if not span_toks:
            return False
        detected = span_toks[-1].get("gram_case") or span_toks[0].get("gram_case")
        # Syncretic forms (e.g. neuter Nom = Akk, feminine Dat = Gen) cannot be told apart by the surface form
        if detected != target_case and detected not in same_form_cases:
            return False
        if check_roles:
            # Plain substitution only: the parsed grammatical function must fit the case (rejects
            # *'das Buch den Professor' = genitive attribute in Akkusativ, or *'Mich sehe …' = subject in Akkusativ)
            role_case = {"sb": "Nom", "pd": "Nom", "oa": "Acc", "oa2": "Acc", "da": "Dat", "og": "Gen", "ag": "Gen"}
            expected = role_case.get(span_toks[-1].get("dep_label") or "")
            if expected is not None and expected != target_case and expected not in same_form_cases:
                return False
        # A finite clause keeps its Nominativ subject (rejects e.g. *'Mich sehe den Hund')
        if require_nominative and not any(
            t["pos"] in ("noun", "pronoun") and t.get("gram_case") == "Nom" for t in parsed
        ):
            return False

        if self.issue_checker is not None and len(self.issue_checker(candidate)) > original_issue_count:
            return False
        return True

    def _adapt_sentences(
        self,
        original: str,
        active: dict[str, Any],
        forms_by_case: dict[str, str],
        optimal_case: str,
        patched_optimal: str,
        left_in_sent: str,
        right_in_sent: str,
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Meaning-preserving whole-sentence variants per case plus a status per case.

        status: 'current' (constituent already fits), 'adapted' (verified LLM rewrite), 'substituted' (plain
        replacement of the constituent that is already grammatical) or 'unavailable' (no stimmiger Satz found).
        """
        sentences: dict[str, str] = {optimal_case: patched_optimal}
        status: dict[str, str] = {optimal_case: "current"}
        pending = [c for c in CASES if c != optimal_case]
        original_issues = len(self.issue_checker(original)) if self.issue_checker is not None else 0
        original_tokens = self.syntax.analyze(original, engine="spacy_valency")["tokens"]
        needs_nom = any(t["pos"] in ("noun", "pronoun") and t.get("gram_case") == "Nom" for t in original_tokens)

        def _heuristic_ok(cand: str, c: str, check_roles: bool = False) -> bool:
            same = {k for k, v in forms_by_case.items() if v == forms_by_case[c]}
            return (
                bool(cand)
                and cand.strip().lower() != original.strip().lower()
                and self._is_rewrite_valid(
                    cand, original, c, forms_by_case[c], same, original_issues, needs_nom, check_roles=check_roles
                )
            )

        def _judge_probs(cands: list[tuple[str, str]]) -> list[float]:
            """LLM judge: grammatical, natural and same meaning (skipped for the weak fallback model)."""
            if not cands:
                return []
            if not self.llm.can_judge:
                return [1.0] * len(cands)
            return self.llm.judge_sentences([(original, cand) for _c, cand in cands])

        # Round 1 asks for a greedy answer and 5 samples per case, all at once; round 2 is a hotter retry.
        for specs in (((0.0, 1), (0.7, 5)), ((1.0, 6),)):
            if not pending:
                break
            batches = [
                CHECK_POOL.submit(
                    self.rewriter.rewrite_batch, original, active["text"], forms_by_case, list(pending), temp, n
                )
                for temp, n in specs
            ]
            cands: dict[str, list[str]] = {c: [] for c in pending}
            for fut in batches:
                for c, lst in fut.result().items():
                    cands[c].extend(x for x in lst if x not in cands[c])
            jobs = [(c, cand) for c in pending for cand in cands[c]]
            oks = list(CHECK_POOL.map(lambda j: _heuristic_ok(j[1], j[0]), jobs))  # parser + LanguageTool
            passing = [j for j, ok in zip(jobs, oks) if ok]
            probs = _judge_probs(passing)
            best: dict[str, tuple[float, str]] = {}
            for (c, cand), p in zip(passing, probs):
                if p >= JUDGE_MIN_PROB and (c not in best or p > best[c][0]):
                    best[c] = (p, cand)
            for c in list(pending):
                if c in best and best[c][1] not in sentences.values():
                    sentences[c] = best[c][1]
                    status[c] = "adapted"
            pending = [c for c in pending if c not in sentences]

        # Plain substitution is only offered when it is already grammatical (e.g. a Dativ object after an
        # Akkusativ verb is not); otherwise there is no whole-sentence variant and the UI says so.
        patched_by_case = {c: left_in_sent + forms_by_case[c] + right_in_sent for c in pending}
        subst_ok = list(CHECK_POOL.map(lambda c: _heuristic_ok(patched_by_case[c], c, check_roles=True), pending))
        cand_cases = [c for c, ok in zip(pending, subst_ok) if ok]
        subst_probs = _judge_probs([(c, patched_by_case[c]) for c in cand_cases])
        accepted = {c for c, p in zip(cand_cases, subst_probs) if p >= JUDGE_SUBSTITUTION_PROB}
        for c in pending:
            if c in accepted and patched_by_case[c] not in sentences.values():
                sentences[c] = patched_by_case[c]
                status[c] = "substituted"
            else:
                status[c] = "unavailable"
        return sentences, status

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
        rewrite_status: dict[str, str] = {}
        if include_sentence_rewrites:
            sentence_rewrites, rewrite_status = self._adapt_sentences(
                original=sent_text,
                active=active,
                forms_by_case=forms_by_case,
                optimal_case=optimal_case,
                patched_optimal=patched_optimal_sentence,
                left_in_sent=left_in_sent,
                right_in_sent=right_in_sent,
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
                    "adapted_status": rewrite_status.get(c),
                    "sentence_replace_range": extracted["sentence_span"],
                }
            )

        return {
            "found": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "model": ranker.model_name,
            "rewriter_model": self.llm.model_id if include_sentence_rewrites else None,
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
