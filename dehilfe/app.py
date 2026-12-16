"""FastAPI Backend Application for DeHilfe.

Exposes low-latency endpoints for:
  - /api/analyze       : LanguageTool grammar check + Case/Constituent syntax parsing (spaCy or Stanza)
  - /api/prompt        : Live Neuro-Symbolic German prompting & Tab-mode English->German context ranking
  - /api/paradigm      : Full noun/verb/adjective/article/preposition paradigm tables
  - /api/rewrite       : Grammarly/DeepL-Write-style verified rewrite options for the active sentence
  - /api/compare       : Side-by-side empirical comparison of spaCy vs Stanza and Qwen2.5-0.5B vs German BERT
"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dehilfe.services.case_transformer import CaseTransformerService, _find_active_sentence_span
from dehilfe.services.english_matcher import EnglishMatcher
from dehilfe.services.grammar_checker import GrammarCheckerService
from dehilfe.services.lexicon import LexiconService
from dehilfe.services.llm import InstructLLM
from dehilfe.services.paradigms import (
    ARTICLE_TABLES,
    CASE_LABELS_DE,
    COPULA_VERBS,
    DATIVE_VERBS,
    DITRANSITIVE_VERBS,
    GENDER_ARTICLES,
    GENITIVE_VERBS,
    PREPOSITION_VALENCY,
    identify_determiner_family,
    inflect_adjective,
)
from dehilfe.services.prompter import DETERMINER_LOOKUP, NeuroSymbolicPrompter
from dehilfe.services.rewriter import SentenceRewriteService
from dehilfe.services.text_utils import IO_POOL
from dehilfe.services.syntax_engine import DualSyntaxService

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AnalyzeRequest(BaseModel):
    text: str = Field(default="")
    syntax_engine: str = Field(default="spacy_valency", description="spacy_valency or stanza_valency")
    check_grammar: bool = Field(default=True)


class PromptRequest(BaseModel):
    text: str = Field(default="")
    cursor_pos: int | None = Field(default=None)
    mode: str = Field(default="german", description="'german' or 'english'")
    english_query: str = Field(default="")
    model: str = Field(default="qwen2.5-0.5b", description="'qwen2.5-0.5b' or 'german-bert'")
    limit: int = Field(default=8, ge=1, le=20)


class TransformCaseRequest(BaseModel):
    text: str = Field(default="")
    cursor_pos: int = Field(default=0)
    constituent_index: int | None = Field(default=None)
    include_sentence_rewrites: bool = Field(default=False)
    model: str = Field(default="qwen2.5-0.5b")
    syntax_engine: str = Field(default="spacy_valency")


class RewriteRequest(BaseModel):
    text: str = Field(default="")
    cursor_pos: int = Field(default=0)
    max_options: int = Field(default=6, ge=1, le=10)


class CompareRequest(BaseModel):
    text: str = Field(default="")
    cursor_pos: int | None = Field(default=None)
    english_query: str | None = Field(default=None)
    limit: int = Field(default=6, ge=1, le=12)


class AppState:
    def __init__(self) -> None:
        self.lexicon = LexiconService()
        self.grammar = GrammarCheckerService()
        self.syntax = DualSyntaxService()
        self.english_matcher = EnglishMatcher(self.lexicon)
        self.prompter = NeuroSymbolicPrompter(self.lexicon, english_matcher=self.english_matcher)
        self.llm = InstructLLM()
        self.llm_status = "idle"
        # LLM candidates are judged by LanguageTool only: the valency check relies on the spaCy parse, which
        # mislabels fronted/passive objects (e.g. 'Dem Studenten wird das Buch gezeigt') as subjects.
        self.case_transformer = CaseTransformerService(
            self.lexicon, self.syntax, self.prompter, llm=self.llm, issue_checker=self.lt_issues_for_text
        )
        self.rewriter = SentenceRewriteService(
            self.llm, fix_checker=self.issues_for_text, quality_checker=self.lt_issues_for_text
        )

    def warmup_llm_async(self) -> None:
        """Load the instruct LLM in the background so the first Kasus/rewrite request is not a cold start."""
        self.llm_status = "loading"

        def _run() -> None:
            try:
                self.llm._ensure_loaded()
                self.llm_status = "ready"
            except Exception as exc:  # surfaced in /api/health instead of silently hanging the menu
                self.llm_status = f"error: {exc}"

        threading.Thread(target=_run, name="llm-warmup", daemon=True).start()

    def lt_issues_for_text(self, text: str) -> list[dict[str, Any]]:
        return list(self.grammar.check(text)["matches"])

    def issues_for_text(self, text: str) -> list[dict[str, Any]]:
        """LanguageTool + valency/determiner issues for `text` (same merge as /api/analyze)."""
        lt_future = IO_POOL.submit(self.grammar.check, text)  # LanguageTool (HTTP) overlaps with the parse
        syntax_res = self.syntax.analyze(text, engine="spacy_valency")
        _, valency_issues = _verify_all_determiner_agreements(text, syntax_res["tokens"], self.lexicon)
        matches = list(lt_future.result()["matches"])
        existing = {(m["offset"], m["end"]) for m in matches}
        matches.extend(vi for vi in valency_issues if (vi["offset"], vi["end"]) not in existing)
        return sorted(matches, key=lambda m: m["offset"])


state: AppState | None = None


def get_state() -> AppState:
    global state
    if state is None:
        state = AppState()
    return state


@asynccontextmanager
async def lifespan(_app: FastAPI):
    s = get_state()
    s.english_matcher.warmup_async()
    s.warmup_llm_async()
    yield
    s.grammar.close()


app = FastAPI(
    title="DeHilfe — German Grammar & Neuro-Symbolic Writing Assistant",
    version="0.1.0",
    lifespan=lifespan,
)


class RevalidatedStaticFiles(StaticFiles):
    """Assets are revalidated on every load, so a pulled app.js is never hidden behind a stale browser cache."""

    async def get_response(self, path: str, scope: Any) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/static", RevalidatedStaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"), headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
def health() -> dict[str, Any]:
    s = get_state()
    return {
        "status": "ok",
        "lexicon_db": str(s.lexicon.db_path),
        "syntax_engines": ["spacy_valency", "stanza_valency"],
        "prompt_models": ["qwen2.5-0.5b", "german-bert"],
        "device": s.prompter.qwen_ranker.device,
        "english_index": s.english_matcher.index.status,
        "cuda_available": torch.cuda.is_available(),
        "llm_status": s.llm_status,
        "llm": s.llm.info(),
    }


def _verify_all_determiner_agreements(
    text: str,
    tokens: list[dict[str, Any]],
    lexicon: LexiconService,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify every [Article/Possessive] + (Adj*) + [Noun] across the text.

    Returns:
      - determiner_checks: green ('valid') and red ('invalid') spans for live in-editor highlighting
      - valency_issues: LanguageTool-shaped error diagnostics with quick-fix replacements for invalid spans
    """
    det_checks: list[dict[str, Any]] = []
    extra_issues: list[dict[str, Any]] = []
    if not tokens:
        return det_checks, extra_issues

    surf_tokens: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()
    for t in tokens:
        sp = (t["start"], t["end"])
        if sp not in seen_spans:
            seen_spans.add(sp)
            surf_tokens.append(t)

    # Track clause verb & subject state across sentences/clauses
    clause_verb_lemma: str | None = None
    clause_has_subject = False
    clause_has_dative_np = False

    i = 0
    while i < len(surf_tokens):
        tok = surf_tokens[i]
        if tok["text"] in (".", "!", "?", ";") or tok["text"] == ",":
            clause_verb_lemma = None
            clause_has_subject = False
            clause_has_dative_np = False
            i += 1
            continue

        if tok["pos"] == "verb" and tok.get("verb_form") != "Part":
            v_lem = (tok.get("lemma") or tok["text"]).lower()
            if v_lem not in ("haben", "sein", "werden") or clause_verb_lemma is None:
                clause_verb_lemma = v_lem
            i += 1
            continue

        if tok["pos"] == "pronoun" and tok.get("constituent") == "subject":
            clause_has_subject = True
            i += 1
            continue
        if tok["pos"] == "pronoun" and tok.get("gram_case") == "Dat":
            clause_has_dative_np = True
            i += 1
            continue

        det_low = tok["text"].lower()
        if det_low not in DETERMINER_LOOKUP:
            i += 1
            continue

        # Collect optional intervening adjective(s) + head noun
        adj_toks: list[dict[str, Any]] = []
        j = i + 1
        while j < len(surf_tokens) and surf_tokens[j]["pos"] == "adjective":
            adj_toks.append(surf_tokens[j])
            j += 1

        if j >= len(surf_tokens) or surf_tokens[j]["pos"] != "noun":
            i += 1
            continue

        noun_tok = surf_tokens[j]
        paradigm = lexicon.get_full_paradigm(noun_tok["text"])
        np_info = paradigm.get("noun_paradigm")
        lex_info = paradigm.get("lexeme") or {}
        if not np_info:
            i = j + 1
            continue

        gender = np_info["gender"]
        lemma = lex_info.get("lemma") or np_info["nom_sg"]
        base_label = f"{GENDER_ARTICLES.get(gender, 'der')} {lemma}"
        is_plur = (
            noun_tok.get("number") == "Plur"
            and np_info.get("nom_pl") not in (None, "—")
            and noun_tok["text"] in (np_info.get("nom_pl"), np_info.get("dat_pl"))
        )
        g_key = "Plur" if is_plur else gender

        # Determine syntactically allowed case(s) for this NP!
        prev_tok = surf_tokens[i - 1] if i > 0 else None
        allowed_cases: list[str] = []
        governor_desc = ""

        if prev_tok and prev_tok["pos"] == "preposition" and prev_tok["text"].lower() in PREPOSITION_VALENCY:
            gov_c, _ = PREPOSITION_VALENCY[prev_tok["text"].lower()]
            allowed_cases = gov_c.split("|")
            governor_desc = f"Die Präposition »{prev_tok['text']}« erfordert {'/'.join(CASE_LABELS_DE[c] for c in allowed_cases)}"
        elif prev_tok and prev_tok["pos"] == "noun":
            # Post-nominal Genitiv attribute (e.g. 'das Auto meines Vaters') — also allow Dat/Acc if ditransitive object pair
            if noun_tok.get("dep_label") in ("ag", "nmod") or noun_tok.get("gram_case") == "Gen":
                allowed_cases = ["Gen"]
                governor_desc = "Genitivattribut nach Nomen"
            else:
                allowed_cases = ["Acc", "Gen"]
                governor_desc = "Objekt / Genitivattribut"
        elif not clause_has_subject and clause_verb_lemma is None:
            allowed_cases = ["Nom"]
            clause_has_subject = True
            governor_desc = "Subjekt im Nominativ"
        elif clause_verb_lemma in COPULA_VERBS:
            allowed_cases = ["Nom"]
            governor_desc = f"Kopulaverb »{clause_verb_lemma}« erfordert den Nominativ"
        elif clause_verb_lemma in DATIVE_VERBS:
            allowed_cases = ["Dat"]
            governor_desc = f"Das Verb »{clause_verb_lemma}« erfordert den Dativ"
        elif clause_verb_lemma in GENITIVE_VERBS:
            allowed_cases = ["Gen"]
            governor_desc = f"Das Verb »{clause_verb_lemma}« erfordert den Genitiv"
        elif clause_verb_lemma in DITRANSITIVE_VERBS:
            if not clause_has_dative_np:
                allowed_cases = ["Dat", "Acc"]
                governor_desc = f"Verb »{clause_verb_lemma}« erwartet Dativ- oder Akkusativobjekt"
            else:
                allowed_cases = ["Acc"]
                governor_desc = f"Direktes Objekt von »{clause_verb_lemma}« erfordert den Akkusativ"
        elif clause_has_subject and clause_verb_lemma is not None:
            allowed_cases = ["Acc"]
            governor_desc = f"Transitives Verb »{clause_verb_lemma}« erfordert den Akkusativ"
        else:
            allowed_cases = [noun_tok.get("gram_case") or "Nom"]
            governor_desc = f"Erwarteter Kasus: {CASE_LABELS_DE.get(allowed_cases[0], allowed_cases[0])}"

        fam = identify_determiner_family(tok["text"])
        det_family = fam[0] if fam else "definite"
        det_kind = fam[1] if fam else "definite"

        det_readings = DETERMINER_LOOKUP.get(det_low, [])
        matched_case: str | None = None
        for r_c, r_g, _, _ in det_readings:
            if r_c in allowed_cases and r_g == g_key:
                matched_case = r_c
                break

        # Also check adjective inflection if present
        adj_ok = True
        if matched_case is not None and adj_toks:
            for a_t in adj_toks:
                a_lem = (a_t.get("lemma") or a_t["text"]).lower()
                exp_adj = inflect_adjective(a_lem, matched_case, g_key, det_type=det_kind)
                if exp_adj.lower() != a_t["text"].lower():
                    adj_ok = False
                    break

        if matched_case == "Dat":
            clause_has_dative_np = True

        if matched_case is not None and adj_ok:
            det_checks.append(
                {
                    "status": "valid",
                    "span": [tok["start"], tok["end"]],
                    "np_span": [tok["start"], noun_tok["end"]],
                    "det_text": tok["text"],
                    "noun_text": noun_tok["text"],
                    "base_article": base_label,
                    "case": matched_case,
                    "case_label": CASE_LABELS_DE[matched_case],
                    "message": f"✓ '{tok['text']}' ist korrekt ({CASE_LABELS_DE[matched_case]} · Basis: {base_label})",
                    "replacements": [],
                }
            )
        else:
            target_c = allowed_cases[0]
            cand_families = [det_family] + [f for f in ("definite", "possessive_mein", "indefinite") if f != det_family]
            replacements: list[str] = []
            for cfam in cand_families:
                c_det = ARTICLE_TABLES[cfam][target_c][g_key]
                if c_det == "—":
                    continue
                if tok["text"][0].isupper():
                    c_det = c_det[0].upper() + c_det[1:]
                c_kind = "definite" if cfam in ("definite", "demonstrative_dieser") else "indefinite"
                parts = [c_det]
                for a_t in adj_toks:
                    a_lem = (a_t.get("lemma") or a_t["text"]).lower()
                    parts.append(inflect_adjective(a_lem, target_c, g_key, det_type=c_kind))
                corr_noun = np_info.get(f"{target_c.lower()}_{'pl' if is_plur else 'sg'}")
                if not corr_noun or corr_noun == "—":
                    corr_noun = noun_tok["text"]
                parts.append(corr_noun)
                rep_str = " ".join(parts)
                if rep_str not in replacements:
                    replacements.append(rep_str)

            span_start = tok["start"]
            span_end = noun_tok["end"]
            err_text = text[span_start:span_end]
            msg = f"{governor_desc} ({CASE_LABELS_DE[target_c]} · Basis: {base_label})."
            det_checks.append(
                {
                    "status": "invalid",
                    "span": [tok["start"], tok["end"]],
                    "np_span": [span_start, span_end],
                    "det_text": tok["text"],
                    "noun_text": noun_tok["text"],
                    "base_article": base_label,
                    "case": target_c,
                    "case_label": CASE_LABELS_DE[target_c],
                    "message": msg,
                    "replacements": replacements[:4],
                }
            )
            if replacements and replacements[0] != err_text:
                extra_issues.append(
                    {
                        "offset": span_start,
                        "length": span_end - span_start,
                        "end": span_end,
                        "error_text": err_text,
                        "message": msg,
                        "replacements": replacements[:4],
                        "rule_id": "DEHILFE_VALENCY_CASE",
                        "category": "CASUS_VALENZ",
                        "issue_type": "grammar",
                    }
                )

        i = j + 1

    return det_checks, extra_issues


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    s = get_state()
    lt_future = IO_POOL.submit(s.grammar.check, req.text) if req.check_grammar else None
    syntax_res = s.syntax.analyze(req.text, engine=req.syntax_engine)
    det_checks, valency_issues = _verify_all_determiner_agreements(req.text, syntax_res["tokens"], s.lexicon)

    if lt_future is not None:
        grammar_res = lt_future.result()
        existing_spans = {(m["offset"], m["end"]) for m in grammar_res["matches"]}
        for vi in valency_issues:
            if (vi["offset"], vi["end"]) not in existing_spans:
                grammar_res["matches"].append(vi)
        grammar_res["matches"].sort(key=lambda x: x["offset"])
    else:
        grammar_res = {"matches": valency_issues, "latency_ms": 0.0, "language": "de-DE"}

    return {
        "syntax": syntax_res,
        "determiner_checks": det_checks,
        "grammar": grammar_res,
    }


@app.post("/api/transform_case")
def transform_case(req: TransformCaseRequest) -> dict[str, Any]:
    s = get_state()
    return s.case_transformer.transform(
        text=req.text,
        cursor_pos=req.cursor_pos,
        constituent_index=req.constituent_index,
        include_sentence_rewrites=req.include_sentence_rewrites,
        model=req.model,
        syntax_engine=req.syntax_engine,
    )


@app.post("/api/rewrite")
def rewrite(req: RewriteRequest) -> dict[str, Any]:
    s = get_state()
    start, end, segment = _find_active_sentence_span(req.text, req.cursor_pos)
    lead = len(segment) - len(segment.lstrip())
    trail = len(segment) - len(segment.rstrip())
    result = s.rewriter.rewrite(segment.strip(), max_options=req.max_options)
    result["sentence_span"] = [start + lead, end - trail]
    return result


@app.post("/api/prompt")
def prompt(req: PromptRequest) -> dict[str, Any]:
    s = get_state()
    if req.mode == "english":
        return s.prompter.suggest_from_english(
            english_query=req.english_query,
            text=req.text,
            cursor_pos=req.cursor_pos,
            model=req.model,
            limit=req.limit,
        )
    return s.prompter.suggest_german(
        text=req.text,
        cursor_pos=req.cursor_pos,
        model=req.model,
        limit=req.limit,
    )


@app.get("/api/paradigm")
def paradigm(word: str = Query(default="", description="German surface word or lemma")) -> dict[str, Any]:
    s = get_state()
    return s.lexicon.get_full_paradigm(word)


@app.post("/api/compare")
def compare(req: CompareRequest) -> dict[str, Any]:
    s = get_state()
    syntax_cmp = s.syntax.compare(req.text)
    prompt_cmp = s.prompter.compare_models(
        text=req.text,
        cursor_pos=req.cursor_pos,
        english_query=req.english_query,
        limit=req.limit,
    )
    return {
        "syntax_comparison": syntax_cmp,
        "prompt_comparison": prompt_cmp,
    }
