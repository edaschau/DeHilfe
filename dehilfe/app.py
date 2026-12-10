"""FastAPI Backend Application for DeHilfe.

Exposes low-latency endpoints for:
  - /api/analyze       : LanguageTool grammar check + Case/Constituent syntax parsing (spaCy or Stanza)
  - /api/prompt        : Live Neuro-Symbolic German prompting & Tab-mode English->German context ranking
  - /api/paradigm      : Full noun/verb/adjective/article/preposition paradigm tables
  - /api/compare       : Side-by-side empirical comparison of spaCy vs Stanza and Qwen2.5-0.5B vs German BERT
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dehilfe.services.grammar_checker import GrammarCheckerService
from dehilfe.services.lexicon import LexiconService
from dehilfe.services.paradigms import (
    ARTICLE_TABLES,
    CASE_LABELS_DE,
    DATIVE_VERBS,
    GENITIVE_VERBS,
    PREPOSITION_VALENCY,
    inflect_adjective,
)
from dehilfe.services.prompter import DETERMINER_LOOKUP, NeuroSymbolicPrompter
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
        self.prompter = NeuroSymbolicPrompter(self.lexicon)


state: AppState | None = None


def get_state() -> AppState:
    global state
    if state is None:
        state = AppState()
    return state


@asynccontextmanager
async def lifespan(_app: FastAPI):
    s = get_state()
    yield
    s.grammar.close()


app = FastAPI(
    title="DeHilfe — German Grammar & Neuro-Symbolic Writing Assistant",
    version="0.1.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    s = get_state()
    return {
        "status": "ok",
        "lexicon_db": str(s.lexicon.db_path),
        "syntax_engines": ["spacy_valency", "stanza_valency"],
        "prompt_models": ["qwen2.5-0.5b", "german-bert"],
        "device": s.prompter.qwen_ranker.device,
    }


def _check_valency_case_errors(text: str, tokens: list[dict[str, Any]], lexicon: LexiconService) -> list[dict[str, Any]]:
    """Detect verb-valency and preposition case-agreement errors missed by standalone LanguageTool."""
    extra_issues: list[dict[str, Any]] = []
    if not tokens:
        return extra_issues

    # Deduplicate MWT tokens to surface tokens
    surf_tokens: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()
    for t in tokens:
        sp = (t["start"], t["end"])
        if sp in seen_spans:
            continue
        seen_spans.add(sp)
        surf_tokens.append(t)

    # Scan for Verb/Preposition governing strict case followed immediately by incompatible Article + (Adj) + Noun
    for i, tok in enumerate(surf_tokens):
        req_case: str | None = None
        governor_desc = ""
        tl = tok["text"].lower()
        lem = (tok.get("lemma") or tl).lower()

        if tok["pos"] == "verb" and lem in DATIVE_VERBS:
            req_case = "Dat"
            governor_desc = f"Das Verb »{lem}« erfordert den Dativ"
        elif tok["pos"] == "verb" and lem in GENITIVE_VERBS:
            req_case = "Gen"
            governor_desc = f"Das Verb »{lem}« erfordert den Genitiv"
        elif tok["pos"] == "preposition" and tl in PREPOSITION_VALENCY:
            gov_c, _ = PREPOSITION_VALENCY[tl]
            if "|" not in gov_c:
                req_case = gov_c
                governor_desc = f"Die Präposition »{tok['text']}« erfordert den {CASE_LABELS_DE[req_case]}"

        if not req_case or i + 2 >= len(surf_tokens):
            continue

        det_tok = surf_tokens[i + 1]
        det_low = det_tok["text"].lower()
        if det_low not in DETERMINER_LOOKUP:
            continue

        # Locate the NP head noun (i+2 or i+3 if an adjective intervenes)
        adj_tok: dict[str, Any] | None = None
        noun_tok: dict[str, Any] | None = None
        if surf_tokens[i + 2]["pos"] == "noun":
            noun_tok = surf_tokens[i + 2]
        elif i + 3 < len(surf_tokens) and surf_tokens[i + 2]["pos"] == "adjective" and surf_tokens[i + 3]["pos"] == "noun":
            adj_tok = surf_tokens[i + 2]
            noun_tok = surf_tokens[i + 3]

        if not noun_tok:
            continue

        paradigm = lexicon.get_full_paradigm(noun_tok["text"])
        np_info = paradigm.get("noun_paradigm")
        if not np_info:
            continue

        gender = np_info["gender"]
        is_plur = noun_tok.get("number") == "Plur" and noun_tok["text"] == np_info.get("nom_pl")
        g_key = "Plur" if is_plur else gender

        det_readings = DETERMINER_LOOKUP[det_low]
        # Check if the written determiner is actually valid for (req_case, g_key)!
        if any(r[0] == req_case and r[1] == g_key for r in det_readings):
            continue

        det_kind = det_readings[0][2]
        table_key = "definite" if det_kind == "definite" else "indefinite"
        correct_det = ARTICLE_TABLES[table_key][req_case][g_key]
        if correct_det == "—":
            correct_det = ARTICLE_TABLES["definite"][req_case][g_key]
        if det_tok["text"][0].isupper():
            correct_det = correct_det.capitalize()

        correct_noun = np_info[f"{req_case.lower()}_{'pl' if is_plur else 'sg'}"]
        if not correct_noun or correct_noun == "—":
            correct_noun = noun_tok["text"]

        parts = [correct_det]
        if adj_tok is not None:
            adj_lem = (adj_tok.get("lemma") or adj_tok["text"]).lower()
            parts.append(inflect_adjective(adj_lem, req_case, g_key, det_type=det_kind))
        parts.append(correct_noun)
        replacement = " ".join(parts)

        span_start = det_tok["start"]
        span_end = noun_tok["end"]
        err_text = text[span_start:span_end]
        if replacement != err_text:
            extra_issues.append(
                {
                    "offset": span_start,
                    "length": span_end - span_start,
                    "end": span_end,
                    "error_text": err_text,
                    "message": f"{governor_desc} ({CASE_LABELS_DE[req_case]} · {g_key}).",
                    "replacements": [replacement],
                    "rule_id": "DEHILFE_VALENCY_CASE",
                    "category": "CASUS_VALENZ",
                    "issue_type": "grammar",
                }
            )
    return extra_issues


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    s = get_state()
    syntax_res = s.syntax.analyze(req.text, engine=req.syntax_engine)
    if req.check_grammar:
        grammar_res = s.grammar.check(req.text)
        valency_issues = _check_valency_case_errors(req.text, syntax_res["tokens"], s.lexicon)
        existing_spans = {(m["offset"], m["end"]) for m in grammar_res["matches"]}
        for vi in valency_issues:
            if (vi["offset"], vi["end"]) not in existing_spans:
                grammar_res["matches"].append(vi)
        grammar_res["matches"].sort(key=lambda x: x["offset"])
    else:
        grammar_res = {"matches": [], "latency_ms": 0.0, "language": "de-DE"}
    return {
        "syntax": syntax_res,
        "grammar": grammar_res,
    }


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
