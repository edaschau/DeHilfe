"""Fast English -> German lemma matching for the Ctrl+E mode. No LLM is involved.

Per query:
  1. Typo correction: an English token that is unknown (or a very rare word) is replaced by a frequent English
     word from the lexicon's glosses that is one or two edits away (SymSpell symmetric-delete index).
  2. Three candidate sources run in parallel on the corrected query:
       lexical    exact headword / full-text match in the lexicon          (LexiconService.search_english)
       mt         Helsinki-NLP/opus-mt-en-de (Marian, 75M) beam n-best     -> lexicon lemma
       embedding  intfloat/multilingual-e5-small (118M) nearest lexemes    over "lemma (pos): English gloss"
  3. Reciprocal-rank fusion (k = 60) of the three ranked lists gives the lexeme ranking.

The embedding index is built once from the lexicon (a few minutes on a GPU) and cached in .cache/english_match/.
Until it is ready the matcher runs without the embedding source, so the UI never blocks on it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from dehilfe.services.lexicon import LexiconService

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_CACHE_DIR = REPO_ROOT / ".cache" / "huggingface"
HF_HUB_CACHE = HF_CACHE_DIR / "hub"
INDEX_DIR = REPO_ROOT / ".cache" / "english_match"
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))

MT_MODEL = "Helsinki-NLP/opus-mt-en-de"
EMBED_MODEL = "intfloat/multilingual-e5-small"
RRF_K = 60
SOURCE_TOP = 12
MT_NBEST = 8
MATCH_BONUS_MAX = 1.6  # added to the lexical bonus of the prompter, scaled by the fused score
ALT_WEIGHT = 0.6  # weight of the alternative (runner-up correction) in the fusion


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _from_pretrained(loader: Any, model_id: str, **kwargs: Any) -> Any:
    """Load from the local Hugging Face cache first; download only if missing."""
    try:
        return loader.from_pretrained(model_id, cache_dir=str(HF_HUB_CACHE), local_files_only=True, **kwargs)
    except Exception:
        return loader.from_pretrained(model_id, cache_dir=str(HF_HUB_CACHE), **kwargs)


class EnglishTypoCorrector:
    """SymSpell over the English vocabulary of the lexicon. Rare known words are kept unless a far more frequent
    one-edit neighbour exists (so 'wether' becomes 'weather' but 'dog' is never touched)."""

    COMMON_WORD = 4  # occurrences in the lexicon glosses above which a word is trusted as is
    RARE_RATIO = 30  # a neighbour must be this many times more frequent to replace a known rare word
    ALT_MIN_RATIO = 0.05  # runner-up correction is only considered if it is at least this frequent

    def __init__(self, lexicon: LexiconService) -> None:
        self._lexicon = lexicon
        self._lock = threading.Lock()
        self._sym: Any = None
        self._counts: Counter = Counter()

    def ensure_built(self) -> None:
        with self._lock:
            if self._sym is not None:
                return
            from symspellpy import SymSpell

            counts = self._lexicon.english_word_counts()
            sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
            for word, count in counts.items():
                sym.create_dictionary_entry(word, int(count))
            self._counts, self._sym = counts, sym

    def _ranked_fixes(self, token: str) -> list[str]:
        """Correction candidates for one token, best first (empty when the token is trusted as it is)."""
        from symspellpy import Verbosity

        if len(token) < 3:
            return []
        count = self._counts.get(token, 0)
        if count >= self.COMMON_WORD:
            return []
        max_edits = 1 if len(token) <= 3 else 2
        cands = [s for s in self._sym.lookup(token, Verbosity.ALL, max_edit_distance=max_edits) if s.term != token]
        if not cands:
            return []
        cands.sort(key=lambda s: (s.distance, -s.count))
        best = cands[0]
        if count and not (best.distance == 1 and best.count >= self.RARE_RATIO * count):
            return []  # a known but rare word is only replaced by a clearly more frequent neighbour
        return [s.term for s in cands[:2]]

    def correct(self, query: str) -> tuple[str, list[dict[str, str]], str | None]:
        """Returns (best corrected query, changes, alternative query).

        The alternative swaps in the runner-up correction of the most uncertain token, so that the matcher can
        also consider e.g. 'dog' next to 'go' for 'dgo' or 'read' next to 'red' for 'raed'."""
        self.ensure_built()
        words: list[str] = []
        changes: list[dict[str, str]] = []
        uncertain: tuple[float, int, str] | None = None
        for idx, token in enumerate(_tokens(query)):
            fixes = self._ranked_fixes(token)
            if not fixes:
                words.append(token)
                continue
            words.append(fixes[0])
            changes.append({"from": token, "to": fixes[0]})
            if len(fixes) > 1:
                ratio = self._counts.get(fixes[1], 1) / max(self._counts.get(fixes[0], 1), 1)
                if uncertain is None or ratio > uncertain[0]:
                    uncertain = (ratio, idx, fixes[1])
        alternative = None
        if uncertain is not None and uncertain[0] >= self.ALT_MIN_RATIO:
            alt_words = list(words)
            alt_words[uncertain[1]] = uncertain[2]
            alternative = " ".join(alt_words)
        return " ".join(words), changes, alternative


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


class FastEnDeTranslator:
    """Marian EN->DE (opus-mt-en-de, CC-BY-4.0): beam-search n-best translations of a short English phrase."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tok: Any = None
        self._mdl: Any = None
        self._device = "cpu"

    def ensure_loaded(self) -> None:
        with self._lock:
            if self._mdl is not None:
                return
            from transformers import MarianMTModel, MarianTokenizer

            tok = _from_pretrained(MarianTokenizer, MT_MODEL)
            mdl = _from_pretrained(MarianMTModel, MT_MODEL)
            mdl.generation_config.max_length = None  # only max_new_tokens should apply
            self._device = _device()
            mdl = mdl.to(self._device).eval()
            if self._device == "cuda":
                mdl = mdl.half()
            self._tok, self._mdl = tok, mdl

    def translate(self, text: str, n: int = MT_NBEST) -> list[str]:
        self.ensure_loaded()
        with self._lock, torch.inference_mode():
            enc = self._tok([text], return_tensors="pt").to(self._device)
            out = self._mdl.generate(**enc, num_beams=max(n, 4), num_return_sequences=n, max_new_tokens=24)
        return self._tok.batch_decode(out, skip_special_tokens=True)


class MultilingualEmbeddingIndex:
    """Cross-lingual nearest-lexeme search over 'lemma (pos): English gloss' (multilingual-e5-small)."""

    def __init__(self, lexicon: LexiconService) -> None:
        self._lexicon = lexicon
        self._build_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._model: Any = None
        self._device = _device()
        self._emb: torch.Tensor | None = None
        self._ids: np.ndarray | None = None
        self.status = "missing"  # missing | building | ready | error
        self.error = ""

    @staticmethod
    def paths() -> tuple[Path, Path, Path]:
        return INDEX_DIR / "e5s_embeddings.npy", INDEX_DIR / "e5s_ids.npy", INDEX_DIR / "e5s_meta.json"

    @staticmethod
    def _fingerprint(rows: list[tuple[int, str, str, str]]) -> str:
        digest = hashlib.sha1()
        for lid, lemma, pos, gloss in rows:
            digest.update(f"{lid}\t{lemma}\t{pos}\t{gloss}\n".encode("utf-8"))
        return digest.hexdigest()

    def _get_model(self) -> Any:
        with self._model_lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                try:
                    self._model = SentenceTransformer(
                        EMBED_MODEL, device=self._device, cache_folder=str(HF_HUB_CACHE), local_files_only=True
                    )
                except Exception:
                    self._model = SentenceTransformer(EMBED_MODEL, device=self._device, cache_folder=str(HF_HUB_CACHE))
            return self._model

    def _install(self, emb: np.ndarray, ids: np.ndarray) -> None:
        if self._device == "cuda":
            self._emb = torch.as_tensor(emb.astype(np.float16)).to(self._device)
        else:
            self._emb = torch.as_tensor(emb.astype(np.float32))
        self._ids = ids
        self.status = "ready"

    def _load_cached(self, fingerprint: str) -> bool:
        emb_p, ids_p, meta_p = self.paths()
        if not (emb_p.is_file() and ids_p.is_file() and meta_p.is_file()):
            return False
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("model") != EMBED_MODEL or meta.get("fingerprint") != fingerprint:
            return False
        self._install(np.load(emb_p), np.load(ids_p))
        return True

    def _build(self, rows: list[tuple[int, str, str, str]], fingerprint: str) -> None:
        texts = [f"passage: {lemma} ({pos}): {gloss[:160]}" for _lid, lemma, pos, gloss in rows]
        model = self._get_model()
        with self._model_lock:
            emb = model.encode(
                texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            ).astype(np.float16)
        ids = np.asarray([row[0] for row in rows], dtype=np.int64)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        emb_p, ids_p, meta_p = self.paths()
        np.save(emb_p, emb)
        np.save(ids_p, ids)
        meta_p.write_text(
            json.dumps({"model": EMBED_MODEL, "rows": len(rows), "dim": int(emb.shape[1]), "fingerprint": fingerprint}),
            encoding="utf-8",
        )
        self._install(emb, ids)

    def ensure_ready(self) -> bool:
        """Load the cached index, or build it (blocking). Safe to call from several threads."""
        with self._build_lock:
            if self.status == "ready":
                return True
            try:
                rows = self._lexicon.lexeme_embedding_rows()
                fingerprint = self._fingerprint(rows)
                if not self._load_cached(fingerprint):
                    self.status = "building"
                    self._build(rows, fingerprint)
                return True
            except Exception as exc:  # the matcher keeps working without embeddings
                self.status = "error"
                self.error = f"{type(exc).__name__}: {exc}"
                return False

    def search(self, query: str, k: int = SOURCE_TOP) -> list[int]:
        if self.status != "ready" or self._emb is None or self._ids is None or not query.strip():
            return []
        model = self._get_model()
        with self._model_lock, torch.inference_mode():
            qv = model.encode([f"query: {query}"], normalize_embeddings=True, convert_to_tensor=True)[0]
            scores = self._emb @ qv.to(self._emb.dtype)
            top = torch.topk(scores.float(), min(k, int(scores.shape[0]))).indices.tolist()
        return [int(self._ids[i]) for i in top]


def _dedup(seq: list[int]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


class EnglishMatcher:
    """Entry point for the prompter: any English query (also misspelled) -> ranked lexeme hits."""

    def __init__(self, lexicon: LexiconService) -> None:
        self.lexicon = lexicon
        self.corrector = EnglishTypoCorrector(lexicon)
        self.translator = FastEnDeTranslator()
        self.index = MultilingualEmbeddingIndex(lexicon)
        self._pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="en-match")
        self._warm_lock = threading.Lock()
        self._warm_started = False

    def warmup_async(self) -> None:
        """Load the typo vocabulary, the MT model and the embedding index in a background thread."""
        with self._warm_lock:
            if self._warm_started:
                return
            self._warm_started = True
        threading.Thread(target=self._warmup, name="en-match-warmup", daemon=True).start()

    def _warmup(self) -> None:
        self.corrector.ensure_built()
        self.translator.ensure_loaded()
        self.index.ensure_ready()

    @staticmethod
    def _safe(fn: Callable[..., list[int]], *args: Any) -> list[int]:
        try:
            return fn(*args)
        except Exception:  # one failing source must not break the lookup
            return []

    def _mt_lexeme_ids(self, corrected: str) -> list[int]:
        ids = []
        for candidate in self.translator.translate(corrected):
            lid = self.lexicon.lexeme_id_for_german(candidate)
            if lid is not None:
                ids.append(lid)
        return ids

    def search(self, query: str, limit: int = 16) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.warmup_async()
        corrected, changes, alternative = self.corrector.correct(query)
        summary: dict[str, Any] = {
            "corrected_query": corrected,
            "changes": changes,
            "alternative_query": alternative,
            "index_status": self.index.status,
        }
        if not corrected:
            return {**summary, "hits": [], "sources": {}, "latency_ms": 0.0}

        variants: list[tuple[str, str, float]] = [("", corrected, 1.0)]
        if alternative:
            variants.append(("~alt", alternative, ALT_WEIGHT))
        jobs = []
        for tag, text, weight in variants:
            jobs.append((tag, weight, "lexical", self._pool.submit(self._safe, self.lexicon.search_english, text, SOURCE_TOP)))
            jobs.append((tag, weight, "mt", self._pool.submit(self._safe, self._mt_lexeme_ids, text)))
            jobs.append((tag, weight, "embedding", self._pool.submit(self._safe, self.index.search, text, SOURCE_TOP)))

        score: dict[int, float] = {}
        sources: dict[int, list[str]] = {}
        lexical_by_id: dict[int, dict[str, Any]] = {}
        list_sizes: dict[str, int] = {}
        for tag, weight, name, fut in jobs:  # jobs are ordered best variant first
            result = fut.result()
            if name == "lexical":
                for item in result:
                    lexical_by_id.setdefault(int(item["lexeme_id"]), item)
                ids = _dedup([int(item["lexeme_id"]) for item in result])[:SOURCE_TOP]
            else:
                ids = _dedup(result)[:SOURCE_TOP]
            list_sizes[name + tag] = len(ids)
            for rank, lid in enumerate(ids):
                score[lid] = score.get(lid, 0.0) + weight / (RRF_K + rank + 1)
                sources.setdefault(lid, []).append(name + tag)

        ranked = sorted(score, key=lambda lid: -score[lid])[:limit]
        if not ranked:
            return {**summary, "hits": [], "sources": list_sizes, "latency_ms": 0.0}

        top = score[ranked[0]]
        missing = [lid for lid in ranked if lid not in lexical_by_id]
        hydrated = self.lexicon.hydrate_lexemes(missing, tier=2) if missing else {}
        hits: list[dict[str, Any]] = []
        for lid in ranked:
            record = lexical_by_id.get(lid) or hydrated.get(lid)
            if record is None:
                continue
            item = dict(record)
            item["match_score"] = round(score[lid] / top, 3)
            item["match_bonus"] = round(MATCH_BONUS_MAX * score[lid] / top, 3)
            item["match_sources"] = sources[lid]
            hits.append(item)

        return {
            **summary,
            "hits": hits,
            "sources": list_sizes,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def build_index_cli() -> None:
    """Build (or verify) the embedding index. Called by scripts/sync_external.py."""
    index = MultilingualEmbeddingIndex(LexiconService())
    if not index.ensure_ready():
        raise SystemExit(f"English embedding index failed: {index.error}")
    emb_p = index.paths()[0]
    print(f"[english-match] embedding index {index.status}: {emb_p}", flush=True)


if __name__ == "__main__":
    build_index_cli()
