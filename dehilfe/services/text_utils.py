"""Small text helpers shared by the case transformer and the sentence rewriter."""

from __future__ import annotations

import copy
import difflib
import re
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _tokens_with_space(text: str) -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = []
    prev_end = 0
    for m in _TOKEN_RE.finditer(text):
        out.append((m.group(0), m.start() > prev_end))
        prev_end = m.end()
    return out


def _content_stems(text: str) -> set[str]:
    return {w.lower()[:5] for w in _TOKEN_RE.findall(text) if w.isalpha() and len(w) >= 4}


def content_overlap(reference: str, candidate: str) -> float:
    """Share of the reference's content-word stems (first 5 letters) that survive in `candidate`.

    Cheap meaning-preservation guard: inflection changes keep the stem, invented nouns do not.
    """
    ref = _content_stems(reference)
    if not ref:
        return 1.0
    return len(ref & _content_stems(candidate)) / len(ref)


def noun_overlap(reference: str, candidate: str) -> float:
    """Share of the reference's capitalised content words (nouns) that survive in `candidate` (sentence-initial word ignored)."""
    words = [w for w in _TOKEN_RE.findall(reference) if w.isalpha()]
    nouns = {w.lower()[:5] for w in words[1:] if w[0].isupper() and len(w) >= 4}
    if not nouns:
        return 1.0
    return len(nouns & _content_stems(candidate)) / len(nouns)


def word_diff(old: str, new: str) -> list[dict[str, object]]:
    """Word-level diff as [{op: equal|insert|delete, text, sp}] where `sp` marks a space before the segment."""
    a = _tokens_with_space(old)
    b = _tokens_with_space(new)
    matcher = difflib.SequenceMatcher(a=[t for t, _ in a], b=[t for t, _ in b], autojunk=False)

    def _seg(tokens: list[tuple[str, bool]], op: str) -> dict[str, object] | None:
        if not tokens:
            return None
        text = "".join((" " if sp else "") + t for t, sp in tokens[1:])
        return {"op": op, "text": tokens[0][0] + text, "sp": tokens[0][1]}

    ops: list[dict[str, object]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            seg = _seg(b[j1:j2], "equal")
            if seg:
                ops.append(seg)
            continue
        if tag in ("delete", "replace"):
            seg = _seg(a[i1:i2], "delete")
            if seg:
                ops.append(seg)
        if tag in ("insert", "replace"):
            seg = _seg(b[j1:j2], "insert")
            if seg:
                ops.append(seg)
    if ops:
        ops[0]["sp"] = False
    return ops


class ResultCache:
    """Small thread-safe LRU cache for expensive text analyses (deep-copies values so callers may mutate them)."""

    def __init__(self, max_items: int = 256) -> None:
        self._max = max_items
        self._data: OrderedDict[Any, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get_or_compute(self, key: Any, compute: Callable[[], Any]) -> Any:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return copy.deepcopy(self._data[key])
        value = compute()
        with self._lock:
            self._data[key] = copy.deepcopy(value)
            self._data.move_to_end(key)
            while len(self._data) > self._max:
                self._data.popitem(last=False)
        return value


# Shared worker pools. Rule against deadlocks: tasks running in CHECK_POOL may only submit work to IO_POOL
# (LanguageTool HTTP calls), never back into CHECK_POOL.
CHECK_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="check")
IO_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="io")
