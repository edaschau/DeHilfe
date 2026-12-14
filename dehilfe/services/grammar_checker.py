"""Self-hosted Open-Source LanguageTool Grammar & Orthography Checker Service."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import language_tool_python

from dehilfe.services.text_utils import ResultCache

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LT_CACHE = REPO_ROOT / ".cache" / "languagetool"


class GrammarCheckerService:
    """Manages a local standalone LanguageTool Java HTTP server (zero external API rate limits)."""

    def __init__(self, lang: str = "de-DE", cache_dir: Path | None = None) -> None:
        self.lang = lang
        self.cache_dir = cache_dir or DEFAULT_LT_CACHE
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("LTP_PATH", str(self.cache_dir))
        self._tool: language_tool_python.LanguageTool | None = None
        self._lock = threading.Lock()
        self._cache = ResultCache(256)

    def _get_tool(self) -> language_tool_python.LanguageTool:
        if self._tool is None:
            with self._lock:
                if self._tool is None:
                    self._tool = language_tool_python.LanguageTool(self.lang)
        return self._tool

    def warmup(self) -> None:
        self._get_tool().check("Hallo.")

    def check(self, text: str) -> dict[str, Any]:
        return self._cache.get_or_compute(text, lambda: self._check_uncached(text))

    def _check_uncached(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not text or not text.strip():
            return {"matches": [], "latency_ms": 0.0, "language": self.lang}

        tool = self._get_tool()
        raw_matches = tool.check(text)
        issues: list[dict[str, Any]] = []

        for m in raw_matches:
            offset = int(getattr(m, "offset", 0) or 0)
            length = int(getattr(m, "error_length", getattr(m, "errorLength", 0)) or 0)
            rule_id = str(getattr(m, "rule_id", getattr(m, "ruleId", "")) or "")
            issue_type = str(getattr(m, "rule_issue_type", getattr(m, "ruleIssueType", "grammar")) or "grammar")
            category = str(getattr(m, "category", "GRAMMAR") or "GRAMMAR")
            repls = list(getattr(m, "replacements", []) or [])[:6]
            span_text = text[offset : offset + length] if length > 0 else ""

            issues.append(
                {
                    "offset": offset,
                    "length": length,
                    "end": offset + length,
                    "error_text": span_text,
                    "message": str(getattr(m, "message", "")),
                    "replacements": repls,
                    "rule_id": rule_id,
                    "category": category,
                    "issue_type": issue_type,
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "matches": issues,
            "latency_ms": elapsed_ms,
            "language": self.lang,
        }

    def close(self) -> None:
        with self._lock:
            if self._tool is not None:
                try:
                    self._tool.close()
                except Exception:
                    pass
                self._tool = None
