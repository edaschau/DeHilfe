"""Grammarly / DeepL-Write-style sentence rewriting for German.

For the active sentence it offers several alternatives that keep the meaning:
  * "Korrigiert"  – rule-based: LanguageTool + valency fixes applied automatically
  * Natürlicher / Formeller / Lockerer / Kürzer / Einfacher (B1) – local instruct LLM, one batched call

Every LLM candidate is verified before it is shown: meaning is preserved (content-word overlap), no new
grammar/spelling issues (LanguageTool + valency checks), and it differs from the input. The UI renders each option
with a word-level diff so the user sees exactly what changes.
"""

from __future__ import annotations

import re
import time
from typing import Any, Callable

from dehilfe.services.llm import InstructLLM
from dehilfe.services.text_utils import CHECK_POOL, content_overlap, word_diff

IssueChecker = Callable[[str], list[dict[str, Any]]]
JUDGE_MIN_PROB = 0.5

_SYSTEM_PROMPT = (
    "Du bist ein erfahrener deutscher Lektor, vergleichbar mit DeepL Write oder Grammarly. "
    "Du bekommst eine Aufgabe und einen deutschen Satz und schreibst den Satz entsprechend um. "
    "STRENGE REGELN: 1) Die Bedeutung bleibt exakt gleich. 2) Alle Personen, Dinge und Fakten bleiben erhalten; "
    "erfinde nichts und ersetze keine Nomen durch andere. 3) Kasus, Genus, Zeitform und Verbstellung müssen "
    "grammatisch korrekt sein. 4) Gib NUR den umgeschriebenen Satz aus, ohne Anführungszeichen und ohne Erklärung."
)

# id, label, task, min content overlap, worked example (input, output)
STYLES: list[dict[str, Any]] = [
    {
        "id": "natuerlich",
        "label": "Natürlicher",
        "task": "Formuliere den Satz natürlicher und flüssiger, so wie ein Muttersprachler ihn schreiben würde.",
        "min_overlap": 0.55,
        "shot": (
            "Die Lehrerin gibt dem Schüler das Heft von dem Direktor.",
            "Die Lehrerin gibt dem Schüler das Heft des Direktors.",
        ),
    },
    {
        "id": "formell",
        "label": "Formeller",
        "task": "Formuliere den Satz formeller und höflicher (gehobene Schriftsprache).",
        "min_overlap": 0.5,
        "shot": (
            "Kannst du mir morgen das Buch von Peter bringen?",
            "Könnten Sie mir morgen bitte das Buch von Peter mitbringen?",
        ),
    },
    {
        "id": "locker",
        "label": "Lockerer",
        "task": "Formuliere den Satz lockerer und alltagssprachlicher, aber korrekt.",
        "min_overlap": 0.45,
        "shot": (
            "Ich bitte Sie, mir die Unterlagen zeitnah zukommen zu lassen.",
            "Schick mir die Unterlagen doch bitte bald rüber.",
        ),
    },
    {
        "id": "kurz",
        "label": "Kürzer",
        "task": "Formuliere den Satz kürzer und prägnanter, ohne wichtige Information zu verlieren.",
        "min_overlap": 0.4,
        "shot": (
            "Wir haben uns aufgrund der Tatsache, dass es stark geregnet hat, dazu entschieden, zu Hause zu bleiben.",
            "Wegen des starken Regens blieben wir zu Hause.",
        ),
    },
    {
        "id": "einfach",
        "label": "Einfacher (B1)",
        "task": "Formuliere den Satz einfacher (Niveau B1) mit klaren Strukturen und häufigen Wörtern.",
        "min_overlap": 0.4,
        "shot": (
            "Der Vorsitzende unterbreitete der Versammlung einen Vorschlag zur Reduzierung der Kosten.",
            "Der Chef machte der Gruppe einen Vorschlag. Er will die Kosten senken.",
        ),
    },
]

_END_PUNCT_RE = re.compile(r"[.!?]$")


def apply_fixes(sentence: str, issues: list[dict[str, Any]]) -> str:
    """Apply the first suggested replacement of every non-overlapping, non-stylistic issue."""
    chosen: list[dict[str, Any]] = []
    for iss in sorted(issues, key=lambda i: (i["offset"], -(i["end"] - i["offset"]))):
        if iss.get("issue_type") == "style" or not iss.get("replacements"):
            continue
        if iss["replacements"][0] == iss.get("error_text"):
            continue
        if chosen and iss["offset"] < chosen[-1]["end"]:
            continue
        chosen.append(iss)
    out = sentence
    for iss in reversed(chosen):
        out = out[: iss["offset"]] + iss["replacements"][0] + out[iss["end"] :]
    return out


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


class SentenceRewriteService:
    def __init__(self, llm: InstructLLM, fix_checker: IssueChecker, quality_checker: IssueChecker) -> None:
        self.llm = llm
        self.fix_checker = fix_checker  # LanguageTool + valency issues, used to auto-correct the input
        self.quality_checker = quality_checker  # LanguageTool only, used to vet generated candidates

    # ------------------------------------------------------------------ helpers
    def _autocorrect(self, sentence: str, issues: list[dict[str, Any]]) -> str:
        fixed = apply_fixes(sentence, issues)
        for _ in range(2):  # a second pass catches cascaded fixes (article -> adjective ending)
            if fixed == sentence:
                break
            more = self.fix_checker(fixed)
            nxt = apply_fixes(fixed, more)
            if nxt == fixed:
                break
            fixed = nxt
        return fixed

    @staticmethod
    def _conversation(style: dict[str, Any], sentence: str) -> list[dict[str, str]]:
        ex_in, ex_out = style["shot"]
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"Aufgabe: {style['task']}\nSatz: {ex_in}"},
            {"role": "assistant", "content": ex_out},
            {"role": "user", "content": f"Aufgabe: {style['task']}\nSatz: {sentence}"},
        ]

    @staticmethod
    def _clean(raw: str, original: str) -> str:
        lines = [ln.strip().strip("»«\"' ") for ln in raw.splitlines() if ln.strip()]
        text = " ".join(lines[:1]).strip()
        text = re.sub(r"^(Umgeschriebener Satz|Satz)\s*:\s*", "", text, flags=re.I)
        if not text:
            return ""
        text = text[0].upper() + text[1:]
        tail = original.rstrip()[-1:] if original.strip() else ""
        if tail in ".!?" and not _END_PUNCT_RE.search(text):
            text += tail
        if tail not in ".!?," and _END_PUNCT_RE.search(text) and text.count(".") == 1:
            text = text[:-1]
        return text

    def _generate(self, base: str, styles: list[dict[str, Any]], temperature: float) -> dict[str, str]:
        raws = self.llm.chat_batch(
            [self._conversation(st, base) for st in styles], max_new_tokens=90, temperature=temperature
        )
        return {st["id"]: self._clean(raw, base) for st, raw in zip(styles, raws)}

    # ------------------------------------------------------------------ main API
    def rewrite(self, sentence: str, max_options: int = 6) -> dict[str, Any]:
        t0 = time.perf_counter()
        original = sentence.strip()
        if len(original) < 3:
            return {"sentence": original, "options": [], "message": "Sentence too short."}

        # Everything independent runs at once: the LLM already rewrites the original while the checkers find
        # (and apply) its errors. If there is nothing to fix, that speculative result is used directly.
        spec_gen = CHECK_POOL.submit(self._generate, original, list(STYLES), 0.0)
        orig_issues = self.fix_checker(original)
        corrected = self._autocorrect(original, orig_issues)
        base = corrected
        base_q = CHECK_POOL.submit(self.quality_checker, base)
        raw0 = spec_gen.result() if corrected == original else self._generate(base, list(STYLES), 0.0)
        base_quality_issues = len(base_q.result())
        max_issues = base_quality_issues

        options: list[dict[str, Any]] = []
        seen = {_norm(original)}

        def _add(opt_id: str, label: str, text: str, kind: str, issues: int, note: str = "") -> None:
            key = _norm(text)
            if not text or key in seen:
                return
            seen.add(key)
            options.append(
                {
                    "id": opt_id,
                    "label": label,
                    "kind": kind,
                    "text": text,
                    "diff": word_diff(original, text),
                    "issues": issues,
                    "similarity": round(content_overlap(original, text), 2),
                    "note": note,
                }
            )

        if corrected != original:
            fixed_n = len([i for i in orig_issues if i.get("replacements")])
            _add("korrigiert", "Korrigiert", corrected, "rules", base_quality_issues, f"{fixed_n} Problem(e) behoben")

        pending = list(STYLES)
        raw = raw0
        for attempt in range(2):
            if not pending:
                break
            if attempt:
                raw = self._generate(base, pending, temperature=0.7)
            # cheap filters first, then LanguageTool and the LLM judge run concurrently
            cheap = [
                bool(raw[st["id"]])
                and _norm(raw[st["id"]]) not in seen
                and content_overlap(base, raw[st["id"]]) >= st["min_overlap"]
                and 0.35 <= len(raw[st["id"]]) / max(len(base), 1) <= 2.6
                for st in pending
            ]
            idx = [i for i, ok in enumerate(cheap) if ok]
            lt_futs = {i: CHECK_POOL.submit(self.quality_checker, raw[pending[i]["id"]]) for i in idx}
            judge_fut = (
                CHECK_POOL.submit(self.llm.judge_sentences, [(base, raw[pending[i]["id"]]) for i in idx])
                if idx and self.llm.can_judge
                else None
            )
            probs = judge_fut.result() if judge_fut else [1.0] * len(idx)
            issue_counts = {i: len(f.result()) for i, f in lt_futs.items()}
            still: list[dict[str, Any]] = []
            for i, st in enumerate(pending):
                pos = idx.index(i) if i in idx else -1
                ok = pos >= 0 and issue_counts[i] <= max_issues and probs[pos] >= JUDGE_MIN_PROB
                if ok:
                    _add(st["id"], st["label"], raw[st["id"]], "llm", issue_counts[i])
                else:
                    still.append(st)
            pending = still
            if len(options) >= 4:
                break

        # Best first: fewest issues, then closest to the original meaning; the rule-based fix stays on top
        rules = [o for o in options if o["kind"] == "rules"]
        llm_opts = sorted((o for o in options if o["kind"] == "llm"), key=lambda o: (o["issues"], -o["similarity"]))
        ordered = (rules + llm_opts)[:max_options]

        return {
            "sentence": original,
            "original_issues": len(orig_issues),
            "options": ordered,
            "llm": self.llm.info(),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
