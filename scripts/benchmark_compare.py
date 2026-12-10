#!/usr/bin/env python3
"""Quantitative Computational Linguistics Benchmark comparing:
  1. Syntax & Case Engines: `spacy_valency` vs `stanza_valency`
  2. Neuro-Symbolic Prompting Models: `qwen2.5-0.5b` (Causal GPU) vs `german-bert` (Bidirectional Masked GPU)
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dehilfe.app import get_state  # noqa: E402


SYNTAX_TEST_SUITES = [
    (
        "Ditransitive + Genitiv Prep + Contraction",
        "Ich gebe dem kleinen Hund einen Knochen wegen des starken Regens im Garten.",
        {"Ich": "Nom", "dem": "Dat", "Hund": "Dat", "einen": "Acc", "Knochen": "Acc", "des": "Gen", "Regens": "Gen", "Garten": "Dat"},
    ),
    (
        "Dativ Verb (helfen) + Feminin Dativ Syncretism ('der')",
        "Die Ärztin hilft der kranken Frau sofort.",
        {"Die": "Nom", "Ärztin": "Nom", "der": "Dat", "Frau": "Dat"},
    ),
    (
        "Genitiv Attribute + Plural Dativ ('den Kindern')",
        "Das Auto des Lehrers gefällt den Kindern sehr.",
        {"Das": "Nom", "Auto": "Nom", "des": "Gen", "Lehrers": "Gen", "den": "Dat", "Kindern": "Dat"},
    ),
    (
        "Directional Wechselpräposition ('ins' = in + das -> Acc)",
        "Wir gehen heute Abend zusammen ins neue Kino.",
        {"Wir": "Nom", "Kino": "Acc"},
    ),
]

PROMPT_TEST_SUITES = [
    {
        "name": "Artikel Prediction (Preposition + Upcoming Masc Noun)",
        "text": "Ich fahre mit Zug nach München.",
        "cursor": len("Ich fahre mit "),
        "mode": "german",
        "en_query": "",
        "gold_any": {"dem", "einem", "meinem"},
    },
    {
        "name": "Genitiv Artikel Prediction after 'Trotz'",
        "text": "Trotz Regens gehen wir spazieren.",
        "cursor": len("Trotz "),
        "mode": "german",
        "en_query": "",
        "gold_any": {"des", "eines", "dieses"},
    },
    {
        "name": "Satzklammer Partizip II Prefix ('ge...')",
        "text": "Ich habe gestern ein spannendes Buch gel",
        "cursor": len("Ich habe gestern ein spannendes Buch gel"),
        "mode": "german",
        "en_query": "",
        "gold_any": {"gelesen", "geliehen", "gelernt", "geliebt"},
    },
    {
        "name": "Tab EN->DE Weak Masculine Dativ ('student' -> 'Studenten')",
        "text": "Der Professor hilft dem ",
        "cursor": len("Der Professor hilft dem "),
        "mode": "english",
        "en_query": "student",
        "gold_any": {"Studenten"},
    },
    {
        "name": "Tab EN->DE V2 3.Sg Strong Verb ('give' -> 'gibt')",
        "text": "Er ",
        "cursor": len("Er "),
        "mode": "english",
        "en_query": "give",
        "gold_any": {"gibt"},
    },
    {
        "name": "Mid-Sentence Cloze ('Ich fahre ___ dem Zug nach Berlin.')",
        "text": "Ich fahre  dem Zug nach Berlin.",
        "cursor": len("Ich fahre "),
        "mode": "german",
        "en_query": "",
        "gold_any": {"mit"},
    },
]


def main() -> None:
    s = get_state()

    # Warm up all models once so timing reflects steady-state interactive typing latency!
    s.syntax.compare("Hallo Welt.")
    s.prompter.compare_models("Ich gehe nach ", cursor_pos=len("Ich gehe nach "))

    print("=" * 86)
    print("BENCHMARK 1: SYNTAX & CASE ENGINES (spaCy TIGER+Valency vs Stanza Neural UD+Valency)")
    print("=" * 86)

    spacy_times: list[float] = []
    stanza_times: list[float] = []
    spacy_correct = 0
    stanza_correct = 0
    total_gold = 0

    for label, sent, gold_cases in SYNTAX_TEST_SUITES:
        cmp_res = s.syntax.compare(sent)
        sp_ms = cmp_res["spacy_valency"]["latency_ms"]
        st_ms = cmp_res["stanza_valency"]["latency_ms"]
        spacy_times.append(sp_ms)
        stanza_times.append(st_ms)

        sp_map = {t["text"]: t["gram_case"] for t in cmp_res["spacy_valency"]["tokens"]}
        st_map = {t["text"]: t["gram_case"] for t in cmp_res["stanza_valency"]["tokens"]}

        sp_hit = sum(1 for k, v in gold_cases.items() if sp_map.get(k) == v)
        st_hit = sum(1 for k, v in gold_cases.items() if st_map.get(k) == v)
        spacy_correct += sp_hit
        stanza_correct += st_hit
        total_gold += len(gold_cases)

        print(f"\n[{label}]")
        print(f"  Sentence : {sent}")
        print(f"  spaCy    : {sp_ms:6.2f} ms | Gold Case Accuracy: {sp_hit}/{len(gold_cases)}")
        print(f"  Stanza   : {st_ms:6.2f} ms | Gold Case Accuracy: {st_hit}/{len(gold_cases)} | MWT: {cmp_res['summary']['mwt_contractions_expanded_by_stanza']}")

    print("\n--- Syntax Summary ---")
    print(f"  spaCy + Valency  : mean {statistics.mean(spacy_times):.2f} ms | Case Accuracy {spacy_correct}/{total_gold} ({spacy_correct*100/total_gold:.1f}%)")
    print(f"  Stanza + Valency : mean {statistics.mean(stanza_times):.2f} ms | Case Accuracy {stanza_correct}/{total_gold} ({stanza_correct*100/total_gold:.1f}%)")

    print("\n" + "=" * 86)
    print("BENCHMARK 2: NEURO-SYMBOLIC PROMPTING LMs (Qwen2.5-0.5B Causal vs German BERT Masked)")
    print("=" * 86)

    qwen_times: list[float] = []
    bert_times: list[float] = []
    qwen_hits = 0
    bert_hits = 0

    for case in PROMPT_TEST_SUITES:
        res = s.prompter.compare_models(
            text=case["text"],
            cursor_pos=case["cursor"],
            english_query=case["en_query"] or None,
            limit=5,
        )
        q_res = res["qwen2_5_0_5b"]
        b_res = res["german_bert"]
        qwen_times.append(q_res["latency_ms"])
        bert_times.append(b_res["latency_ms"])

        q_top = [x["insert_text"] for x in q_res["suggestions"]]
        b_top = [x["insert_text"] for x in b_res["suggestions"]]
        q_ok = bool(set(q_top[:3]) & case["gold_any"])
        b_ok = bool(set(b_top[:3]) & case["gold_any"])
        qwen_hits += int(q_ok)
        bert_hits += int(b_ok)

        print(f"\n[{case['name']}]")
        print(f"  Slot   : {res['slot']['reason']}")
        print(f"  Qwen2.5: {q_res['latency_ms']:6.2f} ms | Top-3 Hit={q_ok!s:5s} | Top-5: {q_top}")
        print(f"  BERT   : {b_res['latency_ms']:6.2f} ms | Top-3 Hit={b_ok!s:5s} | Top-5: {b_top}")

    n_p = len(PROMPT_TEST_SUITES)
    print("\n--- Prompting Model Summary ---")
    print(f"  Qwen2.5-0.5B (Causal GPU) : mean {statistics.mean(qwen_times):.2f} ms | Top-3 Accuracy {qwen_hits}/{n_p} ({qwen_hits*100/n_p:.1f}%)")
    print(f"  German BERT (Masked GPU)  : mean {statistics.mean(bert_times):.2f} ms | Top-3 Accuracy {bert_hits}/{n_p} ({bert_hits*100/n_p:.1f}%)")


if __name__ == "__main__":
    main()
