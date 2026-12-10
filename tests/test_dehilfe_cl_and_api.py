"""End-to-end tests for DeHilfe's Lexicon, LanguageTool, Dual Syntax/Case Parsers,
Neuro-Symbolic Dual Prompting Models, and FastAPI Web UI endpoints.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from dehilfe.app import app, get_state


client = TestClient(app)


def test_lexicon_paradigms_and_english_search() -> None:
    s = get_state()

    # 1. Noun paradigm: Buch -> Buches/Buchs, Bücher, Büchern (Dativ Plural -n)
    buch = s.lexicon.get_full_paradigm("Buch")
    assert buch["found"] is True
    assert buch["lexeme"]["article"] == "das"
    np = buch["noun_paradigm"]
    assert np["nom_pl"] == "Bücher"
    assert np["dat_pl"] == "Büchern"
    assert np["gen_sg"] in ("Buches", "Buchs")

    # 2. Weak masculine n-Deklination noun: Student -> Studenten in Acc/Dat/Gen Sg
    student = s.lexicon.get_full_paradigm("Student")
    assert student["found"] is True
    snp = student["noun_paradigm"]
    assert snp["gender"] == "Masc"
    assert snp["dat_sg"] == "Studenten"
    assert snp["acc_sg"] == "Studenten"

    # 3. Strong verb paradigm + Perfekt auxiliary distinction (geben -> haben vs gehen -> sein)
    geben = s.lexicon.get_full_paradigm("geben")
    assert geben["found"] is True
    vp_g = geben["verb_paradigm"]
    assert vp_g["pres_3sg"] == "gibt"
    assert vp_g["past_3sg"] == "gab"
    assert vp_g["partizip_ii"] == "gegeben"
    assert "haben" in vp_g["auxiliary"]
    assert geben["analytic_tenses"]["perfekt"]["1sg"] == "habe gegeben"

    gehen = s.lexicon.get_full_paradigm("gehen")
    assert gehen["found"] is True
    assert "sein" in gehen["verb_paradigm"]["auxiliary"]
    assert gehen["analytic_tenses"]["perfekt"]["1sg"] == "bin gegangen"

    # 4. English -> German search with explanations
    hits = s.lexicon.search_english("help", limit=8)
    lemmas = [h["lemma"] for h in hits]
    assert "helfen" in lemmas or "Hilfe" in lemmas


def test_languagetool_and_valency_grammar_check() -> None:
    # 1. Native LanguageTool NP gender agreement error ('ein schöner Buch' -> 'ein schönes Buch')
    res_lt = client.post(
        "/api/analyze",
        json={"text": "Das ist ein schöner Buch.", "syntax_engine": "spacy_valency", "check_grammar": True},
    )
    assert res_lt.status_code == 200
    lt_matches = res_lt.json()["grammar"]["matches"]
    assert any("ein schönes Buch" in m["replacements"] for m in lt_matches)

    # 2. Verb-valency case governance error ('Ich helfe der kleine Hund.' -> 'dem kleinen Hund')
    res_val = client.post(
        "/api/analyze",
        json={"text": "Ich helfe der kleine Hund.", "syntax_engine": "spacy_valency", "check_grammar": True},
    )
    assert res_val.status_code == 200
    val_matches = res_val.json()["grammar"]["matches"]
    assert any("dem kleinen Hund" in m["replacements"] for m in val_matches)


def test_dual_syntax_case_and_constituent_engines() -> None:
    sentence = "Ich gebe dem kleinen Hund einen Knochen wegen des starken Regens im Garten."
    res = client.post("/api/compare", json={"text": sentence, "cursor_pos": len(sentence)})
    assert res.status_code == 200
    cmp_data = res.json()["syntax_comparison"]

    for eng_key in ("spacy_valency", "stanza_valency"):
        tokens = {t["text"]: t for t in cmp_data[eng_key]["tokens"]}
        assert tokens["Ich"]["gram_case"] == "Nom"
        assert tokens["Ich"]["constituent"] == "subject"

        assert tokens["Hund"]["gram_case"] == "Dat"
        assert tokens["Hund"]["constituent"] == "indirect_object"

        assert tokens["Knochen"]["gram_case"] == "Acc"
        assert tokens["Knochen"]["constituent"] == "direct_object"

        assert tokens["Regens"]["gram_case"] == "Gen"
        assert tokens["Regens"]["constituent"] in ("prepositional_phrase", "genitive_phrase")

        assert tokens["Garten"]["gram_case"] == "Dat"
        assert tokens["Garten"]["constituent"] == "prepositional_phrase"

    # Stanza expands 'im' -> ['in', 'dem'] via neural MWT
    mwt = cmp_data["summary"]["mwt_contractions_expanded_by_stanza"]
    assert any(x["surface"] == "im" and x["expanded"] == ["in", "dem"] for x in mwt)


def test_neuro_symbolic_prompting_both_models_and_tab_english_mode() -> None:
    # 1. Preposition + right-context noun agreement ('Ich fahre mit ' + 'Zug.' -> 'dem' Dativ Masc!)
    for model_name in ("qwen2.5-0.5b", "german-bert"):
        text = "Ich fahre mit Zug nach Berlin."
        cursor = len("Ich fahre mit ")
        r = client.post(
            "/api/prompt",
            json={"text": text, "cursor_pos": cursor, "mode": "german", "model": model_name, "limit": 6},
        )
        assert r.status_code == 200
        d = r.json()
        assert d["slot"]["expected_case"] == "Dat"
        words = [x["insert_text"] for x in d["suggestions"]]
        assert "dem" in words[:3], f"{model_name} failed to suggest 'dem' in top 3: {words}"

    # 2. Tab English->German mode with weak n-Deklination Dativ inflection: 'Ich helfe dem ' + [Tab] 'student' -> 'Studenten'!
    for model_name in ("qwen2.5-0.5b", "german-bert"):
        r_en = client.post(
            "/api/prompt",
            json={
                "text": "Ich helfe dem ",
                "cursor_pos": len("Ich helfe dem "),
                "mode": "english",
                "english_query": "student",
                "model": model_name,
                "limit": 6,
            },
        )
        assert r_en.status_code == 200
        sug = r_en.json()["suggestions"]
        inserted_forms = [x["insert_text"] for x in sug]
        assert "Studenten" in inserted_forms, f"{model_name} did not inflect Student -> Studenten: {inserted_forms}"

    # 3. Tab English->German Satzklammer Partizip II inflection: 'Ich habe gestern ein Buch ' + [Tab] 'read' -> 'gelesen'!
    for model_name in ("qwen2.5-0.5b", "german-bert"):
        r_pp2 = client.post(
            "/api/prompt",
            json={
                "text": "Ich habe gestern ein Buch ",
                "cursor_pos": len("Ich habe gestern ein Buch "),
                "mode": "english",
                "english_query": "read",
                "model": model_name,
                "limit": 6,
            },
        )
        assert r_pp2.status_code == 200
        forms = [x["insert_text"] for x in r_pp2.json()["suggestions"]]
        assert "gelesen" in forms[:3], f"{model_name} did not inflect lesen -> gelesen: {forms}"


def test_web_ui_served() -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "DeHilfe" in r.text
    assert "EN → DE" in r.text
