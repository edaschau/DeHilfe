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


def test_noun_typing_article_verification_and_multi_determiner_prompting() -> None:
    # 1. Typing 'Aut' at sentence start prompts 'Das Auto' & 'Mein Auto' + base 'das Auto'
    r_start = client.post(
        "/api/prompt",
        json={"text": "Aut", "cursor_pos": 3, "mode": "german", "model": "qwen2.5-0.5b", "limit": 8},
    )
    assert r_start.status_code == 200
    s_start = r_start.json()["suggestions"]
    start_words = [x["insert_text"] for x in s_start]
    assert "Das Auto" in start_words and "Mein Auto" in start_words
    auto_entry = next(x for x in s_start if x["insert_text"] == "Das Auto")
    assert auto_entry["base_article"] == "das Auto"

    # 2. Typing bare 'Aut' in Akkusativ ('Ich kaufe Aut') vs Dativ ('Ich fahre mit Aut')
    r_acc = client.post(
        "/api/prompt",
        json={"text": "Ich kaufe Aut", "cursor_pos": len("Ich kaufe Aut"), "mode": "german", "limit": 8},
    ).json()
    acc_words = [x["insert_text"] for x in r_acc["suggestions"]]
    assert "das Auto" in acc_words and "mein Auto" in acc_words

    r_dat = client.post(
        "/api/prompt",
        json={"text": "Ich fahre mit Aut", "cursor_pos": len("Ich fahre mit Aut"), "mode": "german", "limit": 8},
    ).json()
    dat_words = [x["insert_text"] for x in r_dat["suggestions"]]
    assert "dem Auto" in dat_words and "meinem Auto" in dat_words

    # 3. Valid preceding article ('Ich kaufe das Aut') -> status 'valid' (green)
    r_valid = client.post(
        "/api/prompt",
        json={"text": "Ich kaufe das Aut", "cursor_pos": len("Ich kaufe das Aut"), "mode": "german", "limit": 6},
    ).json()
    assert r_valid["prev_determiner_check"]["status"] == "valid"
    assert r_valid["prev_determiner_check"]["span"] == [10, 13]

    # 4. Wrong preceding article/possessive ('Ich kaufe der Aut' / 'Ich helfe mein Hun') -> status 'invalid' + replacement range covering det+noun
    r_inv = client.post(
        "/api/prompt",
        json={"text": "Ich kaufe der Aut", "cursor_pos": len("Ich kaufe der Aut"), "mode": "german", "limit": 6},
    ).json()
    assert r_inv["prev_determiner_check"]["status"] == "invalid"
    inv_sug = r_inv["suggestions"]
    assert any(x["insert_text"] == "das Auto" and x["replace_range"] == [10, 17] for x in inv_sug)
    assert any(x["insert_text"] == "mein Auto" and x["replace_range"] == [10, 17] for x in inv_sug)

    # 5. Tab EN->DE for 'car' also prompts contextual 'das Auto' / 'dem Auto' + base 'das Auto' and fixes wrong preceding article
    r_en_dat = client.post(
        "/api/prompt",
        json={"text": "Ich fahre mit ", "cursor_pos": len("Ich fahre mit "), "mode": "english", "english_query": "car", "limit": 8},
    ).json()
    en_dat_words = [x["insert_text"] for x in r_en_dat["suggestions"]]
    assert "dem Auto" in en_dat_words and "meinem Auto" in en_dat_words
    assert next(x for x in r_en_dat["suggestions"] if x["insert_text"] == "dem Auto")["base_article"] == "das Auto"

    r_en_fix = client.post(
        "/api/prompt",
        json={"text": "Ich kaufe der ", "cursor_pos": len("Ich kaufe der "), "mode": "english", "english_query": "car", "limit": 6},
    ).json()
    assert r_en_fix["prev_determiner_check"]["status"] == "invalid"
    assert any(x["insert_text"] == "das Auto" and x["replace_range"] == [10, 14] for x in r_en_fix["suggestions"])


def test_case_transformer_constituent_and_whole_sentence() -> None:
    sentence = "Ich sehe den kleinen Hund im Park."
    res = client.post(
        "/api/transform_case",
        json={
            "text": sentence,
            "cursor_pos": 14,  # inside 'den kleinen Hund'
            "include_sentence_rewrites": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["found"] is True
    assert data["active_constituent"]["base_form"] == "der Hund"

    by_case = {c["case"]: c for c in data["cases"]}
    assert by_case["Nom"]["constituent_form"] == "der kleine Hund"
    assert by_case["Acc"]["constituent_form"] == "den kleinen Hund"
    assert by_case["Dat"]["constituent_form"] == "dem kleinen Hund"
    assert by_case["Gen"]["constituent_form"] == "des kleinen Hundes"
    assert by_case["Acc"]["is_optimal_for_sentence"] is True

    # Verify whole-sentence adaptations include the target case form and do not keep ungrammatical *'Ich sehe dem kleinen Hund'
    for c_key, c_obj in by_case.items():
        sent_out = c_obj["adapted_sentence"]
        assert sent_out and c_obj["constituent_form"].lower() in sent_out.lower()
    assert "ich sehe dem kleinen hund" not in by_case["Dat"]["adapted_sentence"].lower()


def test_b1_learner_cognitive_prompting_scenarios() -> None:
    def _prompt(text: str) -> dict:
        r = client.post(
            "/api/prompt",
            json={"text": text, "cursor_pos": len(text), "mode": "german", "model": "qwen2.5-0.5b", "limit": 6},
        )
        assert r.status_code == 200
        return r.json()

    # 1. Lowercase adjective after determiner must NOT falsely flag the determiner as wrong!
    for text, expected_adj in [
        ("Ich habe einen neu", "neuen"),
        ("Das ist ein neu", "neues"),
        ("Ich helfe dem alt", "alten"),
        ("Ich gehen mit dem neu", "neuen"),
    ]:
        d = _prompt(text)
        assert d["prev_determiner_check"]["status"] == "valid", f"{text} falsely flagged: {d['prev_determiner_check']}"
        assert d["suggestions"][0]["insert_text"] == expected_adj, f"{text} got {d['suggestions']}"

    # 2. Plural Dativ ('mit den Kind' -> 'Kindern' VALID, not singular error!)
    d_pl = _prompt("Ich spiele mit den Kind")
    assert d_pl["prev_determiner_check"]["status"] == "valid"
    assert d_pl["suggestions"][0]["insert_text"] == "Kindern"

    # 3. ASCII umlaut typing on non-German keyboard ('fuer', 'Buech', 'moecht')
    d_fuer = _prompt("Das Geschenk ist fuer ")
    assert d_fuer["slot"]["expected_case"] == "Acc"
    assert _prompt("Ich lese viele Buech")["suggestions"][0]["insert_text"] == "Bücher"
    assert _prompt("Ich moecht")["suggestions"][0]["insert_text"] == "möchte"

    # 4. Coordinating clause reset ('und ich sehe der Hu' -> flags 'der' invalid -> 'den Hund')
    d_coord = _prompt("Ich habe ein Hund und ich sehe der Hu")
    assert d_coord["prev_determiner_check"]["status"] == "invalid"
    assert d_coord["suggestions"][0]["insert_text"] == "den Hund"

    # 5. Nebensatz verb-final ('weil ich krank ' -> 'bin'; 'dass er das Buch gel' -> 'gelesen')
    assert _prompt("Ich bleibe zu Hause, weil ich krank ")["suggestions"][0]["insert_text"] == "bin"
    assert _prompt("Er sagt, dass er das Buch gel")["suggestions"][0]["insert_text"] == "gelesen"

    # 6. Perfekt auxiliary matching (haben -> gegessen, sein -> gefahren/geflogen) & strict modal Infinitiv
    assert _prompt("Ich habe gestern Pizza geg")["suggestions"][0]["insert_text"] == "gegessen"
    d_sein = _prompt("Gestern bin ich nach Berlin gef")
    sein_words = [x["insert_text"] for x in d_sein["suggestions"]]
    assert "gefahren" in sein_words[:2] and "geführt" not in sein_words
    d_mod = _prompt("Ich muss heute noch meine Hausaufgaben mac")
    assert [x["insert_text"] for x in d_mod["suggestions"]] == ["machen"]

    # 7. V2 adverb inversion ('Gestern habe ' -> 'ich') & comma clause connectors ('Ich lerne Deutsch, ' -> weil/aber)
    assert _prompt("Gestern habe ")["suggestions"][0]["insert_text"] == "ich"
    comma_words = [x["insert_text"] for x in _prompt("Ich lerne Deutsch, ")["suggestions"]]
    assert "weil" in comma_words and "aber" in comma_words

    # 8. Short 2-char lowercase B1 noun prefix ('Ich lese bu' -> 'das Buch' / 'ein Buch')
    bu_words = [x["insert_text"] for x in _prompt("Ich lese bu")["suggestions"]]
    assert "das Buch" in bu_words and "ein Buch" in bu_words


def test_web_ui_served() -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "DeHilfe" in r.text
    assert "EN → DE (Ctrl+E)" in r.text
    assert "KASUS SWITCHER" in r.text
