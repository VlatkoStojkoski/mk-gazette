from mkgazette.bench import keying as K


def control(i, known, gold, k1, k2, k3=None):
    keyers = {"k1": k1, "k2": k2}
    if k3 is not None:
        keyers["k3"] = k3
    return {"id": f"c{i}", "set": "control", "layer_text": known, "gold": gold, "keyers": keyers}


def test_clean_answer():
    assert K.clean_answer("  **Член 5**  ") == "Член 5"
    assert K.clean_answer("```\nЧлен 5\n```") == "Член 5"
    assert K.clean_answer("Член\n5") == "Член 5"
    assert K.clean_answer(None) == ""


def test_decide():
    assert K.decide({"k1": "Член 5", "k2": "Член  5"}) == ("Член 5", "keyers 1 and 2 agree")
    assert K.decide({"k1": "„закон“", "k2": '"закон"'}) == ("„закон“", "keyers 1 and 2 agree")          # quotes fold to one mark
    assert K.decide({"k1": "Член 5", "k2": "Член 6", "k3": "Член 6"}) == ("Член 6", "keyer 3 sides with keyer 2")
    assert K.decide({"k1": "Член 5", "k2": "Член 6", "k3": "Член 7"}) == (None, "undecided")
    assert K.decide({"k1": "Член 5", "k2": "Член 6"}) == (None, "undecided")
    assert K.decide({"k1": "XA", "k2": "ХА"})[1] == "keyers 1 and 2 agree"                                 # look-alike letters


def test_edit_distance():
    assert K.edit_distance("закон", "закон") == 0
    assert K.edit_distance("закон", "закони") == 1
    assert K.edit_distance("", "абв") == 3


def test_keying_error():
    rows = [control(1, "Член 12 од законот", "Член 12 од законот", "Член 12 од законот", "Член 12 од законот"),
            control(2, "во сила", "во сипа", "во сипа", "во сипа"),
            control(3, "1990", None, "1990", "1980", "1880"),
            {"id": "x", "set": "random", "gold": "друго", "keyers": {"k1": "друго", "k2": "друго"}}]
    r = K.keying_error(rows)
    assert r["controls"] == 3 and r["coverage"] == round(2 / 3, 4)
    assert r["truth"] == {"lines": 2, "lines_wrong": 1, "chars": 25, "char_errors": 1, "cer": round(1 / 25, 6)}
    assert r["k2"]["char_errors"] == 2 and r["k3"]["lines"] == 1
    assert [w["id"] for w in r["wrong"]] == ["c2"]
    assert "truth (two keyers agree)" in K.markdown(r)


def test_prompt_rules_present():
    assert "[NO TEXT]" in K.SYSTEM and K.UNREADABLE in K.SYSTEM and " | " in K.SYSTEM
    assert set(K.KEYERS) == {"k1", "k2", "k3"}
