import pytest

from mkgazette.bench import panel_score as P


def test_widen():
    hay = "на лице. Член 5"
    s, e = P.widen(hay, 3, 7, False)
    assert hay[s:e] == "лице."
    assert P.widen("Република", 0, 4, True) == (0, 4)          # a word broken at the line end, joined: the cut inside it stays
    assert P.widen("Република", 0, 4, False) == (0, 9)


def test_align_tokens():
    assert P.align_tokens(["Член", "5"], ["Член", "5"]) == (["Член", "5"], {0: (0, 0), 1: (1, 1)})
    v, r = P.align_tokens(["Република", "Македонија"], ["Репу", "блика", "Македонија"])
    assert v == ["Репу блика", "Македонија"] and r[0] == (0, 1)
    v, _ = P.align_tokens(["1", "000"], ["1000"])
    assert v == ["1000" + P.JOIN + "0", "1000" + P.JOIN + "1"]
    v, _ = P.align_tokens(["Член", "5"], [])
    assert v == [None, None]


def page(pid, era, half, whole, ids):
    return {"pid": pid, "era": era, "half": half, "set": "page" if whole else "random", "stratum": "s", "reference": whole,
            "lines": [{"id": i, "order": k if whole else None} for k, i in enumerate(ids)]}


@pytest.fixture
def table():
    pages = [page("p1", "old_1945_1989", "dev", True, ["a", "b"]), page("p2", "old_1945_1989", "test", False, ["c"])]
    truth = {"a": {"id": "a", "set": "page", "gold": "Член 5 од законот"}, "b": {"id": "b", "set": "page", "gold": "во сила 1990"},
             "c": {"id": "c", "set": "random", "gold": "Се укинува X"}}
    readings = {"pdf_layer": [{"pid": "p1", "outcome": "ok", "text": "Член 5 од законот\nво сила 1990"},
                              {"pid": "p2", "outcome": "ok", "text": "Се укинува X"}],
                "tess_ft": [{"pid": "p1", "outcome": "ok", "text": "Член 5 од законот\nво сила 1990"},
                            {"pid": "p2", "outcome": "ok", "text": "Се укинува X"}],
                "indra": [{"pid": "p1", "outcome": "ok", "text": "Член 6 од законот\nво сила 1990"},
                          {"pid": "p2", "outcome": "error", "text": ""}]}
    gold = P.panel_gold(pages, truth)
    aligned = {r: P.align_reader(rows, gold) for r, rows in readings.items()}
    return P.token_table(pages, truth, aligned, held_out={("c", 2)})


def test_token_table(table):
    T = table
    assert len(T["gold"]) == 10 - 1 and T["pids"] == ["p1", "p2"]                 # the held-out token is left out
    assert list(T["code"]["indra"][-2:]) == [-2, -2]                             # no answer for p2
    assert T["have"]["indra"].tolist() == [True, False]


def test_panel_rows(table):
    rows = P.panel_rows(table, ["pdf_layer", "tess_ft"])
    both = next(r for r in rows if r["group"] == "pooled" and r["half"] == "both")
    assert both["how"] == "families" and both["pages"] == 2 and both["pages_whole"] == 1
    assert both["m"]["cov"][3:] == [9, 9] and both["m"]["err"][3:] == [0, 9]
    rows = P.panel_rows(table, ["indra", "pdf_layer"])
    both = next(r for r in rows if r["group"] == "pooled" and r["half"] == "both")
    assert both["pages"] == 1 and both["m"]["cov"][3:] == [6, 7] and both["m"]["dcov"][4] == 2
    assert P.single_rows(table, "indra")[0]["tok"] == 7


def test_look_alike_wrong_is_folded():
    pages = [page("p1", "modern_2002on", "dev", True, ["a"])]
    truth = {"a": {"id": "a", "set": "page", "gold": "15-Х-1953"}}
    rd = {r: [{"pid": "p1", "outcome": "ok", "text": "15-X-1953"}] for r in ("tesseract", "indra")}
    gold = P.panel_gold(pages, truth)
    T = P.token_table(pages, truth, {r: P.align_reader(x, gold) for r, x in rd.items()})
    m = P.panel_rows(T, ["indra", "tesseract"])[0]["m"]
    assert m["err"][3] == 0 and m["cov"][3] == m["cov"][4]                        # the comparison form folds look-alike letters


def test_cp_upper_and_tier():
    assert P.cp_upper(0, 0) is None and P.cp_upper(5, 5) == 1.0
    assert abs(P.cp_upper(0, 1000) - 0.003682) < 1e-5
    good = {"err": [0.0005, 0.0, 0.001, 1, 2000], "derr": [0.0, 0.0, 0.0, 0, 3000]}
    assert P.tier(good) == 1
    assert P.tier({"err": [0.002, 0.0, 0.004, 4, 2000], "derr": [0.0, 0.0, 0.0, 0, 10]}) == 4
    assert P.holds(None) == (None, None)
    assert P.flat({"panel": ["a", "b"], "size": 2, "how": "kinds", "group": "pooled", "half": "both", "pages": 1, "pages_whole": 1,
                   "m": {k: [0.0, None, None, 0, 1] for k in P.RATIOS}})["tier"] == 4
