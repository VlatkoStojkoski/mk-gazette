from mkgazette import grade as G
from mkgazette.bench import grade_score as S


def graded(text, grades):
    """a graded page whose pivot reading is `text`, one grade per token"""
    _, spans = __import__("mkgazette.compare", fromlist=["tokens"]).tokens(text)
    toks = [{"text": text[a:b], "basis": "pivot", "grade": g} for (a, b), g in zip(spans, grades)]
    return {"pivot": "line_reader", "text": text, "spans": [list(s) for s in spans], "tokens": toks}


def test_chosen_text_maps_words_to_tokens():
    pg = graded("Член 5.\nво сила", ["agreed", "agreed", "single", "disputed", "agreed"])
    (plain, joined), (pw, jw), miss = S.forms_with_words(pg)
    assert plain == "Член 5. во сила" and joined is None and miss == 0
    assert pw == [{0}, {1, 2}, {3}, {4}]


def test_score_page_grades_and_missing():
    pg = graded("Член 5.\nво сила", ["agreed", "agreed", "single", "disputed", "agreed"])
    rows, _ = S.score_page(pg, [{"id": "a", "text": "Член 5."}, {"id": "b", "text": "во сила"}, {"id": "c", "text": "сосема друг ред тука"}])
    by = {(r["id"], r["i"]): r for r in rows}
    assert by[("a", 0)]["grade"] == "agreed" and by[("a", 1)]["grade"] == "single"     # `5.` spans two chosen tokens: the lowest
    assert by[("b", 0)]["grade"] == "disputed" and by[("b", 1)]["right"]
    assert by[("c", 0)]["grade"] == "missing"
    rows, _ = S.score_page(pg, [{"id": "a", "text": "Член 5."}], held={("a", 0)})
    assert [r["i"] for r in rows] == [1]


def test_hyphen_joined_word_maps_to_both_pieces():
    pg = graded("од де-\nнот", ["agreed", "agreed", "single", "agreed"])
    rows, _ = S.score_page(pg, [{"id": "a", "text": "од денот"}])
    assert [r["grade"] for r in rows] == ["agreed", "single"]


def test_summarize_and_bootstrap():
    rows = []
    for p in range(10):
        rows += [{"pid": f"p{p}", "era": "old_1945_1989", "half": "dev" if p % 2 else "test", "id": "x", "i": k, "cmp": "a", "value": "a",
                  "digit": k == 0, "grade": "agreed" if k else "single", "right": not (p == 0 and k == 1), "pivot": "line_reader"} for k in range(5)]
    res = S.summarize(rows, boot=200)
    g = res["old_1945_1989|both"]
    assert g["tokens"] == 50 and g["share:agreed"][3:] == [40, 50] and g["err:agreed"][3:] == [1, 40]
    assert g["A1"]["point_ok"] is False and g["coverage_target"]["met"]
    assert S.boot_ci([("a", 1, 0)]) == (None, None)
    assert "| old_1945_1989 | both | 50 (10) |" in S.markdown(res, "t")


def test_on_a_real_grade():
    lines = {"status": "ok", "render_size": [1654, 2339], "skew": 0.0, "lines": []}
    pg = G.grade_page({"pdf_layer": "Член 5 од законот", "tess_ft": "Член 5 од законот", "indra": "Член 5 од законот"}, None, None,
                      era="old_1945_1989", page_class="abbyy_layer")
    rows, _ = S.score_page(pg, [{"id": "a", "text": "Член 5 од законот"}])
    assert all(r["right"] for r in rows) and {r["grade"] for r in rows} <= {"agreed", "disputed", "single"}
    assert lines["status"] == "ok"
