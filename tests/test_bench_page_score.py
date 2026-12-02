from mkgazette.bench import page_score as S

TEXT = "Член 5\nОвој закон влегува во сила на осмиот ден од де-\nнот на објавувањето во „Службен весник“.\n\nЧлен 6\nСе укинува Законот 12/1990."


def gold(i, text, order=None, set_="page", **kw):
    return {"id": f"g{i}", "text": text, "set": set_, "order": order, "no_text": False, "unreadable": False, **kw}


def test_reading_forms_strip_markup_and_join_hyphens():
    plain, joined = S.reading_forms("## **Член 5**\n| a | b |\n|---|---|\nод де-\nнот <b>на</b> &amp;")
    assert plain == "Член 5 а b од де- нот на &"
    assert joined == "Член 5 а b од денот на &"
    assert S.reading_forms("ред\nред")[1] is None


def test_locate():
    assert S.locate("закон", "овој закон влегува") == (0, 5, 10)
    d, s, e = S.locate("закони", "овој закон влегува")
    assert d == 1 and "овој закон влегува"[s:e].startswith("закон")
    assert S.locate("абв", "") == (3, 0, 0)


def test_score_line_located_and_dropped():
    forms = S.reading_forms(TEXT)
    r = S.score_line("Се укинува Законот 12/1990.", forms)
    assert r["located"] and r["dist"] == 0 and r["word_dist"] == 0 and r["digit_tokens"] == 1
    r = S.score_line("Се укинува Законот 13/1990.", forms)
    assert r["located"] and r["dist"] == 1 and r["digit_wrong"] == 1
    assert not S.score_line("Ова воопшто не е на страницата", forms)["located"]
    r = S.score_line("Овој закон влегува во сила на осмиот ден од де-", forms)            # the truth keeps the line-end hyphen
    assert r["located"] and r["dist"] == 0


def test_no_text_line_between_located_lines():
    lines = [gold(1, "Член 5", 0), gold(2, "[NO TEXT]", 1, no_text=True), gold(3, "Овој закон влегува во сила на осмиот ден од де-", 2)]
    rows = S.score_page("Член 5\nXXXXXX\nОвој закон влегува во сила на осмиот ден од де-", lines)
    assert rows[1]["measurable"] and rows[1]["invented"]
    rows = S.score_page("Член 5\nОвој закон влегува во сила на осмиот ден од де-", lines)
    assert rows[1]["measurable"] and not rows[1]["invented"]


def test_sums_and_ratios():
    lines = [gold(1, "Член 5", 0), gold(2, "Член 99 нема", 1), gold(3, "⍰ ред", 2, unreadable=True)]
    rows = S.score_page(TEXT, lines)
    s = S.page_sums(rows)
    assert s["lines"] == 2 and s["dropped"] == 1 and s["unreadable_lines"] == 1 and s["all_err"] == s["loc_err"] + len("Член 99 нема")
    r = S.ratios([s, s, s])
    assert r["dropped"]["v"] == 0.5 and r["dropped"]["lo"] == 0.5 and r["cer_located"]["v"] == 0.0


def test_tables_and_output():
    pages = [{"pid": "p1", "era": "old_1945_1989", "stratum": "a", "half": "dev", "set": "page", "reference": True,
              "lines": [{"id": "g1", "order": 0}, {"id": "g2", "order": 1}, {"id": "g9", "order": 2}]},
             {"pid": "p2", "era": "modern_2002on", "stratum": "b", "half": "test", "set": "random", "reference": False,
              "lines": [{"id": "g3", "order": None}]}]
    truth = {"g1": {"id": "g1", "gold": "Член 5", "set": "page"}, "g2": {"id": "g2", "gold": "Член 6", "set": "page"},
             "g9": {"id": "g9", "gold": None, "set": "page"}, "g3": {"id": "g3", "gold": "Се укинува Законот 12/1990.", "set": "random"}}
    gold, undecided = S.page_gold(pages, truth)
    assert [g["id"] for g in gold["p1"]] == ["g1", "g2"] and undecided == {"p1": 1}
    readings = [{"pid": "p1", "outcome": "ok", "text": TEXT, "passed": True}, {"pid": "p2", "outcome": "error", "text": ""}]
    rows = S.tables({"r": S.score_reader(readings, gold)}, pages, undecided)
    pooled = next(r for r in rows if r["subset"] == "all" and r["set"] == "all" and r["half"] == "both" and r["by"] == "pooled")
    assert pooled["pages"] == 2 and pooled["no_answer"] == 1 and pooled["lines"] == 2 and pooled["undecided_lines"] == 1
    assert pooled["cer_all"]["v"] == 0.0
    flat = S.flat(pooled)
    assert flat["undecided_share"] == round(1 / 3, 5) and set(flat) == set(S.CSV_COLUMNS)
    assert "| r | 2 (1 no answer) |" in S.markdown(rows, "t")
