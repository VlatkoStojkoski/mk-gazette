import pymupdf
import pytest

from mkgazette import pdftext as PT


def line(id_, text, x0=50, y0=100, x1=250, y1=110, font="Times New Roman", size=10.0, zone="body"):
    return {"id": id_, "text": text, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "font": font, "size": size, "marks": [],
            "segs": [{"x0": x0, "x1": x1, "at": 0}], "zone": zone, "col": "F", "sid": 0}


# ---------------------------------------------------------------- page records from a small PDF made here
def two_column_pdf():
    doc = pymupdf.open()
    for n in range(2):
        page = doc.new_page(width=595, height=842)
        page.insert_text((60, 40), f"{n + 101}", fontsize=9)                         # a page number: a running head on page 2
        for k in range(14):
            page.insert_text((60, 120 + 14 * k), f"left column line {k} text", fontsize=10)
            page.insert_text((330, 120 + 14 * k), f"right column line {k} text", fontsize=10)
        page.insert_text((60, 400), "a full width line that runs across the gutter of the page, from one margin to the other", fontsize=11)
    return doc


def test_read_page_orders_columns_and_zones():
    doc = two_column_pdf()
    rec = PT.read_page(doc[1], 2)
    texts = [l["text"] for l in rec["lines"]]
    assert rec["columns"] == 2 and 160 < rec["gutter"] < 330
    assert texts[0] == "102" and rec["lines"][0]["zone"] == "running_header"
    assert texts[1:15] == [f"left column line {k} text" for k in range(14)]
    assert texts[15:29] == [f"right column line {k} text" for k in range(14)]
    assert texts[-1].startswith("a full width line") and rec["lines"][-1]["col"] == "F"
    assert [l["id"] for l in rec["lines"]][:2] == ["p2l0", "p2l1"]
    assert "102" not in rec["text"] and rec["letters"] > 100
    assert rec["images"] == 0 and rec["raster"] == []


def test_first_page_has_no_running_head():
    rec = PT.read_page(two_column_pdf()[0], 1)
    assert rec["lines"][0]["zone"] == "body"


def test_layer_text_is_plain_get_text():
    doc = two_column_pdf()
    assert PT.layer_text(doc[0]) == doc[0].get_text()


def test_merge_rows_joins_a_row():
    a = line("a", "Total", x0=50, x1=80)
    b = line("b", "125", x0=200, x1=215)
    a["sid"], b["sid"] = 0, 1
    a["col"] = b["col"] = "F"
    (m,) = PT.merge_rows([a, b])
    assert m["text"] == "Total\t125" and m["segs"][1]["at"] == 6


def test_fit_page_numbers_returns_an_act_number_to_the_body():
    pages = []
    for n in range(1, 6):
        heads = [line(f"p{n}l0", f"Стр. {n + 10}", zone="running_header" if n > 1 else "body")]
        if n == 3:
            heads.append(line("p3l1", "1234", zone="running_header"))
        pages.append({"n": n, "lines": heads + [line(f"p{n}l9", "текст")]})
    assert PT.fit_page_numbers(pages) == 10
    assert pages[2]["lines"][1]["zone"] == "body" and pages[2]["printed_page"] == 13
    assert "1234" in pages[2]["text"]


# ---------------------------------------------------------------- character fixes
def test_homoglyphs_follow_the_word_majority():
    assert PT.homoglyph_fixes("Peпублика") == [(0, 1, "P", "Р"), (1, 2, "e", "е")]
    assert PT.homoglyph_fixes("UE-4 Pоrt") == [(6, 7, "о", "o")]
    assert PT.homoglyph_fixes("Скопје Skopje") == []


def test_mac_c_line_is_decoded():
    lex = {"државата", "поддршка"}
    l = line("l", "dr`avata poddr{ka", font="MAC C Times")
    assert PT.fix_line(l, lex, {}) == "државата поддршка"


def test_times_new_roman_quote_codes():
    assert PT.fix_line(line("l", "―Службен весник‖"), set(), {}) == "“Службен весник”"


def test_albanian_keyboard_font():
    l = line("l", "p[r t[ drejtat e ve]anta", font="AlbanianNewRoman")
    assert PT.fix_line(l, set(), {}) == "për të drejtat e veçanta"


def test_font_encodings_found_from_words():
    lex = {"закон", "државата", "буџетот", "поддршка", "износ", "вкупно"}
    words = "zakon dr`avata bu~etot poddr{ka iznos vkupno " * 4
    recs = [{"letters": 500, "lines": [line("l", words, font="Arial")]}]
    enc = PT.font_encodings(recs, lex)
    assert enc == {"Arial": "macc"}
    fixed = PT.fix_line(line("x", "INN dr`avata", font="Arial"), lex, enc)
    assert fixed == "INN државата"


def test_inset_rows_put_a_glyph_back():
    lex = {"однос"}
    t = "о нос"
    row = {"line": "h", "op": "replace", "start": 1, "end": 2, "from": " ", "to": "д", "kind": "orphan"}
    assert PT._keep_inset(row, t, lex, [])
    assert PT.fix_line(line("h", t), lex, {}, [row]) == "однос"


def test_join_of_known_words_a_space_apart_is_dropped():
    lex = {"нето", "плата", "нетоплата"}
    row = {"line": "h", "op": "replace", "start": 4, "end": 5, "from": " ", "to": "", "gap": 0.8, "kind": "join"}
    assert not PT._keep_inset(row, "нето плата", lex, [])


# ---------------------------------------------------------------- hyphens and page text
def test_hyphens():
    lex = {"паричен", "оснива", "њето", "основа"}
    texts = ["еднократен па-", "ричен надоместок, АД-", "Скопје и оснива-", "њето е"]
    assert PT.hyphen_decisions(texts, lex) == {0: "joined", 1: "acronym", 2: "kept"}
    out = PT.page_text([(str(i), t) for i, t in enumerate(texts)], lex)
    assert out == "еднократен паричен надоместок, АД-Скопје и оснива-\nњето е"


def test_page_text_drops_emptied_lines():
    assert PT.page_text([("a", "прв"), ("b", ""), ("c", "  втор ")], set()) == "прв\nвтор"


@pytest.mark.parametrize("a,b,want", [("АД", "Скопје", True), ("ИОП", "от", True), ("ЗА", "КОНОТ", False), ("за", "кон", False)])
def test_acronym_hyphen(a, b, want):
    assert PT.acronym_hyphen(a, b) is want


def test_build_lexicon():
    mk_page = "закон за буџетот\nзакон за буџетот\nзакон за буџе-\nтот и закон"
    sq_page = "Ligji për buxhetin e vitit\nLigji për buxhetin e vitit\nLigji për buxhetin e vitit"
    mk, sq = PT.build_lexicon([(2010, mk_page), (2008, "закон закон закон друго друго друго"), (2013, sq_page),
                               (2011, sq_page)])
    assert mk == ["закон"]           # 2008 not counted; "за" too short; "буџетот" seen twice whole, its broken fragments dropped
    assert sq == ["buxhetin", "ligji", "për", "vitit"]
