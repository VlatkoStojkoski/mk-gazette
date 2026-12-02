import pytest

from mkgazette import grade as G
from mkgazette.compare import tokens, token_key, comparison_tokens


def line(text, x0=100, y0=200, w=600, h=40):
    """a line of the line reader's record holding `text`: its characters' frames evenly spread over the crop"""
    n = len(text)
    w300 = int(w * 1.5)
    w48 = w300 // 8
    fx = [int(k * (w48 / 8 - 1) / max(1, n)) for k in range(n)]
    return {"text": text, "start_frame": fx, "conf": [990] * n, "width": w300, "width_48": w48,
            "rect_300": [x0 * 1.5, y0 * 1.5, x0 * 1.5 + w300, (y0 + h) * 1.5], "box_200": [x0, y0, x0 + w, y0 + h],
            "box_300": [x0 * 1.5, y0 * 1.5, (x0 + w) * 1.5, (y0 + h) * 1.5], "level_box_200": None}


def page(lines):
    return {"status": "ok", "lines": [line(t, y0=200 + 50 * k) for k, t in enumerate(lines)], "render_size": [1654, 2339],
            "skew": 0.0}


LINES = ["Член 5", "Овој закон влегува во сила на 12 мај 1990."]
TEXT = "\n".join(LINES)


# ---------------------------------------------------------------------------------------------------- rules
def test_agrees():
    assert not G.agrees({"line_reader", "abbyy", "page_reader"}, "old_1945_1989")     # three kinds, three families
    assert G.agrees({"line_reader", "abbyy", "tesseract", "indra"}, "old_1945_1989")
    assert not G.agrees({"line_reader", "abbyy", "tesseract"}, "old_1990_2001")
    assert G.agrees({"line_reader", "abbyy", "tesseract", "page_reader"}, "old_1990_2001")
    assert not G.agrees({"line_reader", "tesseract", "indra"}, "modern_image")         # three kinds and four families
    assert G.agrees({"line_reader", "tesseract", "indra", "page_reader"}, "modern_2002on")
    assert G.grade_of({"abbyy", "tesseract"}, "old_1945_1989") == "single"              # one kind
    assert G.grade_of({"line_reader", "tesseract"}, "old_1945_1989") == "disputed"


def test_tables_name_every_reader_once():
    for k, order in G.PIVOT.items():
        assert sorted(order) == sorted(G.READERS), k
    assert sorted(G.TIE_ORDER) == sorted(G.READERS)
    assert set(G.AGREE) == set(G.ERAS)


def test_unknown_reader_is_refused():
    with pytest.raises(ValueError):
        G.grade_page({"ocr_x": "текст"})


# ---------------------------------------------------------------------------------------------------- one page
def test_pivot_grades_and_boxes():
    rd = {"pdf_layer": TEXT, "tess_ft": TEXT.replace("12", "17"), "indra": TEXT, "page_reader": TEXT}
    words = [[w, 90, 10 * i, 5, 9, 9, 1, 1, 1] for i, w in enumerate(TEXT.split())]
    c = G.grade_page(rd, page(LINES), words, era="old_1945_1989", page_class="abbyy_layer")
    assert c["pivot"] == "line_reader" and c["pivot_family"] == "line_reader"
    g = {t["text"]: t["grade"] for t in c["tokens"]}
    assert g["закон"] == "agreed"
    assert g["12"] == "agreed"                     # tess_ft disagrees; four families agree
    assert all(t["box_source"] == "line" for t in c["tokens"])
    b = c["tokens"][0]["box"]
    assert (b[1], b[3]) == (200, 240)
    assert c["tokens"][0]["box"][2] < c["tokens"][1]["box"][2]
    assert sum(c["grade_counts"].values()) == len(c["tokens"])


def test_single_and_disputed():
    rd = {"pdf_layer": TEXT.replace("сила", "сипа"), "tess_ft": TEXT.replace("сила", "сипа"), "indra": TEXT.replace("сила", "сииа")}
    c = G.grade_page(rd, page(LINES), None, era="old_1945_1989")
    g = {t["text"]: t["grade"] for t in c["tokens"]}
    assert g["сила"] == "single"
    assert g["закон"] == "agreed"


def test_vote():
    rd = {r: "Овој закон влегува во сипа" for r in ("pdf_layer", "page_reader", "indra", "haiku")}
    c = G.grade_page(rd, page(["Овој закон влегува во сила"]), None, era="old_1945_1989")
    last = c["tokens"][-1]
    assert (last["basis"], last["text"], last["grade"]) == ("vote", "сипа", "agreed")
    assert last["reader"] == "haiku"               # the tie order's first reader
    assert "line_reader" not in last["families"]


def test_no_reading_is_unread():
    c = G.grade_page({}, None, None, era="modern_image")
    assert c["pivot"] is None and c["tokens"] == [] and c["grade_counts"] == {"unread": 1}


def test_fallback_pivot_and_tess_box():
    rd = {"indra": "Член 5 закон", "tesseract": "Член 5 закон"}
    words = [["Член", 90, 10, 5, 30, 9, 1, 1, 1], ["5", 90, 50, 5, 9, 9, 1, 1, 1], ["закон", 90, 70, 5, 40, 9, 1, 1, 1]]
    c = G.grade_page(rd, None, words, era="modern_image", page_class="layer_raster")
    assert c["pivot"] == "indra"
    assert [t["box_source"] for t in c["tokens"]] == ["tess_align"] * 3
    assert c["tokens"][2]["box"] == [70, 5, 110, 14]


def test_chance_run_is_not_support():
    sup, _, _ = G.align(list("abcdefghij") + ["на"] + list("klmnopqrst"), list("ABCDEFGHIJ") + ["на"] + list("KLMNOPQRST"))
    assert not any(sup)
    assert all(G.align(["а", "б", "в"], ["а", "б", "в"])[0])


def test_two_reads_of_one_reader():
    # the latest read is the pivot; the earlier one is aligned to it and counted under the same family
    rd = {"haiku": ["Член 5 закон за 17", "Член 5 закон за 12"], "pdf_layer": "Член 5 закон за 12"}
    c = G.grade_page(rd, None, None, era="old_1945_1989")
    assert c["pivot"] == "haiku" and c["readers"] == ["haiku", "pdf_layer"]
    assert c["tokens"][-1]["text"] == "12"
    assert c["tokens"][-1]["families"] == ["abbyy", "haiku"]
    assert c["cases"][0]["why"] == ["pivot_reads_differ"]


def test_chosen_lines():
    c = G.grade_page({"pdf_layer": TEXT}, page(LINES), None, era="old_1945_1989")
    t, where = G.chosen_lines(c)
    assert t == TEXT
    assert t[where[1][0]:where[1][1]] == "5"


# ---------------------------------------------------------------------------------------------------- words broken at a line end
def test_agreement_on_the_same_shape():
    lines = ["Со оваа наредба и од-", "редбите на законот"]
    broken, joined = "\n".join(lines), "Со оваа наредба и одредбите на законот"
    c = G.grade_page({"pdf_layer": broken, "tess_ft": broken, "haiku": joined, "indra": joined}, page(lines), None,
                     era="old_1945_1989")
    toks = c["tokens"]
    assert [t["text"] for t in toks[4:7]] == ["од", "-", "редбите"]
    assert [t["hyphen"] for t in toks[4:7]] == ["head", "mark", "tail"]
    for t in toks[4:7]:
        assert t["grade"] == "agreed" and t["box_source"] == "line"
        assert set(t["families"]) == {"line_reader", "abbyy", "tesseract", "haiku", "indra"}
    assert toks[6]["box"][1] > toks[4]["box"][1]
    assert G.chosen_lines(c)[0] == broken


def test_page_readers_support_a_broken_word():
    c, sp = tokens("од-\nредбите")
    ck, g, _ = comparison_tokens(c, sp, [token_key(c[a:b]) for a, b in sp])
    assert not any(G.align(["од", "-", "редбите"], ["одредбите"])[0])
    assert all(G.align_tokens(g, [[0]], ck, ["одредбите"], 3, 1)[0])


def test_joined_pivot_against_a_broken_line_reading():
    lines = ["закон за од-", "редбите"]
    c = G.grade_page({"indra": "закон за одредбите", "tesseract": "\n".join(lines)}, page(lines), None, era="modern_image",
                     page_class="layer_raster")
    assert c["pivot"] == "indra"
    last = c["tokens"][-1]
    assert (last["text"], last["hyphen"], last["box_source"]) == ("одредбите", "joined", "line_part")
    assert last["box"][1] == 200 and "line_reader" in last["families"]


def test_vote_keeps_the_printed_form():
    printed = "од инсеката и пара-\nзита;"
    rd = {"pdf_layer": printed, "tess_ft": printed, "indra": "од инсеката и паразита;", "page_reader": "од инсеката и паразита;"}
    c = G.grade_page(rd, page(["од инсеката и пара", "зита;"]), None, era="old_1990_2001", page_class="abbyy_layer")
    assert [t["text"] for t in c["tokens"] if t["basis"] == "vote"] == ["пара-", "зита"]
    assert G.chosen_lines(c)[0] == printed


def test_vote_over_a_broken_word_piece_by_piece():
    printed = "личен доход на работ-\nникот"
    rd = {"pdf_layer": printed, "tess_ft": printed, "indra": "личен доход на работникот", "page_reader": "личен доход на работникот"}
    c = G.grade_page(rd, page(["личен доход на работ-", "пикот"]), None, era="old_1945_1989", page_class="abbyy_layer")
    assert [(t["text"], t["basis"], t["hyphen"]) for t in c["tokens"][3:]] == [
        ("работ", "vote", "head"), ("-", "vote", "mark"), ("никот", "vote", "tail")]
    assert G.chosen_lines(c)[0] == printed


def test_empty_voted_tokens_add_no_line_break():
    ch = {"text": "а б\nв г", "spans": [(0, 1), (2, 3), (4, 5), (6, 7)],
          "tokens": [{"text": "а", "basis": "pivot"}, {"text": "бв", "basis": "vote"}, {"text": "", "basis": "vote"},
                     {"text": "г", "basis": "pivot"}]}
    assert G.chosen_lines(ch)[0] == "а бв г"


# ---------------------------------------------------------------------------------------------------- box fallbacks
def test_line_char_for_another_tokenisation():
    c = G.grade_page({"indra": "С О Д Р Ж И Н А на бројот"}, page(["СОДРЖИНА на бројот"]), None, era="modern_image",
                     page_class="layer_raster")
    letters = c["tokens"][:8]
    assert [t["box_source"] for t in letters] == ["line_char"] * 8
    xs = [t["box"][0] for t in letters]
    assert xs == sorted(xs)
    assert [t["box_source"] for t in c["tokens"][8:]] == ["line", "line"]


def test_line_find_for_another_reading_order():
    lines = ["Претседател на Владата", "Член 1 оваа одлука", "Член 2 се објавува"]
    c = G.grade_page({"indra": "Член 1 оваа одлука Член 2 се објавува Претседател на Владата"}, page(lines), None,
                     era="modern_image", page_class="layer_raster")
    by = {t["text"]: t for t in c["tokens"]}
    assert all(t["box"] is not None for t in c["tokens"])
    assert by["Претседател"]["box"][1] == 200 and by["Претседател"]["box_source"] in ("line_find", "line_key")


def test_tess_char_joins_words_of_one_line():
    words = [["СОДР", 90, 100, 50, 40, 20, 1, 1, 1], ["ЖИНА", 90, 145, 50, 40, 20, 1, 1, 1], ["бројот", 90, 200, 50, 60, 20, 1, 1, 1]]
    c = G.grade_page({"indra": "СОДРЖИНА бројот"}, None, words, era="modern_image", page_class="layer_raster")
    assert (c["tokens"][0]["box_source"], c["tokens"][0]["box"]) == ("tess_char", [100, 50, 185, 70])
    assert c["tokens"][1]["box_source"] == "tess_align"


def test_a_box_must_hold_its_token():
    assert G.holds("сила", "снла")
    assert not G.holds("сила", "сер ити лакоа")
    assert not G.holds("1", "7")
    c = G.grade_page({"indra": "сила"}, page(["абвгд ежзий клмноп"]), None, era="modern_image", page_class="layer_raster")
    assert c["tokens"][0]["box"] is None


def test_no_geometry_no_box():
    c = G.grade_page({"indra": "табела без линии"}, page(["нештососемадруго"]), [], era="modern_image", page_class="layer_raster")
    assert all(t["box"] is None and t["box_source"] is None for t in c["tokens"])
