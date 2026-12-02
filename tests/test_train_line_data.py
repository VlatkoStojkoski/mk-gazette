"""The line reader's training-line recipe on made-up pages: locating readings on Tesseract's lines, the agreement rule, the draw,
the veto and the exact-text rule."""
from mkgazette.compare import TOKEN, loose_key
from mkgazette.train import line_data as LD

PAGE = ("Член 12\nОвој закон влегува во сила осмиот\nден од денот на објавувањето во „Службен\nвесник на Република Македонија“.\n"
        "Бр. 07-1234/1")
TESS = [[loose_key(m.group(0)) for m in TOKEN.finditer(x)] for x in PAGE.split("\n")]


def test_markup_outside_a_line_does_not_spoil_it_markup_inside_does():
    a = ("**Член 13**\n\nОвој закон влегува во сила осмиот ден од денот на објавувањето во „Службен весник на Република "
         "Македонија“.\n\nБр. 07-1234/1")
    r = LD.line_readings(TESS, a)
    assert r[0] == "Член 13" and r[4] == "Бр. 07-1234/1"
    assert LD.line_readings(TESS, a.replace("**Член 13**", "**Член** 13"))[0] is None


def test_a_running_text_is_cut_at_tesseracts_line_ends():
    b = ("Член 13\nОвој закон влегува во сила осмиот ден од денот на објавувањето во „Службен весник на Република Македонија“.\n"
         "Бр. 07-1234/1")
    assert LD.line_readings(TESS, b) == ["Член 13", "Овој закон влегува во сила осмиот", "ден од денот на објавувањето во „Службен",
                                         "весник на Република Македонија“.", "Бр. 07-1234/1"]


def test_an_end_beside_a_word_only_the_reader_has_is_not_clean():
    r = LD.line_readings(TESS, "Член 13 Нов збор\nОвој закон влегува во сила осмиот ден")
    assert r[0] is None and r[1] is None


def test_closing_punctuation_only_the_reader_has_joins_the_line_before():
    r = LD.line_readings(TESS, "Член 12.\nОвој закон влегува во сила осмиот\nден")
    assert r[0] == "Член 12." and r[1] == "Овој закон влегува во сила осмиот"


def test_a_dash_only_the_reader_has_between_two_lines_gives_neither_line():
    assert LD.line_readings(TESS[:3], "Член 12\nОвој закон влегува во сила осмиот\n- ден од денот")[1] is None


def test_unrelated_text_is_located_nowhere():
    assert LD.line_readings(TESS, "Сосема друг текст на страницата\nкој нема врска со ништо тука") == [None] * 5


def test_judge_needs_two_families_character_for_character():
    j = LD.judge({"pdf_layer": "Член 13", "haiku": "Член 13", "indra": "Член 12"})
    assert j == {"rule": "base", "label": "Член 13", "families": ["pdf_layer", "haiku"], "dissent": True}
    assert LD.judge({"pdf_layer": "Член 13", "haiku": "Член 13", "indra": "Член 13"})["rule"] == "strict"
    assert LD.judge({"pdf_layer": "ЧЛЕН 13", "haiku": "Член 13"}) == {"rule": "loose", "label": None, "families": ["pdf_layer", "haiku"],
                                                                      "dissent": False}
    assert LD.judge({"pdf_layer": "Член 13"}) is None


def words(lines):
    """made-up Tesseract words, one block, a line per entry, 30 px a line"""
    out = []
    for n, text in enumerate(lines):
        x = 100
        for w in text.split():
            out.append([w, 90.0, x, 100 + 30 * n, 12 * len(w), 20, 1, 1, n + 1])
            x += 12 * len(w) + 10
    return out


def test_page_label_rows_labels_only_lines_two_families_agree_on():
    page = {"pid": "abcdef012345-0001", "sha256": "ab" * 32, "page": 1, "year": 1961, "page_class": "abbyy_layer", "group": "e60"}
    lines = ["Член 12 од законот", "Овој закон влегува во сила"]
    rd = LD.page_readings("abbyy_layer", layer_text="Член 12 од законот\nОвој закон влегува во сила",
                          haiku="Член 12 од законот\nОвој закон влегуеа во сила", indra="Член 12 од законот")
    rows, tally = LD.page_label_rows(page, words(lines), rd)
    assert [r["label"] for r in rows] == ["Член 12 од законот"]
    r = rows[0]
    assert r["rule"] == "strict" and r["families"] == ["pdf_layer", "haiku", "indra"] and r["order"] == 0
    assert r["families_on_page"] == ["pdf_layer", "haiku", "indra"] and r["line_id"] == LD.line_id(page["pid"], r["box"])
    assert tally["pages"] == 1 and tally["lines_ok"] == 2 and tally["located_haiku"] == 2 and tally["rule_strict"] == 1


def test_the_text_layer_is_a_family_only_on_layer_pages():
    assert LD.page_readings("image_only_scanned", layer_text="x")["pdf_layer"] is None
    assert LD.page_readings("layer_raster", layer_text="x")["pdf_layer"] == "x"


def row(pid, sha, n, fams, label="Текст", order=0):
    return {"line_id": f"L{pid}{order}", "pid": pid, "sha256": sha, "page": 1, "year": 1960, "page_class": "abbyy_layer", "group": "e60",
            "order": order, "box": [0, 0, 1, 1], "families_on_page": fams, "rule": "base", "label": label, "families": fams[:2],
            "dissent": False}


def train_sha(i):
    """a PDF hash that is not a validation PDF"""
    while True:
        s = f"{i:064x}"
        if not LD.is_validation_pdf(s):
            return s
        i += 10_000


def test_draw_takes_free_pages_up_to_the_cap_then_other_pages_by_the_rare_share():
    free = ["pdf_layer", "haiku", "indra"]
    other = ["pdf_layer", "indra"]
    by_page = {}
    for i in range(6):
        sha = train_sha(i)
        rows = [row(f"f{i}", sha, 0, free, "ќе" if k == 0 else "Текст", k) for k in range(4)]   # a quarter with ќ
        by_page[f"f{i}"] = rows
    for i in range(6, 12):
        sha = train_sha(i)
        by_page[f"o{i}"] = [row(f"o{i}", sha, 0, other, "Текст", k) for k in range(4)]
    out, info = LD.draw_group(by_page, cap=1000)
    assert info["train_from_free_pages"] == 24 and info["natural_rare_share"] == 0.25
    # other pages only while the rare share stays at half the natural rate: 6 rare lines / (0.25 * 0.5) = 48 lines at most
    assert info["train_from_other_pages"] == 24 and info["train"] == 48
    out, info = LD.draw_group(by_page, cap=8)
    assert info["train_from_free_pages"] == 8                    # whole pages while under the cap
    assert all(r["set"] == "train" for r in out)


def test_veto_needs_one_family_plus_indra_and_more_rare_letters_in_tesseract():
    r = {"families": ["haiku", "indra"], "label": "ке", "tesseract": "ќе"}
    assert LD.vetoed(r)
    assert not LD.vetoed({**r, "families": ["pdf_layer", "haiku"]})
    assert not LD.vetoed({**r, "label": "ће"})                  # Serbian: mkd Tesseract writes ќ for ћ
    assert not LD.vetoed({**r, "tesseract": "ке"})


def test_exact_line_text_takes_a_whole_line_alone():
    layer = [[100, 100, 160, 130, "Член"], [170, 100, 200, 130, "12"], [100, 300, 160, 330, "друго"]]
    assert LD.exact_line_text([95, 98, 205, 132], layer) == ("Член 12", None)
    assert LD.exact_line_text([95, 98, 165, 132], layer) == (None, "other_word_in_crop")   # "12" is in its widest crop
    assert LD.exact_line_text([500, 500, 600, 530], layer) == (None, "no_layer_word")


def test_groups_and_trainable_pages():
    assert [LD.group_of(y) for y in (1945, 1959, 1960, 1975, 1990, 1991, 2001, 2002)] == ["e45", "e45", "e60", "e70", "e80", "e91", "e91", "mod"]
    base = {"path": "read", "year": 1962, "half": "dev", "held_out": None}
    assert LD.trainable_group(base) == ("e60", "in")
    assert LD.trainable_group({**base, "half": "test"}) == (None, "out_test")
    assert LD.trainable_group({**base, "year": 1975}) == (None, "out_held_None")
    assert LD.trainable_group({**base, "path": "layer", "year": 2010}) == ("modx", "in")
    assert LD.trainable_group({**base, "path": "layer"}) == (None, "out_other")


def test_set_hash_depends_on_every_line():
    a = [{"line_id": "L1", "png_sha256": "00", "label": "а"}]
    h1 = LD.set_hash([("ab" * 32, LD.index_hash(a))])
    assert h1 != LD.set_hash([("ab" * 32, LD.index_hash([{**a[0], "label": "б"}]))])
    assert h1 == LD.set_hash([("ab" * 32, LD.index_hash(a))])
