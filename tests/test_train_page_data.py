"""The page reader's training pages on made-up rows: the label text, the filters, the draw's quotas, the examples."""
from mkgazette.train import page_data as PD

TEXT = " ".join(f"збор{i} член {i}" for i in range(40))           # 120 tokens


def test_plain_turns_markup_into_lines():
    t = "# Наслов\n\n**Член 1**\n<table><tr><td>а</td><td>б</td></tr><tr><td>в</td></tr></table>"
    assert PD.plain(t) == "Наслов\n\nЧлен 1\nа | б\nв"


def test_a_good_label_passes_every_filter():
    fail, m = PD.filters(TEXT, {"indra": TEXT, "tesseract": TEXT})
    assert fail == [] and m["recall"] == 1.0 and m["ref"] == "two_of"


def test_filters_in_order():
    assert PD.filters("кратко", {"indra": TEXT})[0][0] == "empty"
    assert PD.filters(TEXT, {"indra": TEXT}, stop="max_tokens")[0] == ["truncated"]
    half = " ".join(TEXT.split()[:60])
    assert PD.filters(half, {"indra": TEXT, "tesseract": TEXT})[0] == ["dropped"]
    latin = TEXT.translate(str.maketrans("зборчлен", "zborclen"))
    assert "translit" in PD.filters(latin, {"indra": TEXT, "tesseract": TEXT})[0]
    loop = TEXT + "\n" + "\n".join(["ист ред на страницата"] * 5)
    assert "repetition" in PD.filters(loop, {"indra": TEXT, "tesseract": TEXT})[0]


def test_modernised_spelling_is_caught():
    old = TEXT + " " + " ".join(["стоји", "својите", "постоји", "Београд"] * 3)
    new = TEXT + " " + " ".join(["стои", "своите", "постои", "Белград"] * 3)
    fail, m = PD.filters(new, {"indra": old, "tesseract": old})
    assert "modernised" in fail and m["modern_j"] >= 3
    assert PD.modern_forms("стоји") == {"стои", "стоии"}


def test_waterfill_and_largest_remainder():
    assert PD.waterfill({"a": 2, "b": 10, "c": 10}, 12) == {"a": 2, "b": 5, "c": 5}
    assert PD.waterfill({"a": 1, "b": 1}, 5) == {"a": 1, "b": 1}
    q = PD.largest_remainder({"a": 5, "b": 3, "c": 2}, 5)
    assert sum(q.values()) == 5 and all(q[k] <= w for k, w in {"a": 5, "b": 3, "c": 2}.items())


def test_label_of():
    assert PD.label_of(["k1", "c80"]) == ("layer", "c80", True)
    assert PD.label_of(["k3", "c90"]) == ("haiku", "c90", True)
    assert PD.label_of(["c80"]) == ("release", "c80", False)


def page(i, sha, kinds=("k3",), pt="text"):
    return {"sha256": sha, "page": i, "series": "republic", "year": 1960, "number": 1, "era": "1960s", "page_class": "abbyy_layer",
            "page_type": pt, "kinds": list(kinds), "ineligible": None}


def test_draw_pages_nests_and_keeps_validation_pdfs_apart():
    rows = [page(p, f"{s:064x}", pt="table" if p % 3 == 0 else "text") for s in range(60) for p in range(1, 7)]
    train, val, _ = PD.draw_pages(rows, sizes=(40, 20, 10), val=6)
    assert len(train) == 40 and sum(r["in3000"] for r in train) == 20 and sum(r["in1000"] for r in train) == 10
    assert all(r["in3000"] for r in train if r["in1000"])
    assert not {r["sha256"] for r in train} & {r["sha256"] for r in val}
    per_pdf = {}
    for r in train:
        per_pdf[r["sha256"]] = per_pdf.get(r["sha256"], 0) + 1
    assert max(per_pdf.values()) <= PD.PER_PDF
    assert PD.candidate({**rows[0], "kinds": ["c70"]}) is None and PD.candidate({**rows[0], "ineligible": "test"}) is None


def test_examples_and_born_digital_quota():
    scan = [{"sha256": f"{i:064x}", "page": 1, "set": "train", "fail": [] if i % 4 else ["dropped"], "text": "т", "label": "haiku",
             "in3000": i < 6, "in1000": i < 3} for i in range(12)]
    pairs = [{"id": f"b{i}", "text": "т"} for i in range(10)]
    taken = PD.take_born_digital(pairs, {"6000": 9, "3000": 4, "1000": 2})
    assert sum("6000" in r["in"] for r in taken) == 3 and sum("3000" in r["in"] for r in taken) == 1
    ex = PD.examples(scan, taken, "6000")
    assert len(ex) == 12 and {e["kind"] for e in ex} == {"scan", "born_digital"}
    assert ex == PD.examples(scan, taken, "6000")             # a fixed order
    assert len(PD.examples(scan, taken, "3000")) == 4 + 1


def test_shrink_caps_the_long_side():
    from PIL import Image
    im = PD.shrink(Image.new("L", (1700, 2400), 255))
    assert max(im.size) == PD.LONG_SIDE and im.size == (1091, 1540)
    assert PD.shrink(Image.new("L", (800, 1000))).size == (800, 1000)
