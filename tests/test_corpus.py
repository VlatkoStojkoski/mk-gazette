from mkgazette import corpus


def test_word_rows():
    w = [{"text": "Член", "conf": 91.5, "box": [10, 20, 30, 12], "block": 1, "par": 1, "line": 1}]
    assert corpus.word_rows(w) == [["Член", 91.5, 10, 20, 30, 12, 1, 1, 1]]
    assert corpus.word_rows(None) == []


def test_tesseract_lines_order():
    words = [{"text": t, "block": b, "par": 1, "line": l} for t, b, l in [("a", 1, 1), ("b", 1, 1), ("c", 1, 2), ("d", 2, 1)]]
    lines = corpus._tesseract_lines(words)
    assert [idx for _, idx in lines] == [[0, 1], [2], [3]]


def test_cut_text_keeps_whole_page_outside_ads():
    text, cut = corpus._cut_text("fem-1945-001", 1, "Член 1\nОГЛАСЕН ДЕЛ\nоглас")
    assert not cut and text.endswith("оглас")
