"""Lines out of Tesseract words, and their crops, on small synthetic pages."""
import numpy as np
import pytest

from mkgazette import lines as L


def word(text, x, y, w=60, h=20, block=1, par=1, line=1, conf=90.0):
    return [text, conf, x, y, w, h, block, par, line]


def text_line(y, n=6, line=1, dy=0.0, x0=100, step=120, h=20):
    """n words of a line at height y; each word dy px lower than the one before (a slope)"""
    return [word(f"слово{k}", x0 + k * step, int(round(y + k * dy)), h=h, line=line) for k in range(n)]


def test_group_words_keeps_tesseract_order_and_drops_blank_words():
    ws = [word("a1", 10, 10, line=2), word(" ", 0, 0, line=3), word("b2", 10, 40, line=1), word("c3", 80, 10, line=2)]
    g = L.group_words(ws)
    assert list(g) == [(1, 1, 2), (1, 1, 1)]
    assert [w[0] for w in g[(1, 1, 2)]] == ["a1", "c3"]


def test_page_skew_level_page_is_zero_and_sloped_page_is_measured():
    level = text_line(100, line=1) + text_line(200, line=2) + text_line(300, line=3)
    assert L.page_skew(level) == 0.0
    sloped = text_line(100, line=1, dy=2.0) + text_line(200, line=2, dy=2.0) + text_line(300, line=3, dy=2.0)
    deg = L.page_skew(sloped)
    assert deg == pytest.approx(np.degrees(np.arctan(2.0 / 120)), abs=0.01)
    # under SKEW_MIN_DEG is taken as level
    slight = text_line(100, line=1, dy=0.5) + text_line(200, line=2, dy=0.5) + text_line(300, line=3, dy=0.5)
    assert L.page_skew(slight) == 0.0


def test_rotate_point_matches_pil_rotate():
    from PIL import Image
    a = np.full((101, 201), 255, np.uint8)
    a[20, 150] = 0
    deg = 10.0
    r = np.asarray(Image.fromarray(a).rotate(deg, resample=Image.NEAREST, fillcolor=255))
    y, x = np.argwhere(r == 0)[0]
    px, py = L.rotate_point(150.5, 20.5, 201, 101, deg)
    assert abs(px - (x + 0.5)) <= 1 and abs(py - (y + 0.5)) <= 1


def test_lines_of_fields():
    ws = [word("Број", 10, 100, w=60, h=20), word("38", 80, 102, w=30, h=18)]
    (ln,) = L.lines_of(ws)
    assert ln["box"] == [10, 100, 110, 120]
    assert ln["text"] == "Број 38" and ln["words"] == 2 and ln["word_height"] == 20
    assert ln["conf"] == 90.0 and ln["level_box"] is None and ln["rows2"] is False


@pytest.mark.parametrize("box,text,words,wh,rows2,want", [
    ([0, 0, 200, 8], "текст", 1, 8, False, "low"),
    ([0, 0, 13, 20], "текст", 1, 20, False, "narrow"),
    ([0, 0, 400, 111], "текст", 1, 111, False, "tall"),
    ([0, 0, 30, 40], "текст", 1, 40, False, "upright"),
    ([0, 0, 200, 20], "-", 1, 20, False, "speck"),
    ([0, 0, 200, 20], "текст", 2, 20, True, "rows2"),
    ([0, 0, 200, 50], "еден два три", 3, 20, False, "ragged"),
    ([0, 0, 200, 20], "еден два три", 3, 20, False, None),
])
def test_line_verdict(box, text, words, wh, rows2, want):
    ln = {"box": box, "level_box": None, "text": text, "words": words, "word_height": wh, "rows2": rows2}
    assert L.line_verdict(ln) == want


def test_rows2_when_two_words_do_not_share_a_row():
    ws = [word("горе", 10, 100), word("долу", 100, 130)]
    assert L.lines_of(ws)[0]["rows2"] is True


def test_wide_gaps_counts_spaces_wider_than_three_word_heights():
    ws = [word("еден", 0, 0, w=50, h=20), word("два", 60, 0, w=50, h=20), word("три", 200, 0, w=50, h=20)]
    assert L.wide_gaps(ws) == 1
    assert L.wide_gaps(ws[:1]) == 0


def test_use_pdf_rule():
    assert L.use_pdf(1) and L.use_pdf(L.PDF_MAX_BYTES)
    assert not L.use_pdf(L.PDF_MAX_BYTES + 1) and not L.use_pdf(0) and not L.use_pdf(None)


def synthetic_page():
    """a 200-dpi render 400 x 300 with two lines of letter-like strokes (3 px ink, 2 px paper)"""
    a = np.full((300, 400), 255, np.uint8)
    for x in range(50, 330, 5):
        a[100:118, x:x + 3] = 0          # line 1; its last word (x 300-330) runs past the box given below
    for x in range(50, 250, 5):
        a[200:218, x:x + 3] = 0          # line 2
    return a


def test_pad_box_reaches_the_white_and_finishes_a_cut_word():
    img = np.asarray(L.enlarge(synthetic_page(), (400, 300)))
    x0, y0, x1, y1 = L.pad_box(img, [75, 150, 450, 177], reach=L.REACH)
    assert y0 < 150 and y1 > 177            # out into the white above and below
    assert x1 >= 495                        # the bar that ran past the box is inside
    assert y1 < 300                         # and the next line is not


def test_cut_page_from_the_enlarged_render():
    page = synthetic_page()
    ws = [word("еден", 50, 100, w=150, h=18), word("два", 205, 100, w=95, h=18, conf=80.0),
          word("три", 50, 200, w=200, h=18, line=2)]
    lines, deg = L.page_lines(ws, (400, 300))
    out = L.cut_page(lines, deg, (400, 300), page, pdf_path=None)
    assert len(out) == 2
    for c, info in out:
        assert c is not None and info["source"] == "render200" and info["note"] == "pdf_over_cap"
        assert info["ncc"] > 0.9 and info["width"] == c.shape[1] and info["height"] == c.shape[0]


def test_cut_page_without_any_image_is_an_error_per_line():
    ws = [word("еден", 50, 100, w=150, h=18)]
    lines, deg = L.page_lines(ws, (400, 300))
    (c, info), = L.cut_page(lines, deg, (400, 300), None, pdf_path=None)
    assert c is None and "error" in info


def test_render_300_is_one_and_a_half_times_the_200_dpi_size(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    pg = doc.new_page(width=144, height=72)            # 2 x 1 inch
    pg.draw_rect(pymupdf.Rect(20, 20, 100, 40), color=(0, 0, 0), fill=(0, 0, 0))
    path = tmp_path / "p.pdf"
    doc.save(str(path))
    a = L.render_300(path, 1)
    assert a.shape == (300, 600) and a.dtype == np.uint8 and a.min() == 0
    b = L.render_300(path, 1, rotation=90)
    assert b.shape == (600, 300)
