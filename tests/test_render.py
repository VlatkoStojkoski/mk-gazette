import hashlib
import io
import shutil

import pytest

from mkgazette import render

pymupdf = pytest.importorskip("pymupdf")
needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract is not installed")


def make_pdf(path, black=False):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    if black:
        page.draw_rect(page.rect, color=(0, 0, 0), fill=(0, 0, 0))
    else:
        for i in range(12):
            page.insert_text((72, 100 + 40 * i), "The quick brown fox jumps over the lazy dog.", fontsize=18)
    doc.save(path)
    doc.close()
    return path


def test_page_id():
    assert render.page_id("ab" * 32, 7) == "abababababab-0007"


@pytest.mark.parametrize("rotate,conf,want", [
    (0, 50.0, 0), (90, 1.99, 0), (90, 2.0, 90), (270, 3.5, 270),
    (180, 7.99, 0), (180, 8.0, 180), (None, None, 0), (90, None, 0),
])
def test_upright_turn(rotate, conf, want):
    assert render.upright_turn(rotate, conf) == want


@pytest.mark.parametrize("mean,std,bad", [(5, 40, True), (120, 1.5, True), (253, 2.5, True), (253, 3.5, False),
                                          (240, 50, False)])
def test_looks_bad(mean, std, bad):
    assert render.looks_bad(mean, std) is bad


def test_turn_grows_canvas():
    from PIL import Image
    im = Image.new("L", (30, 10), 255)
    assert render.turn(im, 90).size == (10, 30)
    assert render.turn(im, 0) is im


def test_render_given_rotation_is_repeatable(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf")
    png1, info1 = render.render_page(pdf, 1, rotation=0)
    png2, _ = render.render_page(pdf, 1, rotation=0)
    assert png1 == png2
    assert info1["size"] == [1653, 2339]
    assert info1["png_sha256"] == hashlib.sha256(png1).hexdigest()
    assert info1["pid"] == render.page_id(render.file_sha256(pdf), 1)
    assert info1["osd"] is None and not info1["check"]["bad"]
    _, info3 = render.render_page(pdf, 1, rotation=90)
    assert info3["size"] == [2339, 1653]


def test_black_page_is_retried(tmp_path):
    pdf = make_pdf(tmp_path / "b.pdf", black=True)
    png, info = render.render_page(pdf, 1, rotation=0)
    check = info["check"]
    assert check["bad"] and [t["how"] for t in check["rerender"]] == ["rgb_noalpha_200", "rgb_noalpha_300"]
    assert check["used"] == "original" and hashlib.sha256(png).hexdigest() == check["first_sha256"]


def test_png_is_grey(tmp_path):
    from PIL import Image
    png, _ = render.render_page(make_pdf(tmp_path / "c.pdf"), 1, rotation=0)
    assert Image.open(io.BytesIO(png)).mode == "L"


@needs_tesseract
def test_osd_decides_when_no_rotation_given(tmp_path):
    _, info = render.render_page(make_pdf(tmp_path / "d.pdf"), 1)
    assert set(info["osd"]) == {"rotate", "conf"}
    assert info["rotation"] == render.upright_turn(info["osd"]["rotate"], info["osd"]["conf"])
