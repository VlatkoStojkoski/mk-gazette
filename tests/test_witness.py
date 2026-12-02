import shutil
import subprocess

import pytest

from mkgazette import witness

HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"
TSV = "\n".join([
    HEADER,
    "1\t1\t0\t0\t0\t0\t0\t0\t1653\t2339\t-1\t",
    "5\t1\t1\t1\t1\t1\t100\t200\t80\t40\t96.439949\tЗакон",
    "5\t1\t1\t1\t1\t2\t190\t200\t60\t40\t91.25\tза",
    "5\t1\t1\t1\t1\t3\t260\t200\t10\t40\t95.0\t ",
    "5\t1\t1\t1\t2\t1\t100\t260\t90\t40\t88.06\tвработување",
    "5\t1\t2\t1\t1\t1\t100\t400\t40\t40\t70.0\t3.",
    "",
])


def test_tsv_words():
    w = witness.tsv_words(TSV)
    assert [x["text"] for x in w] == ["Закон", "за", "вработување", "3."]
    assert w[0] == {"text": "Закон", "conf": 96.439949, "box": [100, 200, 80, 40], "block": 1, "par": 1, "line": 1}
    assert witness.tsv_words(TSV, conf_digits=1)[0]["conf"] == 96.4


def test_text_of():
    assert witness.text_of(witness.tsv_words(TSV)) == "Закон за\nвработување\n3."
    assert witness.text_of([]) == ""


@pytest.mark.parametrize("year,model", [
    (1945, "mkd_ft_1945_1959"), (1959, "mkd_ft_1945_1959"), (1960, "mkd_ft_1960_1969"), (1974, "mkd_ft_1960_1969"),
    (1975, "mkd_ft_1980_1990"), (1990, "mkd_ft_1980_1990"), (1991, "mkd_ft_1991_2001"), (2001, "mkd_ft_1991_2001"),
    (2002, None), (2025, None),
])
def test_tess_ft_model(year, model):
    assert witness.tess_ft_model(year) == model


def test_tess_ft_skips_new_pages(tmp_path):
    assert witness.tess_ft(tmp_path / "none.png", 2010, tmp_path) is None


def test_lang_300():
    assert witness.lang_300(2001) == "mkd" and witness.lang_300(2002) == "mkd+sqi"


def test_latin_share_and_earlier_rule():
    assert witness.latin_share("") == 0.0
    assert witness.latin_share("abc") == 1.0
    assert witness.latin_share("Закон ab") == pytest.approx(2 / 7)
    assert witness.earlier_reading_applies("image_only_scanned", False, "Закон", True)
    assert not witness.earlier_reading_applies("image_only_scanned", False, "Закон", False)
    assert not witness.earlier_reading_applies("image_only_scanned", True, "Закон", True)
    assert not witness.earlier_reading_applies("abbyy_layer", False, "Закон", True)
    assert not witness.earlier_reading_applies("image_only_bd", False, "Ligji per", True)


def _has_mkd():
    if shutil.which("tesseract") is None:
        return False
    out = subprocess.run(["tesseract", "--list-langs"], check=False, capture_output=True, text=True).stdout
    return "mkd" in out.split()


@pytest.mark.skipif(not _has_mkd(), reason="tesseract with the mkd model is not installed")
def test_tesseract_reads_and_repeats(tmp_path):
    from PIL import Image, ImageDraw
    im = Image.new("L", (900, 200), 255)
    d = ImageDraw.Draw(im)
    for dx in range(0, 600, 60):                     # thick bars: something to read, no font needed
        d.rectangle([60 + dx, 60, 90 + dx, 140], fill=0)
    f = tmp_path / "p.png"
    im.save(f)
    a = witness.tesseract(f)
    b = witness.tesseract(f)
    assert a["model"] == "mkd" and not a["timed_out"]
    assert a["words"] == b["words"]


def test_pass_300_follows_page_settings(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(witness, "file_sha256", lambda p: "ab" * 32)

    def fake_render(pdf, page, png):
        png.write_bytes(b"x")
        return {"osd": {"applied": False}}
    monkeypatch.setattr(witness, "render_300", fake_render)
    monkeypatch.setattr(witness, "indra", lambda pngs: {p.stem: "Закон" for p in pngs})
    monkeypatch.setattr(witness, "tesseract_300", lambda png, lang: calls.append(("pymupdf", lang)) or {})
    monkeypatch.setattr(witness, "tesseract_300_pdftoppm", lambda pdf, page: calls.append(("pdftoppm", page)) or {})
    out = witness.pass_300("x.pdf", [1, 2], tmp_path, {1: {"render": "pymupdf", "lang": "mkd+sqi"},
                                                         2: {"render": "pdftoppm", "lang": "mkd"}})
    assert calls == [("pymupdf", "mkd+sqi"), ("pdftoppm", 2)]
    assert out[1]["indra"] == "Закон" and not list(tmp_path.glob("*.png"))
