import pymupdf
import pytest

from mkgazette import pages as PG


@pytest.mark.parametrize("producer,kind", [
    ("ABBYY FineReader 10", "abbyy"), ("Microsoft® Word 2010", "born_digital"),
    ("Acrobat Distiller 6.0 (Windows)", "born_digital"), ("Aspose.Words for .NET", "born_digital"),
    ("DocuCom PDF Driver 5.56", "other"), (None, "other"), ("", "other")])
def test_producer_kind(producer, kind):
    assert PG.producer_kind(producer) == kind


@pytest.mark.parametrize("letters,images,raster,kind,giant,cls", [
    (10, 0, [], "born_digital", False, "blank"),
    (10, 1, [], "born_digital", False, "image_only_bd"),
    (10, 1, [], "born_digital", True, "image_only_scanned"),
    (10, 1, [], "abbyy", False, "image_only_scanned"),
    (500, 1, [[0, 100, 300, 400]], "abbyy", False, "layer_raster"),
    (500, 1, [], "abbyy", False, "abbyy_layer"),
    (500, 0, [], "born_digital", False, "bd_layer"),
    (500, 0, [], "other", False, "other_layer")])
def test_page_class(letters, images, raster, kind, giant, cls):
    assert PG.page_class(letters, images, raster, kind, giant) == cls


def test_path_and_stratum():
    assert [PG.path_of(c) for c in ("bd_layer", "blank", "abbyy_layer", "image_only_bd")] == ["layer", "blank", "read", "read"]
    assert PG.stratum("layer", 1950) == "born_digital"
    assert PG.stratum("blank", 2010) == "blank"
    assert [PG.stratum("read", y) for y in (2002, 2001, 1990, 1989)] == ["modern_image", "old_1990_2001", "old_1990_2001",
                                                                         "old_1945_1989"]


def test_issue_rows(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    for k in range(10):
        page.insert_text((60, 100 + 14 * k), f"a line of typed text number {k}", fontsize=10)
    doc.new_page()
    doc.set_metadata({"producer": "Microsoft® Word 2010"})
    pdf = tmp_path / "x.pdf"
    doc.save(pdf)
    sha = "ab" * 32
    issue = {"issue": "rm-2010-001", "series": "rm", "year": "2010", "number": "1", "sha256": sha}
    rows = PG.issue_rows(issue, pdf, {"half": "dev", "held_out": None})
    assert [r["page_class"] for r in rows] == ["bd_layer", "blank"]
    assert [r["path"] for r in rows] == ["layer", "blank"]
    assert rows[0]["pid"] == "abababababab-0001" and rows[0]["stratum"] == "born_digital"
    assert set(rows[0]) == set(PG.COLUMNS) and rows[1]["half"] == "dev" and rows[1]["held_out"] is None
