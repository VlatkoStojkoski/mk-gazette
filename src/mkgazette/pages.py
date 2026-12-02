"""The page table: one row per page of every issue, with the page's class and the path its text takes.

Inputs
  a manifest row of the issue (`issue`, `series`, `year`, `number`, `sha256`; see manifest.py)
  the issue's PDF
  the issue's split: `half` ("dev" | "test") and `held_out` (None, "decade" or "producer"), read from the per-issue split
  table; they are never computed here
Output, per page
  sha256, page        the PDF's SHA-256 and the 1-based page number
  pid                 f"{sha256[:12]}-{page:04d}"
  issue, series, year, number   from the manifest row
  page_class          one of seven, from the page's text layer (pdftext.read_page) and the PDF's producer:
                        blank               under 100 letters and no image
                        image_only_bd       under 100 letters, a born-digital producer (Word, Aspose, Distiller), 500 pages or fewer
                        image_only_scanned  under 100 letters, any other case
                        layer_raster        a text layer and an embedded image of 2.5% of the page or more
                        abbyy_layer         a text layer, ABBYY producer
                        bd_layer            a text layer, born-digital producer
                        other_layer         a text layer, any other producer
  path                "layer" (bd_layer: the typed layer is the text), "blank", or "read" (every other page is read
                      from its image)
  stratum             born_digital, blank, modern_image (2002 on), old_1990_2001, old_1945_1989
  half, held_out      the issue's split

Deterministic: yes (letters, images and raster boxes are PyMuPDF's; PyMuPDF 2.0 and 2.1 give the same classes).
"""
from . import pdftext

BORN_DIGITAL_PRODUCERS = ("Word", "Aspose", "Distiller")
GIANT = 500          # pages: a PDF this long is a bound volume of scans, whatever its producer says
COLUMNS = ["sha256", "page", "pid", "issue", "series", "year", "number", "page_class", "path", "stratum", "half", "held_out"]


def pid_of(sha256, page):
    return f"{sha256[:12]}-{page:04d}"


def producer_kind(producer):
    """'abbyy', 'born_digital' or 'other' from the PDF's producer string."""
    p = producer or ""
    if p.startswith("ABBYY"):
        return "abbyy"
    if any(k in p for k in BORN_DIGITAL_PRODUCERS):
        return "born_digital"
    return "other"


def page_class(letters, images, raster, kind, giant):
    """The class of a page from its letter count, image count and raster boxes, the producer kind and whether the PDF is
    over GIANT pages."""
    if letters < 100:
        if images == 0:
            return "blank"
        if kind == "born_digital" and not giant:
            return "image_only_bd"
        return "image_only_scanned"
    if raster:
        return "layer_raster"
    return {"abbyy": "abbyy_layer", "born_digital": "bd_layer"}.get(kind, "other_layer")


def path_of(cls):
    return "layer" if cls == "bd_layer" else "blank" if cls == "blank" else "read"


def stratum(path, year):
    if path == "layer":
        return "born_digital"
    if path == "blank":
        return "blank"
    return "modern_image" if year >= 2002 else "old_1990_2001" if year >= 1990 else "old_1945_1989"


def rows_of(issue, records, producer, split):
    """The page table's rows of one issue from its page records (pdftext.read_page or read_pdf)."""
    kind, giant = producer_kind(producer), len(records) > GIANT
    year = int(issue["year"])
    out = []
    for r in records:
        cls = page_class(r.get("letters", 0), r.get("images", 0), r.get("raster") or [], kind, giant)
        path = path_of(cls)
        out.append({"sha256": issue["sha256"], "page": r["n"], "pid": pid_of(issue["sha256"], r["n"]), "issue": issue["issue"],
                    "series": issue["series"], "year": year, "number": int(issue["number"]), "page_class": cls, "path": path,
                    "stratum": stratum(path, year), "half": split["half"], "held_out": split.get("held_out") or None})
    return out


def issue_rows(issue, pdf_path, split):
    """Read the issue's PDF and return its page table rows."""
    import pymupdf
    with pymupdf.open(str(pdf_path)) as doc:
        records, _ = pdftext.read_document(doc)
        return rows_of(issue, records, (doc.metadata or {}).get("producer"), split)
