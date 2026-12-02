"""The manifest: one row per listed issue, from the publisher's lists and the PDFs they point to.

Inputs
  data/source/GetIssuesByYear-<year>.json    the publisher's lists (see data/source/README.md)
  data/manifest/corrections.csv              listings whose PDF is not the issue the list says (read off the masthead)
  data/manifest/split.csv                    each PDF's half (dev | test) and held_out group (see data/manifest/README.md)
  a folder of PDFs named <FileName>.pdf      only for `build`: hashes, sizes and page counts are measured from it
Output
  data/manifest/issues.csv

Each listing becomes a row. A row's `status` is one of
  ok           the PDF is the listed issue
  duplicate    the same PDF is also listed under another row, which is the issue (column `same_as`)
  not_free     the PDF is another issue (column `same_as`); the listed issue itself is not in the free collection
  missing      the PDF address answered 404 on 2026-10-30
"""
import csv
import hashlib
import json
from pathlib import Path

from .series import BY_TITLE, issue_id

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "source"
MANIFEST = ROOT / "data" / "manifest"
COLUMNS = ["issue", "series", "year", "number", "month", "status", "same_as", "file_name", "url",
           "sha256", "bytes", "pages", "half", "held_out", "hf_path", "note"]
MONTHS = ["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER", "OCTOBER",
          "NOVEMBER", "DECEMBER"]


def listings():
    """Every issue the publisher lists, in its own order, with a provisional id."""
    rows = []
    for f in sorted(SOURCE.glob("GetIssuesByYear-*.json")):
        year = int(f.stem.rsplit("-", 1)[1])
        for month in json.loads(f.read_text(encoding="utf-8")):
            for it in month["Issues"]:
                s = BY_TITLE[it["Title"].strip()]
                rows.append({"series": s.code, "year": year, "number": int(it["IssueNumber"]),
                             "month": MONTHS.index(month["MonthName"]) + 1, "file_name": it["FileName"],
                             "url": f"https://slvesnik.com.mk/Issues/{it['FileName']}.pdf"})
    return rows


def read_corrections():
    """file_name -> (issue id it really is, status, note). Written by hand from the mastheads; see the file."""
    out = {}
    p = MANIFEST / "corrections.csv"
    if p.exists():
        with p.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                out[r["file_name"]] = r
    return out


def read_split():
    """sha256 -> (half, held_out)."""
    with (MANIFEST / "split.csv").open(encoding="utf-8") as fh:
        return {r["sha256"]: (r["half"], r["held_out"]) for r in csv.DictReader(fh)}


def page_count(path: Path) -> int:
    import pypdfium2
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        return len(pdf)
    finally:
        pdf.close()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(pdf_dir: Path, out: Path = MANIFEST / "issues.csv"):
    """Measure every listed PDF in pdf_dir and write the manifest."""
    rows = listings()
    fixes = read_corrections()
    measured = {}
    for r in rows:
        p = pdf_dir / f"{r['file_name']}.pdf"
        if p.exists():
            measured[r["file_name"]] = (sha256_file(p), p.stat().st_size, page_count(p))
    first_by_hash = {}
    for r in rows:
        r["issue"] = issue_id(r["series"], r["year"], r["number"])
        fix = fixes.get(r["file_name"])
        if fix:
            r["issue"] = fix["issue"]
        m = measured.get(r["file_name"])
        r["status"], r["same_as"], r["sha256"], r["bytes"], r["pages"] = "ok", "", "", "", ""
        r["note"] = fix["note"] if fix else ""
        if m is None:
            r["status"] = "missing"
            r["note"] = r["note"] or "The PDF address answered 404 on 2026-10-30."
            continue
        r["sha256"], r["bytes"], r["pages"] = m
        if fix and fix["status"] in ("not_free", "duplicate"):
            r["status"], r["same_as"] = fix["status"], fix["same_as"]
        elif m[0] in first_by_hash:
            r["status"], r["same_as"] = "duplicate", first_by_hash[m[0]]
        else:
            first_by_hash[m[0]] = r["issue"]
    split = read_split()
    for r in rows:
        r["hf_path"] = f"pdf/{r['series']}/{r['year']}/{r['issue']}.pdf" if r["status"] == "ok" else ""
        r["half"], r["held_out"] = split.get(r["sha256"], ("", "")) if r["status"] == "ok" else ("", "")
    ids = [r["issue"] for r in rows if r["status"] == "ok"]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"two PDFs claim the same issue id: {sorted(dup)[:10]}; add corrections")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def load(path: Path = MANIFEST / "issues.csv"):
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def issues(path: Path = MANIFEST / "issues.csv"):
    """The distinct issues that have a PDF (status ok)."""
    return [r for r in load(path) if r["status"] == "ok"]
