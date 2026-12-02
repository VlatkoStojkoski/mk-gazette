"""The advertisements part (Огласен дел): where it is, so that no derived text carries it.

Why
  Many issues end, and some issues are interrupted, by an advertisements part: court notices, bankruptcy and notary
  notices, company registrations, lists of lost personal documents. Unlike the acts, these name private persons. The
  PDFs are published as the publisher issued them, but every table derived from them (readings, lines, graded text,
  search) leaves the advertisements part out.

Where the parts are
  data/structure/parts.csv gives every issue's pages as consecutive parts: `main` (the acts), `ads`, and a few others
  (`contents_closing`, `colophon`, `treaty`, `treaty_supplement`, `eu_declaration`, `continuation`, `annex_roman`).
  The parts tile every issue exactly. They were found by an earlier structural pass that read each issue's front
  matter, headings and item numbers; that pass is not part of this repository, so the boundaries are shipped as data.
  An issue can have more than one ads part, and acts can follow an ads part (708 issues do).

The heading page
  Before 2004 the page that carries the heading "ОГЛАСЕН ДЕЛ" belongs to `main`: the last acts end on it and the notices
  begin under the heading. On the page just before an ads part, cut_at_heading() finds that heading and every line from
  it on is left out. If the heading is not found there, the page is kept whole.

Deterministic: yes.
"""
import csv
import re
from functools import lru_cache
from pathlib import Path

from rapidfuzz.distance import Levenshtein

PARTS = Path(__file__).resolve().parents[2] / "data" / "structure" / "parts.csv"

# Cyrillic letters and the Latin letters an OCR engine confuses them with, folded to Cyrillic.
_LATIN_LOOKALIKE = str.maketrans("ABCEHKMOPTXYaceopxyI", "АВСЕНКМОРТХУасеорхуІ")
_HEADINGS = ("огласендел", "огласи", "малиогласи", "судскиогласи")


@lru_cache(maxsize=1)
def _parts():
    by_issue = {}
    with PARTS.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by_issue.setdefault(r["issue"], []).append((r["part"], int(r["first_page"]), int(r["last_page"])))
    return by_issue


def parts(issue):
    """[(part, first_page, last_page), ...] of an issue, in page order."""
    return _parts().get(issue, [])


def ads_pages(issue):
    """The pages of an issue inside an ads part."""
    return {p for part, a, b in parts(issue) if part == "ads" for p in range(a, b + 1)}


def heading_pages(issue):
    """The pages just before an ads part (where its heading may stand under the last acts)."""
    return {a - 1 for part, a, b in parts(issue) if part == "ads" and a > 1}


def _squash(line):
    letters = re.sub(r"[^A-Za-zА-Яа-яЀ-ӿ]", "", line.translate(_LATIN_LOOKALIKE))
    return letters.lower()


def is_heading(line, next_line=""):
    """True when a line reads as the heading of the advertisements part, allowing the OCR garblings met in the
    corpus ('О г л а с е н  д е л', 'Опасен дел', 'Огласен' and 'дел' on two lines)."""
    if not line or len(line.strip()) > 28:
        return False
    s = _squash(line)
    if len(s) < 4:
        return False
    if len(s) >= 8 and Levenshtein.distance(s, "огласендел") <= 3:
        return True
    if s in _HEADINGS:
        return True
    if len(s) <= 9 and Levenshtein.distance(s, "огласен") <= 2:
        return _squash(next_line) in ("дел", "дал", "де", "д")
    return False


def cut_at_heading(lines):
    """Index of the first line that is the advertisements heading, or None. `lines`: the page's lines in reading order."""
    for i, line in enumerate(lines):
        if is_heading(line, lines[i + 1] if i + 1 < len(lines) else ""):
            return i
    return None


def keep_lines(issue, page, lines):
    """How many of a page's lines (from the top) derived text may keep: 0 inside an ads part, all lines elsewhere, and on
    the page before an ads part the lines above its heading."""
    if page in ads_pages(issue):
        return 0
    if page in heading_pages(issue):
        cut = cut_at_heading(lines)
        return len(lines) if cut is None else cut
    return len(lines)


# Phrases that appear in notices and almost never in acts. Used only to check derived text for leaks.
LEAK_PATTERNS = [
    re.compile(r"се\s+огласува(ат)?\s+за\s+неважн|се\s+огласува(ат)?\s+за\s+неважечк", re.I),
    re.compile(r"промени\s+на\s+имиња", re.I),
    re.compile(r"неважечк[аио]\s+(лична\s+карта|пасош|возачка)", re.I),
    re.compile(r"\bизгубен[аио]?\b.{0,40}\b(лична\s+карта|пасош|возачка|сведителство|индекс)", re.I),
]


def leaks(text):
    """The notice phrases found in a text: a check that the advertisements part stayed out."""
    return [m.group(0) for rx in LEAK_PATTERNS for m in rx.finditer(text)]
