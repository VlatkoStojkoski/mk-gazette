"""Whole-page readers against the truth lines: each truth line of a benchmark page is looked for in a reader's reading of that page.

What it measures
  A page reader (an OCR engine, a vision model, the PDF's own text layer) gives one text per page. Every truth line on the page is
  found in that text and compared with the span found:
    cer_located   character edits / truth characters, over the lines found (located)
    cer_all       the same over all lines, a line not found counting as all its characters wrong
    wer           word edits (white-space words of the truth line against those of the span) / truth words, located lines
    digit_err     share of truth words holding a digit that the word alignment does not match exactly, located lines
    special_err   the same for truth words holding ѓ ќ ѕ џ љ њ (either case)
    dropped       lines not found / lines
  Lines whose truth holds ⍰ (an unreadable character) are left out and counted; undecided lines are not truth and are left out.
  Every figure is given twice: with the lines holding a held-out token counted against the readers (the headline) and left out.

How a truth line is found (fixed before any score was read)
  1. Both sides are put in the comparison form (compare.compare_form: fold(), cell separators out, superscript and subscript digits
     as digits, leader dots as three dots). From the READING only, page markup a line keying does not have is removed first: HTML
     and OTSL tags and entities, reader tags and grounding boxes, `**` and single-asterisk emphasis, heading marks at a line start,
     and the rule rows of pipe tables.
  2. The reading's lines are joined with one space, so a truth line may run over a line break of the reading, and the truth line is
     matched as an approximate substring: the span of the reading with the least edit distance to it (Sellers; unit costs).
  3. Words broken at a line end, both ways: a truth line ending in letter + hyphen is also tried without the hyphen (a reader told
     to join such words joins them), and the reading is also tried with its line-end hyphens joined (letter + `-` at a line end
     before a lower-case letter). The best of the tries counts; on a tie the plain forms.
  4. A line is LOCATED when that distance is at most LOCATE_T (0.35) of the truth line's length; else it is DROPPED.
  A [NO TEXT] line (a rule, a picture) is scored apart on whole pages: when the truth lines just before and after it (reading order
  +-1) are both located, in order, the reading's text between them is what the reader put there, and counts as invented when it
  holds INVENT_MIN or more letters or digits. Elsewhere it cannot be told.

Intervals: 95% percentile bootstrap over PAGES (BOOT resamples, seed fixed) on the ratio of sums. A whole page carries 100 or more
truth lines and a `random` page one, so a group is dominated by its few whole pages and its interval is wide.

Inputs
  pages      bench pages.jsonl rows (pages.py)
  truth      the truth set by line id (bench.load_truth)
  readings   per reader, one row per page: {pid, outcome (ok | cut | refused | empty | error), text, passed (the page validators'
             verdict, or null), fired (the validators that fired), refused}
Outputs
  score_reader() -> one row per page: pid, answered, refused, passed, fired, lines [one per truth line: id, set, order, n, dist,
  located, start, end, form, dehyph, tokens, digit_tokens, special_tokens, word_dist, digit_wrong, special_wrong | no_text,
  measurable, invented, gap], sums
  tables() -> one row per reader x subset (all | reference) x set (all | page | random) x half (dev | test | both) x group
  (pooled | era | stratum): pages, no_answer, lines, unreadable_lines, undecided_lines, validator_fail, refused, fired, no_text, and
  per metric {v, lo, hi, num, den}
Deterministic.
"""
import html
import re
from collections import Counter, defaultdict

import numpy as np

from ..compare import compare_form
from . import BOOT, BOOT_SEED, ERAS

LOCATE_T = 0.35
INVENT_MIN = 2
SPECIAL = set("ѓќѕџљњЃЌЅЏЉЊ")
METRICS = ["cer_located", "cer_all", "wer", "digit_err", "special_err", "dropped"]
RATIOS = {"cer_located": ("loc_err", "loc_chars"), "cer_all": ("all_err", "chars"), "wer": ("word_err", "tokens"),
          "digit_err": ("digit_wrong", "digit_tokens"), "special_err": ("special_wrong", "special_tokens"), "dropped": ("dropped", "lines")}
ANSWERED = ("ok", "cut", "refused", "empty")

TAGS = re.compile(r"<\|[^|>]{0,40}\|>|</?(?:t[dhr]|table|thead|tbody|tfoot|caption|colgroup|col|div|span|p|b|i|u|em|strong|sup|sub|br|hr|img|"
                  r"page|fcel|ecel|lcel|ucel|xcel|nl|otsl|ched|rhed|srow|figure|section|header|footer|li|ul|ol|h\d)\b[^>]{0,200}>", re.I)
DET = re.compile(r"<\|det\|>.*?<\|/det\|>|\[\[\s*\d+(?:\s*,\s*\d+){3}\s*\]\]", re.S)      # reader tags, grounding boxes
RULE_ROW = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")
HYPH_END = re.compile(r"[^\W\d_]-$")
ITALIC = re.compile(r"(?<![\w*])\*(?=[^\s*])([^*\n]*?[^\s*])\*(?![\w*])")
LINE_BREAKS = re.compile(r"[\n  \u0085\x0b\x0c]")


# ---------------------------------------------------------------------------------------------------- forms
def strip_markup(line):
    """page markup out of a reading's text (tags, entities, emphasis)"""
    t = DET.sub(" ", line)
    t = TAGS.sub(" ", t)
    return ITALIC.sub(r"\1", html.unescape(t).replace("**", ""))


def reading_lines(text):
    """a page reading -> its lines in the comparison form, page markup removed, empty lines dropped"""
    out = []
    for line in LINE_BREAKS.split(strip_markup(text or "")):
        line = " ".join(line.split())               # first: an answer can hold a run of hundreds of thousands of spaces
        if not line or RULE_ROW.match(line):
            continue
        line = compare_form(HEADING.sub("", line))
        if line:
            out.append(line)
    return out


def join_hyphens(lines):
    """reading lines -> the same joined by spaces, with a word broken at a line end joined (None when there is none)"""
    parts, joined = [], False
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if HYPH_END.search(line) and nxt[:1].isalpha() and nxt[:1].islower():
            parts.append(line[:-1])
            joined = True
        else:
            parts.append(line + " ")
    return "".join(parts).strip() if joined else None


def reading_forms(text):
    """-> (plain, joined): the lines joined by a space; and the same with line-end hyphens joined (None when there is none)"""
    ls = reading_lines(text)
    return " ".join(ls), join_hyphens(ls)


def gold_forms(text):
    """-> [the truth line, and without its line-end hyphen when it ends in letter + hyphen]"""
    g = compare_form(text)
    return [g, g[:-1]] if len(g) > 2 and HYPH_END.search(g) else [g]


# ---------------------------------------------------------------------------------------------------- locating
def codes(s):
    return np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32)


def _last_row(pat, txt, anchored=False):
    """Sellers: D[len(pat)][j] for j = 0..len(txt): the least edit distance of pat to a span of txt ending at j (a span starting at
    0 when anchored)"""
    n = len(txt)
    ar = np.arange(n + 1, dtype=np.int32)
    prev = ar.copy() if anchored else np.zeros(n + 1, dtype=np.int32)
    for i, ch in enumerate(pat, 1):
        cur = np.empty(n + 1, dtype=np.int32)
        cur[0] = i
        np.minimum(prev[:-1] + (txt != ch), prev[1:] + 1, out=cur[1:])
        prev = np.minimum.accumulate(cur - ar) + ar
    return prev


def locate(pat, hay, hay_codes=None):
    """the span of `hay` nearest to `pat` in edit distance -> (distance, start, end). An empty hay gives (len(pat), 0, 0)."""
    m = len(pat)
    if not hay or not m:
        return m, 0, 0
    k = hay.find(pat)
    if k >= 0:
        return 0, k, k + m
    txt = hay_codes if hay_codes is not None else codes(hay)
    p = codes(pat)
    row = _last_row(p, txt)
    end = int(np.argmin(row))
    d = int(row[end])
    if d >= m:                                   # nothing nearer than deleting the whole line
        return m, 0, 0
    lo = max(0, end - m - d)
    back = _last_row(p[::-1], txt[lo:end][::-1], anchored=True)
    cand = np.flatnonzero(back == d)
    length = int(cand[np.argmin(np.abs(cand - m))]) if len(cand) else min(m, end - lo)
    return d, end - length, end


def align_words(a, b):
    """word edit distance of word lists a (truth) and b, and for each truth word whether it is matched exactly (among the
    alignments of least distance, the one that matches the most truth words exactly)"""
    n, m = len(a), len(b)
    D = [[(0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = (i, 0)
    for j in range(1, m + 1):
        D[0][j] = (j, 0)

    def steps(i, j):
        eq = a[i - 1] == b[j - 1]
        d, u, l = D[i - 1][j - 1], D[i - 1][j], D[i][j - 1]
        return ((d[0] + (not eq), d[1] - eq), "m" if eq else "s"), ((u[0] + 1, u[1]), "d"), ((l[0] + 1, l[1]), "i")

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(s[0] for s in steps(i, j))
    ok = [False] * n
    i, j = n, m
    while i > 0 and j > 0:
        op = next(o for c, o in steps(i, j) if c == D[i][j])
        if op in "ms":
            ok[i - 1] = op == "m"
            i, j = i - 1, j - 1
        elif op == "d":
            i -= 1
        else:
            j -= 1
    return D[n][m][0], ok


def score_line(gold_text, forms, form_codes=None):
    """one truth line against a reading's forms (reading_forms) -> its counts. `form_codes`: the forms' code arrays (a cache)."""
    gs = gold_forms(gold_text)
    best = None
    for fi, hay in enumerate(forms):
        if hay is None:
            continue
        for gi, g in enumerate(gs):
            d, s, e = locate(g, hay, form_codes[fi] if form_codes else None)
            key = (d / max(1, len(g)), fi, gi)
            if best is None or key < best[0]:
                best = (key, d, s, e, fi, gi)
        if best[1] == 0:
            break
    if best is None:                              # no reading text at all
        best = ((1.0, 0, 0), len(gs[0]), 0, 0, 0, 0)
    _, d, s, e, fi, gi = best
    g = gs[gi]
    located = len(g) > 0 and d <= LOCATE_T * len(g)
    out = {"n": len(g), "dist": d, "located": located, "start": s, "end": e, "form": fi, "dehyph": gi}
    gt = g.split()
    out["tokens"] = len(gt)
    out["digit_tokens"] = sum(1 for t in gt if any(c.isdigit() for c in t))
    out["special_tokens"] = sum(1 for t in gt if SPECIAL & set(t))
    if located:
        span = (forms[fi] or "")[s:e]
        wd, ok = align_words(gt, span.split())
        out.update(word_dist=wd, digit_wrong=sum(1 for t, k in zip(gt, ok) if not k and any(c.isdigit() for c in t)),
                   special_wrong=sum(1 for t, k in zip(gt, ok) if not k and SPECIAL & set(t)), span=span)
    return out


def score_page(reading_text, gold_lines):
    """gold_lines: [{id, text, set, order, no_text, unreadable}] of one page, in reading order -> the page's line rows"""
    forms = reading_forms(reading_text)
    form_codes = [codes(f) if f else None for f in forms]
    rows = {}
    for g in gold_lines:
        if g.get("no_text"):
            continue
        r = score_line(g["text"], forms, form_codes)
        r.update(id=g["id"], set=g["set"], order=g.get("order"), unreadable=bool(g.get("unreadable")))
        rows[g["id"]] = r
    by_order = {r["order"]: r for r in rows.values() if r["set"] == "page" and r["order"] is not None}
    for g in gold_lines:
        if not g.get("no_text"):
            continue
        r = {"id": g["id"], "set": g["set"], "order": g.get("order"), "no_text": True, "measurable": False, "invented": None, "gap": None}
        a, b = by_order.get((g.get("order") or 0) - 1), by_order.get((g.get("order") or 0) + 1)
        if g["set"] == "page" and g.get("order") is not None and a and b and a["located"] and b["located"] and a["form"] == b["form"] \
                and b["start"] >= a["end"]:
            gap = (forms[a["form"]] or "")[a["end"]:b["start"]]
            k = sum(1 for c in gap if c.isalnum())
            r.update(measurable=True, invented=k >= INVENT_MIN, gap=gap[:200], gap_alnum=k)
        rows[g["id"]] = r
    return [rows[g["id"]] for g in gold_lines]


# ---------------------------------------------------------------------------------------------------- sums and intervals
def page_sums(lines):
    """the counts of one page's scored lines that the tables add up"""
    s = Counter()
    for r in lines:
        if r.get("no_text"):
            s["nt_lines"] += 1
            s["nt_measurable"] += bool(r["measurable"])
            s["nt_invented"] += bool(r.get("invented"))
            continue
        if r.get("unreadable"):
            s["unreadable_lines"] += 1
            continue
        s["lines"] += 1
        s["chars"] += r["n"]
        if r["located"]:
            s["loc_lines"] += 1
            s["loc_chars"] += r["n"]
            s["loc_err"] += r["dist"]
            s["all_err"] += r["dist"]
            s["tokens"] += r["tokens"]
            s["word_err"] += r["word_dist"]
            s["digit_tokens"] += r["digit_tokens"]
            s["digit_wrong"] += r["digit_wrong"]
            s["special_tokens"] += r["special_tokens"]
            s["special_wrong"] += r["special_wrong"]
        else:
            s["dropped"] += 1
            s["all_err"] += r["n"]
    return dict(s)


def ratios(pages, boot=BOOT, seed=BOOT_SEED):
    """pages: [page_sums] -> {metric: {v, lo, hi, num, den}}; the interval is a percentile bootstrap over the pages"""
    keys = sorted({k for a, b in RATIOS.values() for k in (a, b)})
    M = np.array([[p.get(k, 0) for k in keys] for p in pages], dtype=float).reshape(len(pages), len(keys))
    tot = M.sum(axis=0) if len(pages) else np.zeros(len(keys))
    B = None
    if len(pages) >= 2 and boot:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(pages), size=(boot, len(pages)))
        B = M[idx].sum(axis=1)
    out = {}
    for name, (a, b) in RATIOS.items():
        ia, ib = keys.index(a), keys.index(b)
        num, den = tot[ia], tot[ib]
        r = {"v": round(num / den, 5) if den else None, "num": int(num), "den": int(den), "lo": None, "hi": None}
        if B is not None and den:
            with np.errstate(divide="ignore", invalid="ignore"):
                q = B[:, ia] / B[:, ib]
            q = q[np.isfinite(q)]
            if len(q):
                r["lo"], r["hi"] = round(float(np.percentile(q, 2.5)), 5), round(float(np.percentile(q, 97.5)), 5)
        out[name] = r
    return out


# ---------------------------------------------------------------------------------------------------- a reader, the tables
def page_gold(pages, truth):
    """pid -> the page's truth lines with a decided truth, in reading order (whole pages), then by id; and pid -> undecided lines"""
    gold, undecided = defaultdict(list), Counter()
    for p in pages:
        for ln in p["lines"]:
            r = truth.get(ln["id"])
            if r is None:
                continue
            if r.get("gold") is None:
                undecided[p["pid"]] += 1
                continue
            gold[p["pid"]].append({"id": r["id"], "text": r["gold"], "set": r["set"], "order": ln.get("order"),
                                   "no_text": bool(r.get("no_text")), "unreadable": bool(r.get("unreadable"))})
    for v in gold.values():
        v.sort(key=lambda g: (g["order"] is None, g["order"] or 0, g["id"]))
    return dict(gold), undecided


def score_reader(readings, gold):
    """one reader's page readings and page_gold() -> one score row per page"""
    out = []
    for r in readings:
        row = {"pid": r["pid"], "outcome": r.get("outcome"), "passed": r.get("passed"), "fired": r.get("fired") or [],
               "refused": bool(r.get("refused")) or r.get("outcome") == "refused", "answered": r.get("outcome") in ANSWERED}
        row["lines"] = score_page(r.get("text") or "", gold.get(r["pid"], [])) if row["answered"] else []
        for x in row["lines"]:
            x.pop("span", None)
        row["sums"] = page_sums(row["lines"])
        out.append(row)
    return out


def group_row(rows, undecided):
    """one reader's page score rows of a group -> the group's figures"""
    ans = [r for r in rows if r["answered"]]
    out = {"pages": len(rows), "no_answer": len(rows) - len(ans), "lines": sum(r["sums"].get("lines", 0) for r in ans),
           "unreadable_lines": sum(r["sums"].get("unreadable_lines", 0) for r in ans),
           "undecided_lines": sum(undecided.get(r["pid"], 0) for r in rows),
           "validator_fail": sum(1 for r in ans if r.get("passed") is False), "refused": sum(1 for r in ans if r.get("refused")),
           "fired": dict(sorted(Counter(n for r in ans for n in (r.get("fired") or []) if n != "thinking").items())),
           "no_text": {k: sum(r["sums"].get(k, 0) for r in ans) for k in ("nt_lines", "nt_measurable", "nt_invented")}}
    out.update(ratios([r["sums"] for r in ans if r["sums"].get("lines")]))
    return out


def tables(scores, pages, undecided=None):
    """{reader: score_reader rows} and the page list -> the group rows (see the module text)"""
    pages = {p["pid"]: p for p in pages}
    undecided = undecided or {}
    strata = sorted({p["stratum"] for p in pages.values()})
    out = []
    for reader in sorted(scores):
        rows = [r for r in scores[reader] if r["pid"] in pages]
        for subset in ("all", "reference"):
            for bset in ("all", "page", "random"):
                for half in ("dev", "test", "both"):
                    sel = [r for r in rows if (subset == "all" or pages[r["pid"]]["reference"]) and (bset == "all" or pages[r["pid"]]["set"] == bset)
                           and (half == "both" or pages[r["pid"]]["half"] == half)]
                    groups = [("pooled", "pooled", sel)]
                    groups += [("era", e, [r for r in sel if pages[r["pid"]]["era"] == e]) for e in ERAS]
                    groups += [("stratum", s, [r for r in sel if pages[r["pid"]]["stratum"] == s]) for s in strata]
                    for by, name, rs in groups:
                        if rs:
                            out.append({"reader": reader, "subset": subset, "set": bset, "half": half, "by": by, "group": name,
                                        **group_row(rs, undecided)})
    return out


def leave_out(scores, ids):
    """score_reader rows with the lines of `ids` taken out and the page sums made again (the held-out tokens' lines)"""
    out = {}
    for reader, rows in scores.items():
        out[reader] = []
        for r in rows:
            lines = [x for x in r["lines"] if x["id"] not in ids]
            out[reader].append({**r, "lines": lines, "sums": page_sums(lines)})
    return out


# ---------------------------------------------------------------------------------------------------- output
HELD = ("counted", "left out")      # the held-out tokens' lines counted against the readers (the headline), or left out
CSV_COLUMNS = (["held_out_tokens", "reader", "subset", "set", "half", "by", "group", "pages", "no_answer", "lines", "unreadable_lines",
                "undecided_lines", "undecided_share", "validator_fail", "refused"] + [f"{m}_{x}" for m in METRICS for x in ("v", "lo", "hi", "num", "den")]
               + ["no_text_lines", "no_text_measurable", "no_text_invented"])


def flat(row, held="counted"):
    """a group row -> one CSV row"""
    out = {k: row.get(k) for k in CSV_COLUMNS[1:15]}
    out["held_out_tokens"] = held
    n = row["lines"] + row["unreadable_lines"] + row["no_text"]["nt_lines"] + row["undecided_lines"]
    out["undecided_share"] = round(row["undecided_lines"] / n, 5) if n else None
    for m in METRICS:
        for x in ("v", "lo", "hi", "num", "den"):
            out[f"{m}_{x}"] = row[m][x]
    out["no_text_lines"], out["no_text_measurable"], out["no_text_invented"] = (row["no_text"][k] for k in ("nt_lines", "nt_measurable", "nt_invented"))
    return out


def pct(x, d=2):
    return "-" if x is None else f"{100 * x:.{d}f}"


def cell(r, m, ci=True):
    x = (r or {}).get(m) or {}
    if x.get("v") is None:
        return "-"
    return pct(x["v"]) + (f" [{pct(x['lo'])}-{pct(x['hi'])}]" if ci and x.get("lo") is not None else "")


def _key(r):
    return r["reader"], r["subset"], r["set"], r["half"], r["by"], r["group"]


def markdown(rows, title, subset="all", held_rows=()):
    """the summary table: both halves together, one row per reader, sorted by CER all; the headline columns count the held-out
    tokens' lines against the readers, `held out` columns leave them out; era cells are `CER located / dropped (lines)`"""
    idx = {(r["reader"], r["group"]): r for r in rows if r["subset"] == subset and r["set"] == "all" and r["half"] == "both"
           and r["by"] in ("pooled", "era")}
    alt = {_key(r): r for r in held_rows}
    readers = sorted({k[0] for k in idx}, key=lambda x: ((idx[(x, "pooled")]["cer_all"]["v"] is None), idx[(x, "pooled")]["cer_all"]["v"] or 0, x))
    out = [f"## {title}", "", "Percent, 95% intervals by bootstrap over pages. `lines` = truth lines with text scored; `undecided` = truth "
           "lines on these pages that no two keyers agreed on (left out). Headline columns count the lines holding a held-out token "
           "against the readers; `held out` columns leave those lines out. Era cells: CER located / dropped (lines).", "",
           "| reader | pages | lines | undecided | CER located | CER all | CER all, held out | WER | WER, held out | digit words | ѓќѕџљњ words | "
           "dropped | validator fail | refused | 1945-1989 | 1990-2001 | 2002 on |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for reader in readers:
        r = idx[(reader, "pooled")]
        h = alt.get(_key(r))
        eras = [idx.get((reader, e)) for e in ERAS]
        out.append(f"| {reader} | {r['pages']}" + (f" ({r['no_answer']} no answer)" if r["no_answer"] else "") +
                   f" | {r['lines']} | {r['undecided_lines']} | {cell(r, 'cer_located')} | {cell(r, 'cer_all')} | {cell(h, 'cer_all', False)} | "
                   f"{cell(r, 'wer')} | {cell(h, 'wer', False)} | {cell(r, 'digit_err', False)} | {cell(r, 'special_err', False)} | {cell(r, 'dropped')} | "
                   f"{r['validator_fail']} | {r['refused']} | " +
                   " | ".join(f"{cell(e, 'cer_located', False)} / {cell(e, 'dropped', False)} ({e['lines']})" if e else "-" for e in eras) + " |")
    return "\n".join(out) + "\n"


def run(truth_dir, bench_dir, out_dir, jobs=1):
    """every reader of <bench>/readings/ on the benchmark pages -> page_readers.csv (every group row, held-out tokens counted and left
    out), page_readers.md (both halves, all pages and the reference pages), page_readers_by_stratum.md. Returns {counted, left out: rows}."""
    from pathlib import Path
    from . import load_held_out, load_pages, load_readings, load_truth, parallel_map, undecided_on_pages, write_csv
    truth_dir, out_dir = Path(truth_dir), Path(out_dir)
    truth, held = load_truth(truth_dir / "lines.jsonl"), load_held_out(truth_dir / "held_out_tokens.jsonl")
    pages, readings = load_pages(bench_dir), load_readings(bench_dir)
    gold, undecided = page_gold(pages, truth)
    held_lines = {i for i, _ in held}
    n_held = sum(g["id"] in held_lines for gl in gold.values() for g in gl)
    names = sorted(readings, key=lambda n: -len(readings[n]))
    scores = dict(zip(names, parallel_map(score_reader, [(readings[n], gold) for n in names], jobs)))
    res = {"counted": tables(scores, pages, undecided), "left out": tables(leave_out(scores, held_lines), pages, undecided)}
    write_csv(out_dir / "page_readers.csv", [flat(r, h) for h in HELD for r in res[h]], CSV_COLUMNS)
    pu = undecided_on_pages(truth, pages)
    note = ("Truth lines on the benchmark pages: " + ", ".join(f"{k} {pu[k]['lines']} ({100 * pu[k]['share']:.1f}% undecided)"
                                                              for k in ("pooled", *ERAS) if k in pu) +
            f". Lines holding a held-out token: {n_held}.\n\n")
    rows, alt = res["counted"], res["left out"]
    (out_dir / "page_readers.md").write_text("# Page readers against the truth lines\n\n" + note +
                                             markdown(rows, "All benchmark pages each reader has", held_rows=alt) + "\n" +
                                             markdown(rows, "The reference pages only", "reference", alt), encoding="utf-8")
    alt_idx = {_key(r): r for r in alt}
    md = ["# Page readers by stratum (both halves)", "", "Headline columns count the lines holding a held-out token against the readers.", "",
          "| reader | stratum | pages | lines | undecided | CER located | CER all | CER all, held out | WER | WER, held out | dropped |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in rows if r["by"] == "stratum" and r["subset"] == "all" and r["set"] == "all" and r["half"] == "both"),
                    key=lambda r: (r["reader"], r["group"])):
        h = alt_idx.get(_key(r))
        md.append(f"| {r['reader']} | {r['group']} | {r['pages']} | {r['lines']} | {r['undecided_lines']} | {cell(r, 'cer_located')} | "
                  f"{cell(r, 'cer_all')} | {cell(h, 'cer_all', False)} | {cell(r, 'wer')} | {cell(h, 'wer', False)} | {cell(r, 'dropped')} |")
    (out_dir / "page_readers_by_stratum.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    from . import arguments
    a = arguments(__doc__, jobs=True)
    run(a.truth, a.bench, a.out, a.jobs)
