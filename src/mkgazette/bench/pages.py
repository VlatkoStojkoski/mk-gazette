"""The benchmark pages: which whole pages the page benchmarks (page_score, panel_score, grade_score) read.

The rule (as drawn)
  page     every whole page of the truth set's set `page` (two per stratum, one in each half): every line of the page was drawn.
  random   per stratum and half, the first N_RANDOM pages that carry a line of set `random`, in the order of sha256(seed | pid); a page
           of set `page` is never one of them. Such a page adds one truth line (and a `hard` line where the same page was drawn for
           that set too).
  reference   the pages every reader was asked to read even when a reader read only a subset: the `page` pages and, per stratum and
           half, the first `random` page.
The draw needs no state: choose() redraws it from the drawn lines and the seed. The pages were drawn once, from the truth-set draw
before the advertisements part was cut out of it; the published list (pages.jsonl) is that draw with the pages of an advertisements
part, the page just before one, and the pages the truth set excludes by name (excluded_pages(): pages printing e-mail addresses of
persons or companies on sanctions or professional lists) removed (cut()). Drawing again on the published truth set would not give the same pages, because
the lines of the advertisements part are no longer in it; the list, not a new draw, is the benchmark.

pages.jsonl, one row per page:
  pid, sha256, page, issue, era, stratum, half, set (page | random), reference, rank (place in the stratum and half's order; 0 for
  `page` pages), lines: [{id, order}] the truth lines on the page, order = the line's place among all lines of a whole page (in
  reading order, counting lines the truth set does not hold), null on `random` pages.

Deterministic.
"""
import csv
import hashlib
from collections import Counter, defaultdict

N_RANDOM = 8            # `random` pages per stratum and half
N_REFERENCE = 1         # of those, per stratum and half, in the reference subset


def order_key(pid, seed):
    return hashlib.sha256(f"{seed}|{pid}".encode()).hexdigest()


def choose(lines, seed, n_random=N_RANDOM, n_reference=N_REFERENCE):
    """drawn lines [{id, pid, set, stratum, half}] -> the benchmark pages [{pid, set, reference, rank, stratum, half, lines}], the
    `page` pages first (by pid), then the `random` ones by stratum, half and draw order"""
    by_pid = defaultdict(list)
    for r in lines:
        by_pid[r["pid"]].append(r)
    whole = sorted({r["pid"] for r in lines if r["set"] == "page"})
    cand = defaultdict(list)
    for pid, rs in by_pid.items():
        if pid in whole or not any(r["set"] == "random" for r in rs):
            continue
        cand[(rs[0]["stratum"], rs[0]["half"])].append(pid)

    def row(pid, bset, reference, rank):
        r = by_pid[pid][0]
        return {"pid": pid, "set": bset, "reference": reference, "rank": rank, "stratum": r["stratum"], "half": r["half"],
                "lines": [x["id"] for x in by_pid[pid]]}

    out = [row(pid, "page", True, 0) for pid in whole]
    for stratum, half in sorted(cand):
        pids = sorted(cand[(stratum, half)], key=lambda p: order_key(p, seed))[:n_random]
        out += [row(pid, "random", k < n_reference, k) for k, pid in enumerate(pids)]
    return out


def advertisement_pages(parts_csv):
    """the structure table (issue, part, first_page, last_page) -> ({(issue, page)} inside an advertisements part,
    {(issue, page)} just before one: before 2004 the page that holds the part's heading is counted with the issue's main part)"""
    inside, before = set(), set()
    with open(parts_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["part"] == "ads":
                a, b = int(r["first_page"]), int(r["last_page"])
                inside.update((r["issue"], p) for p in range(a, b + 1))
                before.add((r["issue"], a - 1))
    return inside, before


def excluded_pages(path):
    """an exclusion list (one pid per line, `# reason` after it) -> {pid: reason}"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            pid, _, why = line.partition("#")
            if pid.strip():
                out[pid.strip()] = why.strip()
    return out


def cut(pages, inside, before, excluded=()):
    """benchmark pages with `pid`, `issue` and `page` -> (the pages kept, Counter of why the others were dropped)"""
    kept, dropped = [], Counter()
    for p in pages:
        k = (p["issue"], p["page"])
        if p["pid"] in excluded:
            dropped["excluded by name"] += 1
        elif k in inside:
            dropped["advertisements part"] += 1
        elif k in before:
            dropped["page before the advertisements part"] += 1
        else:
            kept.append(p)
    return kept, dropped


def summary(pages):
    """counts of a page list by set, era, stratum and half"""
    return {"pages": len(pages), "by_set": dict(Counter(p["set"] for p in pages)), "reference": sum(bool(p["reference"]) for p in pages),
            "by_era": dict(sorted(Counter(p["era"] for p in pages).items())),
            "by_stratum_half_set": {f"{a}|{b}|{c}": n for (a, b, c), n in sorted(Counter((p["stratum"], p["half"], p["set"]) for p in pages).items())}}
