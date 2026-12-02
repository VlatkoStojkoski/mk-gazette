"""The grader on the truth set: how often a token of each grade is wrong, measured on the benchmark pages.

What it does
  For every benchmark page the grader (grade.py) has chosen a text and graded each chosen token. Every truth token of the page is
  then found in the chosen text the way the panels find it (page_score.score_line on the chosen text written as lines, the span
  moved out to whole tokens and aligned token by token as panel_score does) and given the grade of the chosen token(s) it falls on:
  the lowest, when it spans several (`закон,` is two chosen tokens). A truth token the chosen text does not hold is `missing`; one
  whose words cannot be mapped to chosen tokens is `unmapped`. Held-out tokens are counted (run(): the headline) and, apart, left out.
  Per era group and half (dev, test, both): the share of truth tokens by grade, and the error of each grade (the chosen text differs
  from the truth token in the comparison form), with 95% bootstrap intervals over pages (BOOT resamples, seed fixed) and the exact
  binomial upper end. Digit tokens apart. The target: agreed tokens at most 0.1% wrong, the larger upper end at most 0.3%. Coverage
  targets (share agreed): COVERAGE_TARGET.

Inputs
  graded pages (grade.grade_page output, schema graded-page/1) by pid; the bench pages; the truth set; the held-out tokens
Outputs
  score_page() -> a row per truth token: id, i, cmp, digit, value, grade, right
  summarize() -> {"era|half": {tokens, pages, share:<grade>, err:<grade>, derr:<grade>, err:all_chosen, A1, A1_digits,
  coverage_target, wrong_agreed}}; each ratio is [value, low, high, k, n]
Deterministic (the bootstrap uses its own seeded generator).
"""
import random
from collections import Counter, defaultdict

from ..grade import chosen_lines
from ..series import BY_CODE
from . import BOOT, BOOT_SEED, ERAS, year_of
from .page_score import HEADING, HYPH_END, RULE_ROW, codes, compare_form, score_line, strip_markup
from .panel_score import JOIN, cp_upper, gold_tokens, panel_gold, tied_groups, widen

RANK = {"agreed": 3, "disputed": 2, "single": 1}
GRADES = ("agreed", "disputed", "single", "missing", "unmapped")
COVERAGE_TARGET = {"modern_2002on": 0.90, "old_1990_2001": 0.85, "old_1945_1989": 0.80}


def align_idx(gold, read):
    """panel_score.align_tokens with each truth token's range of reading tokens"""
    n = len(gold)
    if gold == read:
        return list(gold), {i: (i, i) for i in range(n)}
    if not read:
        return [None] * n, {}
    values, rng = [None] * n, {}
    for gs, lo, hi in tied_groups(gold, read):
        val = " ".join(read[lo:hi + 1])
        for pos, k in enumerate(gs):
            values[k] = val if len(gs) == 1 else f"{val}{JOIN}{pos}"
            rng[k] = (lo, hi)
    return values, rng


def _raw_words(raw, a0):
    out, p = [], 0
    for wd in raw.split():
        s = raw.index(wd, p)
        out.append((a0 + s, a0 + s + len(wd)))
        p = s + len(wd)
    return out


def forms_with_words(page):
    """a graded page -> (forms as page_score.reading_forms makes them, per form the chosen-token indexes of each word of it, lines
    mapped in proportion). Each line of the chosen text in the comparison form must keep its number of words for the words to map
    one to one; a line that does not is mapped in proportion and counted."""
    text, where = chosen_lines(page)
    pos_tok = [(w[0], w[1], i) for i, w in enumerate(where) if w]
    lines_b, words_b, miss, off, k = [], [], 0, 0, 0
    for raw in text.split("\n"):
        a0 = off
        off += len(raw) + 1
        raw_words = _raw_words(raw, a0)
        t = " ".join(strip_markup(raw).split())
        if not t or RULE_ROW.match(t):
            continue
        b = compare_form(HEADING.sub("", t))
        if not b:
            continue
        bw = b.split()
        toks_of = []
        for (s, e) in raw_words:
            while k < len(pos_tok) and pos_tok[k][1] <= s:
                k += 1
            j, ts = k, set()
            while j < len(pos_tok) and pos_tok[j][0] < e:
                ts.add(pos_tok[j][2])
                j += 1
            toks_of.append(ts)
        if len(bw) == len(toks_of):
            ws = toks_of
        else:
            miss += 1
            ws = [toks_of[min(len(toks_of) - 1, x * len(toks_of) // max(1, len(bw)))] if toks_of else set() for x in range(len(bw))]
        lines_b.append(b)
        words_b.append(ws)
    plain = " ".join(lines_b)
    plain_w = [w for ws in words_b for w in ws]
    parts, jw, any_join, carry = [], [], False, None
    for i, line in enumerate(lines_b):
        nxt = lines_b[i + 1] if i + 1 < len(lines_b) else ""
        ws = list(words_b[i])
        if carry is not None and ws:
            ws[0] = ws[0] | carry
            carry = None
        if HYPH_END.search(line) and nxt[:1].isalpha() and nxt[:1].islower():
            parts.append(line[:-1])
            any_join = True
            carry = ws.pop() if ws else set()
        else:
            parts.append(line + " ")
        jw += ws
    joined = "".join(parts).strip() if any_join else None
    return (plain, joined), (plain_w, jw if any_join else None), miss


def score_page(page, gold_lines, held=()):
    """one graded page and its truth lines -> (rows, one per truth token: id, i, cmp, digit, value, grade, right; lines mapped in
    proportion)"""
    forms, fw, miss = forms_with_words(page)
    fc = [codes(f) if f else None for f in forms]
    grades = [t["grade"] for t in page["tokens"]]
    rows = []
    for g in gold_lines:
        _, cmp_, hyph = gold_tokens(g["text"])
        r = score_line(g["text"], forms, fc)
        vals, rng, w0 = [None] * len(cmp_), {}, 0
        if r["located"]:
            hay = forms[r["form"]] or ""
            s, e = widen(hay, r["start"], r["end"], hyph)
            span = hay[s:e]
            if hyph and HYPH_END.search(span):
                span = span[:-1]
            vals, rng = align_idx(cmp_, span.split())
            w0 = hay[:s].count(" ")
        words = fw[r["form"]] if r["located"] else None
        for i, c in enumerate(cmp_):
            if (g["id"], i) in held:
                continue
            v = vals[i]
            if v is None:
                gr = "missing"
            else:
                lo, hi = rng[i]
                ts = set().union(*[words[w0 + x] for x in range(lo, hi + 1) if w0 + x < len(words)]) if words else set()
                gr = min((grades[t] for t in ts), key=lambda x: RANK.get(x, 0)) if ts else "unmapped"
            rows.append({"id": g["id"], "i": i, "cmp": c, "digit": any(ch.isdigit() for ch in c), "value": v, "grade": gr, "right": v == c})
    return rows, miss


def boot_ci(rows, boot=BOOT, seed=BOOT_SEED):
    """rows [(page, n, k)] -> 95% percentile bootstrap over pages of sum(k) / sum(n)"""
    by = defaultdict(lambda: [0, 0])
    for p, n, k in rows:
        by[p][0] += n
        by[p][1] += k
    ps = list(by)
    if len(ps) < 2:
        return None, None
    rnd = random.Random(seed)
    vals = []
    for _ in range(boot):
        N = K = 0
        for _ in ps:
            x = by[ps[rnd.randrange(len(ps))]]
            N += x[0]
            K += x[1]
        vals.append(K / N if N else 0.0)
    vals.sort()
    return vals[int(0.025 * boot)], vals[int(0.975 * boot) - 1]


def ratio(rows, boot=BOOT):
    """rows of (page, counts in the denominator, counts in the numerator) -> [value, low, high, k, n]"""
    rr = [(pid, int(d), int(n_)) for pid, d, n_ in rows if d]
    n = sum(d for _, d, _ in rr)
    k = sum(x for _, _, x in rr)
    lo, hi = boot_ci(rr, boot) if rr else (None, None)
    return [k / n if n else None, lo, hi, k, n]


def page_order(pages):
    """the pages by gazette (federal, republic) and year, the list's order kept within: the order the bootstrap draws them in"""
    return sorted(pages, key=lambda p: (BY_CODE[p["issue"].split("-")[0]].gazette, year_of(p["issue"])))


def score_pages(graded, pages, truth, held=()):
    """{pid: graded page}, the bench pages, the truth set -> (token rows with pid, era, half, set and pivot, in page_order();
    lines mapped in proportion)"""
    gold = panel_gold(pages, truth)
    rows, miss = [], 0
    for p in page_order(pages):
        g = graded.get(p["pid"])
        if g is None:
            continue
        rr, m = score_page(g, gold.get(p["pid"], []), held)
        miss += m
        for r in rr:
            r.update(pid=p["pid"], era=p["era"], half=p["half"], set=p["set"], pivot=g.get("pivot"))
        rows += rr
    return rows, miss


def _target(x):
    up = max(x[2] or 0.0, cp_upper(x[3], x[4]) or 0.0) if x[4] else None
    return {"point": x[0], "upper": up, "point_ok": x[0] is not None and x[0] <= 0.001, "upper_ok": up is not None and up <= 0.003}


def summarize(rows, boot=BOOT):
    """token rows -> the groups (see the module text)"""
    res = {}
    for era in ["pooled", *ERAS]:
        for half in ("both", "dev", "test"):
            R = [r for r in rows if (era == "pooled" or r["era"] == era) and (half == "both" or r["half"] == half)]
            if not R:
                continue
            g = {"tokens": len(R), "pages": len({r["pid"] for r in R})}
            for grade in GRADES:
                g["share:" + grade] = ratio([(r["pid"], 1, r["grade"] == grade) for r in R], boot)
                if grade != "missing":
                    g["err:" + grade] = ratio([(r["pid"], r["grade"] == grade, not r["right"]) for r in R], boot)
                    g["derr:" + grade] = ratio([(r["pid"], r["grade"] == grade and r["digit"], not r["right"]) for r in R], boot)
            g["err:all_chosen"] = ratio([(r["pid"], r["grade"] != "missing", not r["right"]) for r in R], boot)
            g["A1"], g["A1_digits"] = _target(g["err:agreed"]), _target(g["derr:agreed"])
            if era in COVERAGE_TARGET:
                g["coverage_target"] = {"target": COVERAGE_TARGET[era], "agreed": g["share:agreed"][0],
                                        "met": (g["share:agreed"][0] or 0) >= COVERAGE_TARGET[era]}
            g["wrong_agreed"] = [{k: r[k] for k in ("pid", "id", "i", "cmp", "value", "pivot")} for r in R if r["grade"] == "agreed" and not r["right"]][:40]
            res[f"{era}|{half}"] = g
    return res


def pc(x, d=2):
    return "-" if not x or x[0] is None else f"{100 * x[0]:.{d}f} [{100 * (x[1] or 0):.{d}f}-{100 * (x[2] or 0):.{d}f}] ({x[3]}/{x[4]})"


def markdown(res, title, alt=None):
    """summarize() -> a Markdown table; `alt`: the same with the held-out tokens left out (its agreed share and error are shown)"""
    md = [f"# {title}", "",
          "| era | half | tokens (pages) | agreed share | agreed error | upper | agreed error, held out | upper, held out | digits agreed error | "
          "disputed share / error | single share / error | missing | target | coverage target |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, g in res.items():
        era, half = k.split("|")
        ct = g.get("coverage_target")
        h = (alt or {}).get(k)
        h_err = pc(h["err:agreed"], 3) if h else "-"
        h_up = f"{100 * (h['A1']['upper'] or 0):.3f}" if h else "-"
        md.append(f"| {era} | {half} | {g['tokens']} ({g['pages']}) | {pc(g['share:agreed'])} | {pc(g['err:agreed'], 3)} | "
                  f"{100 * (g['A1']['upper'] or 0):.3f} | {h_err} | {h_up} | "
                  f"{pc(g['derr:agreed'], 3)} | {pc(g['share:disputed'])} / {pc(g['err:disputed'])} | "
                  f"{pc(g['share:single'])} / {pc(g['err:single'])} | {pc(g['share:missing'])} | "
                  f"point {'ok' if g['A1']['point_ok'] else 'FAIL'}, upper {'ok' if g['A1']['upper_ok'] else 'FAIL'} | "
                  f"{(str(int(100 * ct['target'])) + '%: ' + ('met' if ct['met'] else 'NOT met')) if ct else '-'} |")
    return "\n".join(md) + "\n"


def grade_counts(graded):
    """{pid: graded page} -> the chosen tokens by grade"""
    return dict(Counter(t["grade"] for g in graded.values() for t in g["tokens"]))


GRADER_COLUMNS = ("share:agreed", "err:agreed", "derr:agreed", "share:disputed", "err:disputed", "share:single", "err:single", "share:missing",
                  "share:unmapped")


HELD = ("counted", "left out")      # the held-out tokens counted against the grader (the headline), or left out


def run(truth_dir, bench_dir, out_dir):
    """<bench>/readings/graded_pages.jsonl.gz on the benchmark pages -> grader.csv (held-out tokens counted and left out), grader.md;
    returns {counted, left out: summarize()}"""
    from pathlib import Path
    from . import load_held_out, load_pages, load_truth, read_jsonl, undecided_on_pages, write_csv
    truth_dir, out_dir = Path(truth_dir), Path(out_dir)
    truth, held = load_truth(truth_dir / "lines.jsonl"), load_held_out(truth_dir / "held_out_tokens.jsonl")
    pages = load_pages(bench_dir)
    graded = {r["pid"]: r for r in read_jsonl(Path(bench_dir) / "readings" / "graded_pages.jsonl.gz")}
    res, n = {}, {}
    for h, ho in (("counted", ()), ("left out", held)):
        rows, _ = score_pages(graded, pages, truth, ho)
        res[h], n[h] = summarize(rows), len(rows)
    pu = undecided_on_pages(truth, pages)
    flats = []
    for h in HELD:
        for key, g in res[h].items():
            era, half = key.split("|")
            row = {"held_out_tokens": h, "era": era, "half": half, "tokens": g["tokens"], "pages": g["pages"]}
            for f in GRADER_COLUMNS:
                row.update({f"{f}_{x}": v for x, v in zip(("v", "lo", "hi", "k", "n"), g[f])})
            row["agreed_error_upper"] = g["A1"]["upper"]
            row["undecided_share"] = pu.get(era, {}).get("share")
            flats.append(row)
    write_csv(out_dir / "grader.csv", flats, list(flats[0]) if flats else ["era"])
    title = (f"The grader on the truth tokens ({len(graded)} benchmark pages, {n['counted']} truth tokens; the headline counts the "
             f"{len(held)} held-out tokens against the grader, the `held out` columns leave them out)")
    (out_dir / "grader.md").write_text(markdown(res["counted"], title, res["left out"]) + "\nTruth lines left undecided on these pages: " +
                                       ", ".join(f"{k} {100 * pu[k]['share']:.1f}%" for k in ("pooled", *ERAS) if k in pu) + ".\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    from . import arguments
    a = arguments(__doc__)
    run(a.truth, a.bench, a.out)
