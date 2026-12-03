"""Panels of readers: for a set of two to four readers, on what share of the truth tokens do they all give the same token, and how
often is that agreed token wrong. This is what the grader (grade.py) relies on: a token several independent readers agree on is
graded `agreed`.

The token table
  Every truth line of a benchmark page is found in each reader's page reading the way page_score finds it (score_line: the comparison
  form, the span of least edit distance, located when the distance is at most 0.35 of the line). The span is then set against the
  truth line token by token; tokens are runs of non-space characters in the comparison form.
  1. Span ends. The least-distance span can stop inside a token of the reading (truth `лице`, reading `лице.`), so it is moved out to
     whole tokens of the reading, except where a word broken at the line end explains the cut: at the END when the truth line ends in
     letter + hyphen and what follows the cut starts with a lower-case letter (or a capital after a capital); at the START when what
     precedes the cut is letters only (with or without a hyphen) and the span starts with a lower-case letter (or capital after capital).
  2. Line-end hyphen. When the truth line ends in letter + hyphen, that hyphen is taken off the last token on both sides.
  3. Alignment. The truth line and the span are aligned character by character (least edits; a space never stands against a
     non-space). A truth token and a reading token are tied when a character of one stands against a character of the other; ties
     make groups:
       one truth token, one reading token      the reader's token is that reading token
       one truth token, several reading tokens the pieces with spaces (`Репу блика`): never equal to the truth
       several truth tokens, one reading token each gets the joined token with a mark of its place (JOIN): never equal to the truth
       a truth token tied to nothing           MISSING for that reader (also every token of a line the reader does not have)
  4. A DIGIT token holds a digit; a SPECIAL token one of ѓ ќ ѕ џ љ њ (either case).
  Tokens of held_out_tokens.jsonl (truth an audit doubted) can be left out of the table (token_table's held_out); run() reports
  every panel both ways, counting them against the readers as the headline.

A panel, on the pages every member has an answer for (a line a member dropped counts as missing tokens):
  cov    coverage: truth tokens on which every member gives the same token / truth tokens
  err    error of agreement: of those, the share whose agreed token is not the truth token
  err_x  the same with a look-alike letter of the other script not counted (Latin `X` against Cyrillic `Х`: the pixels are the same)
  dcov, derr, derr_x   the same over digit tokens;  scov, serr   over special tokens
  wng    the wrong agreed tokens whose truth token no reader at all gives (a truth error, a misprint keyed as printed, or a shared
         misreading), as a share of the agreed tokens
  Intervals: 95% percentile bootstrap over pages (BOOT resamples, ratio of sums). A bootstrap cannot see past zero, so every error
  also carries the exact binomial (Clopper-Pearson) upper end at 97.5% with tokens taken as independent (cp_upper), and upper() is
  the larger of the two. holds() tests the target of at most 0.1% wrong with an upper end of at most 0.3%; tier() ranks a panel:
  1 holds on all tokens and on digit tokens, 2 holds on all tokens and the digit point estimate is within it, 3 all tokens only, 4 fails.

Inputs: bench pages.jsonl, the truth set, held-out tokens, readings/<reader>.jsonl (as page_score).
Outputs: token_table() -> the arrays every count comes from; panel_rows() -> a row per era group and half: panel, size, how (kinds |
families | same: whether the members are all of different kinds, of different families, or two share a family), pages, pages_whole,
m {measure: [value, low, high, numerator, denominator]}; single_rows() -> each reader alone. Deterministic.
"""
import itertools
import math
from collections import defaultdict

import numpy as np

from . import BOOT, BOOT_SEED, ERAS, kind_of
from .page_score import HYPH_END, SPECIAL, codes, gold_forms, reading_forms, score_line

GROUPS = ["pooled", *ERAS]
HALVES = ["both", "dev", "test"]
MIN_TOKENS = 300                    # a panel is ranked only on at least this many truth tokens on at least 2 pages
A1_POINT, A1_UPPER = 0.001, 0.003   # the target: at most 0.1% of agreed tokens wrong, upper end at most 0.3%
JOIN = "⁀"                         # marks a token the reader joined out of several truth tokens
ANSWERED = ("ok", "cut", "refused", "empty")

# The panels the corpus reading was chosen from, per era group: the free classical panel, and the panels with our own readers.
RECORDED_PANELS = {
    "old_1945_1989": [("pdf_layer", "tess_ft", "indra"), ("pdf_layer", "line_reader", "tess_ft", "indra"),
                      ("pdf_layer", "line_reader", "lightonocr-3-4b")],
    "old_1990_2001": [("pdf_layer", "line_reader", "tess_ft", "mineru-2.5"), ("pdf_layer", "line_reader", "lightonocr-3-4b")],
    "modern_2002on": [("line_reader", "lightonocr-3-4b"), ("indra", "line_reader", "page_reader")],
}
FREE_PANEL = {"old_1945_1989": ("pdf_layer", "tess_ft", "indra"), "old_1990_2001": ("pdf_layer", "tess_ft", "indra"),
              "modern_2002on": ("tesseract", "indra")}


# ---------------------------------------------------------------------------------------------------- the token alignment
def gold_tokens(text):
    """a truth line -> (tokens as typed, tokens as compared, whether it ends in letter + hyphen). Compared: without that hyphen."""
    gs = gold_forms(text)
    return gs[0].split(), gs[-1].split(), len(gs) == 2


def widen(hay, s, e, hyph):
    """the located span [s, e) of `hay` moved out to whole tokens, except where a word broken at the line end explains the cut"""
    while s < e and hay[s] == " ":
        s += 1
    while e > s and hay[e - 1] == " ":
        e -= 1
    if s >= e:
        return s, e
    if s > 0 and hay[s - 1] != " ":
        k = s
        while k > 0 and hay[k - 1] != " ":
            k -= 1
        head = hay[k:s]
        core = head[:-1] if head.endswith("-") else head
        if not (core and core.isalpha() and hay[s].isalpha() and (hay[s].islower() or core[-1].isupper())):
            s = k
    if e < len(hay) and hay[e] != " ":
        k = e
        while k < len(hay) and hay[k] != " ":
            k += 1
        tail = hay[e:k]
        last = hay[e - 2] if hay[e - 1] == "-" and e - s > 1 else hay[e - 1]
        if not (hyph and tail[0].isalpha() and last.isalpha() and (tail[0].islower() or last.isupper())):
            e = k
    return s, e


def char_pairs(g, s):
    """least-edit alignment of strings g and s -> (pairs, inserts): pairs = [(i, j)] where g[i] stands against s[j] (equal or
    substituted; never a space against a non-space), inserts = [(i, j)] where s[j] is extra, before g[i]"""
    n, m = len(g), len(s)
    if g == s:
        return [(i, i) for i in range(n)], []
    ga, sa = codes(g), codes(s)
    gsp, ssp = ga == 32, sa == 32
    ar = np.arange(m + 1, dtype=np.int32)
    D = np.empty((n + 1, m + 1), dtype=np.int32)
    D[0] = ar
    for i in range(1, n + 1):
        sub = (sa != ga[i - 1]).astype(np.int32) + 2 * (ssp != gsp[i - 1])
        cur = np.empty(m + 1, dtype=np.int32)
        cur[0] = i
        np.minimum(D[i - 1, :-1] + sub, D[i - 1, 1:] + 1, out=cur[1:])
        D[i] = np.minimum.accumulate(cur - ar) + ar
    pairs, inserts = [], []
    i, j = n, m
    while i > 0 or j > 0:
        d = int(D[i, j])
        if i > 0 and j > 0:
            c = (g[i - 1] != s[j - 1]) + 2 * ((g[i - 1] == " ") != (s[j - 1] == " "))
            if c < 2 and d == int(D[i - 1, j - 1]) + c:
                pairs.append((i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if j > 0 and d == int(D[i, j - 1]) + 1:
            inserts.append((i, j - 1))
            j -= 1
        else:
            i -= 1
    return pairs[::-1], inserts[::-1]


def token_index(tokens):
    """tokens -> for every character of " ".join(tokens) the index of its token (-1 for the spaces), and each token's end offset"""
    ix, ends = [], []
    for k, t in enumerate(tokens):
        if k:
            ix.append(-1)
        ix.extend([k] * len(t))
        ends.append(len(ix))
    return ix, ends


def tied_groups(gold, read):
    """the groups of truth and reading tokens tied through one another -> [(sorted truth indexes, lowest, highest reading index)]"""
    pairs, _ = char_pairs(" ".join(gold), " ".join(read))
    gi, _ = token_index(gold)
    ri, _ = token_index(read)
    g2r, r2g = defaultdict(set), defaultdict(set)
    for i, j in pairs:
        if gi[i] >= 0 and ri[j] >= 0:
            g2r[gi[i]].add(ri[j])
            r2g[ri[j]].add(gi[i])
    out, seen = [], set()
    for a in range(len(gold)):
        if a in seen or a not in g2r:
            continue
        gs, rs, todo = {a}, set(), [("g", a)]
        while todo:
            side, k = todo.pop()
            for o in (g2r[k] if side == "g" else r2g[k]):
                grp = rs if side == "g" else gs
                if o not in grp:
                    grp.add(o)
                    todo.append(("r" if side == "g" else "g", o))
        seen |= gs
        out.append((sorted(gs), min(rs), max(rs)))
    return out


def align_tokens(gold, read):
    """truth tokens (as compared) and the tokens of the reader's span -> (values, ranges): values[i] = the reader's token for truth
    token i (None = missing); ranges[i] = (lo, hi), the reading tokens it is tied to"""
    n = len(gold)
    if gold == read:
        return list(gold), {i: (i, i) for i in range(n)}
    if not read:
        return [None] * n, {}
    values, ranges = [None] * n, {}
    for gs, lo, hi in tied_groups(gold, read):
        val = " ".join(read[lo:hi + 1])
        for pos, k in enumerate(gs):
            values[k] = val if len(gs) == 1 else f"{val}{JOIN}{pos}"
            ranges[k] = (lo, hi)
    return values, ranges


def locate_tokens(gold_text, forms, form_codes=None):
    """one truth line against a reading's forms -> None when the reader does not have the line, else (values, ranges, the form,
    the number of words of the form before the span)"""
    r = score_line(gold_text, forms, form_codes)
    if not r["located"]:
        return None
    hay = forms[r["form"]] or ""
    _, cmp_, hyph = gold_tokens(gold_text)
    s, e = widen(hay, r["start"], r["end"], hyph)
    span = hay[s:e]
    if hyph and HYPH_END.search(span):
        span = span[:-1]
    values, ranges = align_tokens(cmp_, span.split())
    return values, ranges, r["form"], hay[:s].count(" ")


# ---------------------------------------------------------------------------------------------------- the table
def panel_gold(pages, truth):
    """pid -> the page's truth lines with text (decided, not [NO TEXT], no ⍰, not empty in the comparison form), in reading order"""
    from .page_score import page_gold
    gold, _ = page_gold(pages, truth)
    out = {pid: [g for g in gl if not g["no_text"] and not g["unreadable"] and gold_forms(g["text"])[0]] for pid, gl in gold.items()}
    return {pid: gl for pid, gl in out.items() if gl}


def align_reader(readings, gold):
    """one reader's page readings -> {pid: {"answered", "lines": {line id: [token or None per truth token] or None}}}"""
    out = {}
    for r in readings:
        answered = r.get("outcome") in ANSWERED
        row = {"answered": answered, "lines": {}}
        gl = gold.get(r["pid"], [])
        if answered and gl:
            forms = reading_forms(r.get("text") or "")
            fc = [codes(f) if f else None for f in forms]
            for g in gl:
                got = locate_tokens(g["text"], forms, fc)
                row["lines"][g["id"]] = None if got is None else got[0]
        out[r["pid"]] = row
    return out


def token_table(pages, truth, aligned, held_out=()):
    """the page list, the truth set, {reader: align_reader()} and the held-out tokens -> the arrays every count is made of. A
    reader's code per truth token: the id of its token in `vocab`, -1 missing, -2 no answer for the page."""
    gold = panel_gold(pages, truth)
    meta = {p["pid"]: p for p in pages}
    pids = sorted(gold)
    vocab, vid = [], {}

    def code(s):
        if s not in vid:
            vid[s] = len(vocab)
            vocab.append(s)
        return vid[s]
    page, lid, pos, gcode, digit, special, where = [], [], [], [], [], [], {}
    for pi, pid in enumerate(pids):
        for g in gold[pid]:
            _, cm, _ = gold_tokens(g["text"])
            for i, b in enumerate(cm):
                if (g["id"], i) in held_out:
                    continue
                where[(g["id"], i)] = len(gcode)
                page.append(pi)
                lid.append(g["id"])
                pos.append(i)
                gcode.append(code(b))
                digit.append(any(c.isdigit() for c in b))
                special.append(bool(SPECIAL & set(b)))
    n, pix = len(gcode), {pid: i for i, pid in enumerate(pids)}
    T = {"pids": pids, "page": np.array(page, dtype=np.int64), "lid": lid, "pos": pos, "gold": np.array(gcode, dtype=np.int64),
         "digit": np.array(digit, dtype=bool), "special": np.array(special, dtype=bool), "code": {}, "have": {}, "kinds": {}}
    for r in sorted(aligned):
        c = np.full(n, -2, dtype=np.int64)
        have = np.zeros(len(pids), dtype=bool)
        for pid, row in aligned[r].items():
            if not row["answered"] or pid not in pix:
                continue
            have[pix[pid]] = True
            for g in gold[pid]:
                vals = row["lines"].get(g["id"])
                for i in range(len(gold_tokens(g["text"])[1])):
                    t = where.get((g["id"], i))
                    if t is not None:
                        c[t] = -1 if vals is None or vals[i] is None else code(vals[i])
        T["code"][r], T["have"][r], T["kinds"][r] = c, have, kind_of(r)
    T["readers"] = sorted(T["code"])
    T["vocab"] = vocab
    folded = {}
    T["look"] = np.array([folded.setdefault(look_alike(s), len(folded)) for s in vocab], dtype=np.int64)
    T["nobody"] = np.ones(n, dtype=bool)                # truth tokens that no reader at all gives
    for r in T["readers"]:
        T["nobody"] &= T["code"][r] != T["gold"]
    T["starts"] = np.flatnonzero(np.r_[True, T["page"][1:] != T["page"][:-1]]) if n else np.zeros(0, dtype=np.int64)
    T["era"] = np.array([GROUPS.index(meta[p]["era"]) for p in pids], dtype=np.int64)
    T["half"] = np.array([HALVES.index(meta[p]["half"]) for p in pids], dtype=np.int64)
    T["whole"] = np.array([meta[p]["set"] == "page" for p in pids], dtype=bool)
    return T


LATIN, CYRILLIC = "aeopcxyjsiABEKMHOPCTXYJSI", "аеорсхујѕіАВЕКМНОРСТХУЈЅІ"
LOOK_ALIKE = str.maketrans(LATIN, CYRILLIC)


def look_alike(s):
    """a token with the Latin letters that have a Cyrillic twin written as that twin"""
    return s.translate(LOOK_ALIKE)


# ---------------------------------------------------------------------------------------------------- panels
COLS = ["tok", "agr", "agr_w", "agr_w_x", "agr_w_ng", "dtok", "dagr", "dagr_w", "dagr_w_x", "stok", "sagr", "sagr_w"]
CI = {c: i for i, c in enumerate(COLS)}
RATIOS = {"cov": ("agr", "tok"), "err": ("agr_w", "agr"), "err_x": ("agr_w_x", "agr"), "wng": ("agr_w_ng", "agr"),
          "dcov": ("dagr", "dtok"), "derr": ("dagr_w", "dagr"), "derr_x": ("dagr_w_x", "dagr"), "scov": ("sagr", "stok"),
          "serr": ("sagr_w", "sagr")}
NO_INTERVAL = {"wng"}
_W = {}


def boot_weights(n):
    """how often each of n pages is drawn in each of BOOT resamples (BOOT x n); the same for a given n every time"""
    if n not in _W:
        rng = np.random.default_rng([BOOT_SEED, n])
        _W[n] = rng.multinomial(n, np.full(n, 1.0 / n), size=BOOT).astype(np.float32)
    return _W[n]


def ratio_rows(M):
    """M: pages x COLS counts -> {measure: [value, low, high, numerator, denominator]}"""
    tot = M.sum(axis=0)
    B = boot_weights(len(M)) @ M.astype(np.float32) if len(M) >= 2 else None
    out = {}
    for name, (a, b) in RATIOS.items():
        a, b = CI[a], CI[b]
        num, den = float(tot[a]), float(tot[b])
        r = [round(num / den, 6) if den else None, None, None, int(num), int(den)]
        if B is not None and den and name not in NO_INTERVAL:
            with np.errstate(divide="ignore", invalid="ignore"):
                q = B[:, a] / B[:, b]
            q = q[np.isfinite(q)]
            if len(q):
                lo, hi = np.percentile(q, [2.5, 97.5])
                r[1], r[2] = round(float(lo), 6), round(float(hi), 6)
        out[name] = r
    return out


def panel_pages(T, members):
    pg = np.ones(len(T["pids"]), dtype=bool)
    for m in members:
        pg &= T["have"][m]
    return pg


def panel_counts(T, members):
    """-> (pages mask, pages x COLS counts) of one panel over every page all its members have"""
    pg = panel_pages(T, members)
    tm = pg[T["page"]]
    gold, dg, sp = T["gold"], T["digit"], T["special"]
    cs = [T["code"][m] for m in members]
    agr = tm & (cs[0] >= 0)
    for c in cs[1:]:
        agr &= c == cs[0]
    wrong = agr & (cs[0] != gold)
    look = wrong & (T["look"][np.where(cs[0] >= 0, cs[0], 0)] == T["look"][gold])
    S = {"tok": tm, "agr": agr, "agr_w": wrong, "agr_w_x": wrong & ~look, "agr_w_ng": wrong & T["nobody"], "dtok": tm & dg,
         "dagr": agr & dg, "dagr_w": wrong & dg, "dagr_w_x": wrong & ~look & dg, "stok": tm & sp, "sagr": agr & sp, "sagr_w": wrong & sp}
    M = np.zeros((len(T["pids"]), len(COLS)), dtype=np.int64)
    if len(gold):
        for name, mask in S.items():
            M[:, CI[name]] = np.add.reduceat(mask.astype(np.int64), T["starts"])
    return pg, M


def panel_kinds(members, kinds):
    """-> "kinds" (all members of different kinds) | "families" (different families, two share a kind) | "same" """
    ks, fs = [kinds[m][0] for m in members], [kinds[m][1] for m in members]
    return "kinds" if len(set(ks)) == len(ks) else "families" if len(set(fs)) == len(fs) else "same"


def panel_rows(T, members):
    """one panel -> a row per era group and half that has pages"""
    pg, M = panel_counts(T, members)
    out = []
    for gi, group in enumerate(GROUPS):
        for hi, half in enumerate(HALVES):
            sel = pg & ((T["era"] == gi) | (gi == 0)) & ((T["half"] == hi) | (hi == 0))
            if sel.any():
                out.append({"panel": list(members), "size": len(members), "how": panel_kinds(members, T["kinds"]), "group": group,
                            "half": half, "pages": int(sel.sum()), "pages_whole": int((sel & T["whole"]).sum()), "m": ratio_rows(M[sel])})
    return out


def all_panels(readers, sizes=(2, 3, 4)):
    return [c for k in sizes for c in itertools.combinations(sorted(readers), k)]


def single_rows(T, reader):
    """a reader alone: per era group and half, its pages, truth tokens, how many it gives right, how many not at all"""
    c, out = T["code"][reader], []
    for gi, group in enumerate(GROUPS):
        for hi, half in enumerate(HALVES):
            sel = T["have"][reader] & ((T["era"] == gi) | (gi == 0)) & ((T["half"] == hi) | (hi == 0))
            if not sel.any():
                continue
            tm = sel[T["page"]]
            d = tm & T["digit"]
            out.append({"reader": reader, "kind": T["kinds"][reader][0], "family": T["kinds"][reader][1], "group": group, "half": half,
                        "pages": int(sel.sum()), "pages_whole": int((sel & T["whole"]).sum()), "tok": int(tm.sum()),
                        "right": int((tm & (c == T["gold"])).sum()), "missing": int((tm & (c == -1)).sum()), "dtok": int(d.sum()),
                        "dright": int((d & (c == T["gold"])).sum())})
    return out


# ---------------------------------------------------------------------------------------------------- the target and the tiers
def cp_upper(k, n, conf=0.975):
    """Clopper-Pearson: the largest error rate under which seeing k or fewer wrong in n still has probability 1 - conf"""
    if not n:
        return None
    if k >= n:
        return 1.0

    def cdf(p):
        t = 0.0
        for i in range(k + 1):
            t += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p))
        return t
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if mid <= 0.0 or cdf(mid) > 1 - conf:
            lo = mid
        else:
            hi = mid
    return round(hi, 9)  # libm's lgamma/exp differ in the last bits between x86-64 and ARM; 9 places keep the CSVs identical


def upper(x):
    """the larger of the bootstrap's upper end and the exact binomial one, of a ratio row [v, lo, hi, num, den]"""
    if not x or x[0] is None:
        return None
    return max(x[2] if x[2] is not None else 0.0, cp_upper(x[3], x[4]))


def holds(x):
    """the target on a ratio row: (point at most 0.1%, upper end at most 0.3%); None where nothing was agreed"""
    if not x or x[0] is None:
        return None, None
    if x[0] > A1_POINT:
        return False, False
    return True, upper(x) <= A1_UPPER


def tier(m, folded=False):
    q = "_x" if folded else ""
    ep, eu = holds(m.get("err" + q))
    dp, du = holds(m.get("derr" + q))
    if not (ep and eu):
        return 4
    if dp and du:
        return 1
    return 2 if dp else 3


# ---------------------------------------------------------------------------------------------------- output
HELD = ("counted", "left out")      # the held-out tokens counted against the readers (the headline), or left out
PANEL_COLUMNS = ["held_out_tokens", "panel", "size", "how", "group", "half", "pages", "pages_whole", "tokens", "coverage", "coverage_lo",
                 "coverage_hi", "agreed", "agreed_wrong", "error", "error_lo", "error_hi", "error_upper", "error_folded",
                 "wrong_truth_given_by_none", "digit_tokens", "digit_coverage", "digit_agreed", "digit_wrong", "digit_error", "digit_error_lo",
                 "digit_error_hi", "digit_error_upper", "special_error", "tier", "tier_folded"]


def flat(r, held="counted"):
    m = r["m"]
    return {"held_out_tokens": held, "panel": " + ".join(r["panel"]), "size": r["size"], "how": r["how"], "group": r["group"], "half": r["half"],
            "pages": r["pages"], "pages_whole": r["pages_whole"], "tokens": m["cov"][4], "coverage": m["cov"][0], "coverage_lo": m["cov"][1],
            "coverage_hi": m["cov"][2], "agreed": m["err"][4], "agreed_wrong": m["err"][3], "error": m["err"][0], "error_lo": m["err"][1],
            "error_hi": m["err"][2], "error_upper": upper(m["err"]), "error_folded": m["err_x"][0], "wrong_truth_given_by_none": m["wng"][3],
            "digit_tokens": m["dcov"][4], "digit_coverage": m["dcov"][0], "digit_agreed": m["derr"][4], "digit_wrong": m["derr"][3],
            "digit_error": m["derr"][0], "digit_error_lo": m["derr"][1], "digit_error_hi": m["derr"][2], "digit_error_upper": upper(m["derr"]),
            "special_error": m["serr"][0], "tier": tier(m), "tier_folded": tier(m, True)}


def pct(x, d=2):
    return "-" if x is None else f"{100 * x:.{d}f}"


def cell(x, d=2, counts=False, up=False):
    """a ratio row [v, lo, hi, num, den] as text: value [low-high], with the exact upper end and the counts where asked"""
    if not x or x[0] is None:
        return "-"
    s = pct(x[0], d)
    if x[1] is not None:
        s += f" [{pct(x[1], d)}-{pct(x[2], d)}]"
    if up:
        s += f" <{pct(upper(x), d)}"
    if counts:
        s += f" ({x[3]}/{x[4]})"
    return s


PANEL_HEAD = ("| panel | how | pages (whole) | truth tokens | coverage | error of agreement | error, held out | error, look-alikes folded | "
              "wrong with a truth token no reader gives | digits: coverage | digits: error | digits: error, held out | tier (held out) |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def panel_line(r, half=False, alt=None):
    """a panel row (held-out tokens counted) as a table line; `alt`: the same panel with them left out"""
    m, h = r["m"], (alt or {}).get("m") or {}
    name = " + ".join(r["panel"]) + (f" [{r['half']}]" if half else "")
    return (f"| {name} | {r['how']} | {r['pages']} ({r['pages_whole']}) | {m['cov'][4]} | {cell(m['cov'])} | {cell(m['err'], 3, True, True)} | "
            f"{cell(h.get('err'), 3, True, True)} | {cell(m['err_x'], 3, False, True)} | {m['wng'][3]} | {cell(m['dcov'])} | "
            f"{cell(m['derr'], 3, True, True)} | {cell(h.get('derr'), 3, True, True)} | {tier(m)} ({tier(h) if h else '-'}) |")


def named_panels(readers):
    """the panels the published table shows, per era group: the recorded panels, the free panel, the free panel and one more reader"""
    out = []
    for era in ERAS:
        out += [(era, tuple(p)) for p in RECORDED_PANELS[era]] + [(era, FREE_PANEL[era])]
        out += [(era, FREE_PANEL[era] + (r,)) for r in sorted(readers) if r not in FREE_PANEL[era]]
    return [(e, p) for e, p in dict.fromkeys(out) if all(m in readers for m in p)]


def run(truth_dir, bench_dir, out_dir, jobs=1):
    """every whole-page reader of <bench>/readings/ (a page read in halves left out) -> panel_readers_alone.csv, panels.csv (held-out
    tokens counted and left out), panels.md (the named panels per era group, both halves). Returns {counted, left out: token table}."""
    from pathlib import Path
    from . import load_held_out, load_pages, load_readings, load_truth, parallel_map, undecided_on_pages, write_csv
    truth_dir, out_dir = Path(truth_dir), Path(out_dir)
    truth, held = load_truth(truth_dir / "lines.jsonl"), load_held_out(truth_dir / "held_out_tokens.jsonl")
    pages = load_pages(bench_dir)
    readings = {n: r for n, r in load_readings(bench_dir).items() if not n.endswith("-halves")}
    gold = panel_gold(pages, truth)
    names = sorted(readings)
    aligned = dict(zip(names, parallel_map(align_reader, [(readings[n], gold) for n in names], jobs)))
    tabs = {"counted": token_table(pages, truth, aligned), "left out": token_table(pages, truth, aligned, held)}
    singles = [{"held_out_tokens": h, **x} for h in HELD for r in tabs[h]["readers"] for x in single_rows(tabs[h], r)]
    write_csv(out_dir / "panel_readers_alone.csv", singles, ["held_out_tokens", "reader", "kind", "family", "group", "half", "pages",
                                                             "pages_whole", "tok", "right", "missing", "dtok", "dright"])
    named = named_panels(tabs["counted"]["code"])
    rows = {h: [r for era, p in named for r in panel_rows(tabs[h], list(p)) if r["group"] == era] for h in HELD}
    write_csv(out_dir / "panels.csv", [flat(r, h) for h in HELD for r in rows[h]], PANEL_COLUMNS)
    alt = {(tuple(r["panel"]), r["group"], r["half"]): r for r in rows["left out"]}
    T = tabs["counted"]
    pu = undecided_on_pages(truth, pages)
    md = ["# Panels of readers on the truth tokens", "",
          f"Truth tokens: {len(T['gold'])} on {len(T['pids'])} pages, of which {len(held)} are held-out tokens: words several readers agree "
          "on against the truth, some judged truth errors on their crops by an audit that is not finished. The headline columns count "
          "them against the readers; `held out` columns leave them out. Percent; [interval] = 95% bootstrap over pages; `<x` = the larger "
          "of its upper end and the exact binomial one; (k/n) = tokens. Tier 1: at most 0.1% wrong with the upper end at most 0.3%, on all "
          "tokens and on digits; 2: so on all tokens, digits within it on the point; 3: all tokens only; 4: fails. Dev and test together; "
          "panels.csv has each half.", ""]
    for gi, era in enumerate(GROUPS[1:], 1):
        md += [f"## {era}", "", f"Truth tokens {int((T['era'] == gi)[T['page']].sum())}; truth lines left undecided on these pages: "
               f"{100 * pu.get(era, {}).get('share', 0):.1f}%.", "", PANEL_HEAD]
        md += [panel_line(r, alt=alt.get((tuple(r["panel"]), r["group"], r["half"])))
               for r in rows["counted"] if r["group"] == era and r["half"] == "both"] + [""]
    sl = {(x["reader"], x["group"], x["half"]): x for x in singles if x["held_out_tokens"] == "left out"}
    md += ["## Readers alone", "", "| reader | kind | family | era | pages | truth tokens | right % | right %, held out | missing % | digits right % |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for x in singles:
        if x["half"] == "both" and x["held_out_tokens"] == "counted":
            y = sl.get((x["reader"], x["group"], "both"))
            md.append(f"| {x['reader']} | {x['kind']} | {x['family']} | {x['group']} | {x['pages']} | {x['tok']} | {pct(x['right'] / x['tok'])} | "
                      f"{pct(y['right'] / y['tok']) if y and y['tok'] else '-'} | {pct(x['missing'] / x['tok'])} | "
                      f"{pct(x['dright'] / x['dtok']) if x['dtok'] else '-'} |")
    (out_dir / "panels.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return tabs


if __name__ == "__main__":
    from . import arguments
    a = arguments(__doc__, jobs=True)
    run(a.truth, a.bench, a.out, a.jobs)
