"""Line readers on the truth crops: each reader reads every line image of the truth set, and its text is compared with the truth.

What it measures (both sides in the comparison form compare.fold; case counts)
  cer          character edits (Levenshtein) / truth characters, summed over the lines of a group
  wer          word edits / truth words (white-space words)
  digit        truth digit runs not matched by an equal run of the reading once the two rows of runs are aligned
  word         the same over the letter runs
  rare         of the truth letters ѓ ќ ѕ џ љ њ (either case), the share not read as that same letter;  rare_token  the same over the
               letter runs holding one;  rare_false_per_1000_chars  such letters in the reading that are not in the truth
  line_exact   lines read exactly
A line with no reading counts as read empty (every character wrong) and is counted as missing. Lines without a decided truth,
[NO TEXT] lines, lines holding ⍰ and the blind controls are left out; so are lines holding a held-out token.

Intervals: 95% bootstrap over pages (whole pages drawn together: the lines of one page are not independent), 2,000 draws, seed fixed.

Inputs
  truth rows (bench.load_truth) and a reader's reads {line id: text}: readings/lines/<reader>.jsonl rows {id, text}
Outputs
  score() -> {"all": rates, "by": {group: rates}, "missing": n}; rates = {lines, clusters, <rate>: {v, lo, hi, k, n}, by_letter}
  groups are `<half> <era>` or `<half> <stratum>`
Deterministic.
"""
import collections
import re

import numpy as np
from rapidfuzz.distance import Levenshtein

from ..compare import fold, norm
from . import BOOT, BOOT_SEED, era_group, has_truth, year_of

RARE = "ѓќѕџљњ"
TOK = re.compile(r"\d+|[^\W\d_]+", re.U)
RATES = {"cer": ("char_err", "chars"), "wer": ("word_err", "words"), "digit": ("digit_tok_err", "digit_tok"), "word": ("letter_tok_err", "letter_tok"),
         "rare": ("rare_err", "rare"), "rare_token": ("rare_tok_err", "rare_tok"), "rare_false_per_1000_chars": ("rare_false", "chars"),
         "line_exact": ("exact", "lines")}


def line_counts(truth, pred):
    """one line -> the counts every rate is made of"""
    t, p = norm(truth), norm(pred)
    c = collections.Counter(chars=len(t), char_err=Levenshtein.distance(t, p))
    tw, pw = t.split(), p.split()
    c["words"], c["word_err"] = len(tw), Levenshtein.distance(tw, pw)
    tt, pt = TOK.findall(t), TOK.findall(p)
    ok = [False] * len(tt)
    for op in Levenshtein.opcodes(tt, pt):
        if op.tag == "equal":
            for i in range(op.src_start, op.src_end):
                ok[i] = True
    for x, good in zip(tt, ok):
        k = "digit" if x.isdigit() else "letter"
        c[k + "_tok"] += 1
        c[k + "_tok_err"] += not good
        if any(ch.lower() in RARE for ch in x):
            c["rare_tok"] += 1
            c["rare_tok_err"] += not good
    same, pin = [False] * len(t), [False] * len(p)
    for op in Levenshtein.opcodes(t, p):
        if op.tag == "equal":
            for i in range(op.src_start, op.src_end):
                same[i] = True
            for j in range(op.dest_start, op.dest_end):
                pin[j] = True
    for ch, good in zip(t, same):
        low = ch.lower()
        if low in RARE:
            c["rare"] += 1
            c["rare_err"] += not good
            c["rare_" + low] += 1
            c["rare_err_" + low] += not good
    c["rare_false"] = sum(1 for ch, good in zip(p, pin) if ch.lower() in RARE and not good)
    c["exact"] = int(t == p)
    c["lines"] = 1
    return c


def rates(rows, clusters):
    """rows: [Counter per line], clusters: each row's page -> {rate: {v, lo, hi, k, n}} with the bootstrap interval over pages"""
    out = {"lines": len(rows)}
    if not rows:
        return out
    rng = np.random.default_rng(BOOT_SEED)
    cl = sorted(set(clusters))
    out["clusters"] = len(cl)
    ci = {c: i for i, c in enumerate(cl)}
    member = np.zeros((len(cl), len(rows)), dtype=np.float64)          # page x line indicator
    for j, c in enumerate(clusters):
        member[ci[c], j] = 1.0
    draws = np.zeros((BOOT, len(cl)), dtype=np.float64)
    pick = rng.integers(0, len(cl), size=(BOOT, len(cl)))
    for b in range(BOOT):
        draws[b] = np.bincount(pick[b], minlength=len(cl))
    for name, (kk, nn) in RATES.items():
        k = np.array([r[kk] for r in rows], dtype=np.float64)
        n = np.array([r[nn] for r in rows], dtype=np.float64)
        m = 1000.0 if name.endswith("per_1000_chars") else 1.0
        if n.sum() == 0:
            out[name] = {"v": None, "k": int(k.sum()), "n": 0}
            continue
        bk, bn = draws @ (member @ k), draws @ (member @ n)
        b = np.sort(m * bk[bn > 0] / bn[bn > 0])
        out[name] = {"v": round(float(m * k.sum() / n.sum()), 5), "lo": round(float(b[int(0.025 * len(b))]), 5),
                     "hi": round(float(b[min(len(b) - 1, int(0.975 * len(b)))]), 5), "k": int(k.sum()), "n": int(n.sum())}
    out["by_letter"] = {x: {"n": int(sum(r["rare_" + x] for r in rows)), "err": int(sum(r["rare_err_" + x] for r in rows))} for x in RARE}
    for v in out["by_letter"].values():
        v["v"] = round(v["err"] / v["n"], 5) if v["n"] else None
    return out


def truth_lines(truth, held_out=()):
    """truth rows -> the lines a line reader is scored on: {id, text, pid, half, era, stratum}, by id; and the counts left out"""
    held_lines = {i for i, _ in held_out}
    rows, left = [], collections.Counter()
    for r in truth.values():
        if r.get("set") == "control":
            left["blind control"] += 1
        elif r.get("gold") is None:
            left["undecided"] += 1
        elif not has_truth(r):
            left["no text or unreadable"] += 1
        elif r["id"] in held_lines:
            left["holds a held-out token"] += 1
        else:
            rows.append({"id": r["id"], "text": r["gold"], "pid": r["pid"], "half": r["half"], "era": era_group(year_of(r["issue"])),
                         "stratum": r["stratum"]})
    rows.sort(key=lambda r: r["id"])
    return rows, dict(left)


def score(rows, reads, field, form=fold):
    """truth_lines() rows and {line id: text} -> {"all": rates, "by": {field(row): rates}, "missing": n}"""
    by, cl = collections.defaultdict(list), collections.defaultdict(list)
    missing = 0
    for r in rows:
        p = reads.get(r["id"])
        missing += p is None
        c = line_counts(form(r["text"]), form(p) if p else "")
        k = str(field(r))
        by[k].append(c)
        cl[k].append(r["pid"])
    allr = [c for v in by.values() for c in v]
    allc = [x for v in cl.values() for x in v]
    return {"all": rates(allr, allc), "by": {k: rates(v, cl[k]) for k, v in sorted(by.items())}, "missing": missing}


def by_half_era(r):
    return f"{r['half']} {r['era']}"


def by_half_stratum(r):
    return f"{r['half']} {r['stratum']}"


# ---------------------------------------------------------------------------------------------------- output
CSV_COLUMNS = (["reader", "group", "lines", "pages"] + [f"{m}_{x}" for m in RATES for x in ("v", "lo", "hi", "k", "n")])


def flat(reader, group, v):
    out = {"reader": reader, "group": group, "lines": v.get("lines"), "pages": v.get("clusters")}
    for m in RATES:
        x = v.get(m) or {}
        for f in ("v", "lo", "hi", "k", "n"):
            out[f"{m}_{f}"] = x.get(f)
    return out


def table(res, names=None):
    """{reader: score()} -> a Markdown table, one row per reader and group"""
    def f(x):
        return "-" if not x or x.get("v") is None else f"{100 * x['v']:.2f} ({100 * x['lo']:.2f}-{100 * x['hi']:.2f})"
    out = ["| reader | group | lines | CER % | WER % | digit-run % | ѓќѕџљњ-word % (n) | ѓќѕџљњ letters % (n) | exact lines % |",
           "|---|---|---|---|---|---|---|---|---|"]
    for name in names or sorted(res):
        s = res[name]
        for k, v in list(s["by"].items()) + [("all", s["all"])]:
            if not v.get("lines"):
                continue
            rr, rt = v.get("rare") or {}, v.get("rare_token") or {}
            out.append(f"| {name} | {k} | {v['lines']} | {f(v.get('cer'))} | {f(v.get('wer'))} | {f(v.get('digit'))} | {f(rt)} ({rt.get('n', 0)}) | "
                       f"{f(rr)} ({rr.get('n', 0)}) | {'-' if not v.get('line_exact') else format(100 * v['line_exact']['v'], '.1f')} |")
    return "\n".join(out) + "\n"


def run(truth_dir, bench_dir, out_dir):
    """every reader of <bench>/readings/lines/ on the truth crops -> line_readers.csv, line_readers.md; returns {reader: by era}"""
    from pathlib import Path
    from . import load_held_out, load_truth, read_jsonl, write_csv
    truth_dir, out_dir = Path(truth_dir), Path(out_dir)
    truth = load_truth(truth_dir / "lines.jsonl")
    rows, left = truth_lines(truth, load_held_out(truth_dir / "held_out_tokens.jsonl"))
    by_era, by_str, flats = {}, {}, []
    for f in sorted((Path(bench_dir) / "readings" / "lines").glob("*.jsonl")):
        reads = {r["id"]: r["text"] for r in read_jsonl(f)}
        by_era[f.stem], by_str[f.stem] = score(rows, reads, by_half_era), score(rows, reads, by_half_stratum)
        flats += [flat(f.stem, g, v) for g, v in list(by_era[f.stem]["by"].items()) + [("all", by_era[f.stem]["all"])]]
        flats += [flat(f.stem, g, v) for g, v in by_str[f.stem]["by"].items()]
    write_csv(out_dir / "line_readers.csv", flats, CSV_COLUMNS)
    drawn = collections.Counter((r["stratum"], r.get("gold") is None) for r in truth.values() if r.get("set") != "control")
    und = {s: drawn[s, True] / (drawn[s, True] + drawn[s, False]) for s in sorted({s for s, _ in drawn})}
    (out_dir / "line_readers.md").write_text(
        f"# Line readers on the truth crops\n\nTruth lines scored: {len(rows)}; left out: {left}. Share of the drawn lines left undecided, "
        "by stratum: " + ", ".join(f"{s} {100 * v:.1f}%" for s, v in und.items()) + ".\n\n## By half and era\n\n" + table(by_era) +
        "\n## By half and stratum\n\n" + table(by_str), encoding="utf-8")
    return by_era


if __name__ == "__main__":
    from . import arguments
    a = arguments(__doc__)
    run(a.truth, a.bench, a.out)
