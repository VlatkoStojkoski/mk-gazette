"""Every number the case study's text quotes, read from the result files: case-study/out/numbers.json.

    python case-study/quoted.py
The text (main.typ) reads this file; no figure in it is typed by hand.
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
# the headline figures leave out the truth tokens with no single right answer (see docs/benchmarks.md)
HEADLINE = "left out"
RES = HERE.parent / "results"
MAN = HERE.parent / "data" / "manifest"


def rows(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pct(x, d=1):
    return f"{100 * float(x):.{d}f}%" if x not in ("", None) else "–"


def main():
    n = {}
    issues = rows(MAN / "issues.csv")
    ok = [r for r in issues if r["status"] == "ok"]
    n["listings"] = f"{len(issues):,}"
    n["issues"] = f"{len(ok):,}"
    n["pages"] = f"{sum(int(r['pages']) for r in ok):,}"
    n["gb"] = f"{sum(int(r['bytes']) for r in ok) / 1e9:.1f}"
    n["years"] = f"{min(int(r['year']) for r in ok)}–{max(int(r['year']) for r in ok)}"

    s = json.loads((RES / "bench" / "summary.json").read_text())
    n["truth_lines"] = f"{s['truth_lines']:,}"
    n["truth_pages"] = str(s["pages"]["pages"])
    n["held_out"] = str(s["held_out_tokens"])
    k = {r["who"]: r for r in rows(RES / "bench" / "keying_error.csv")}
    t = k["truth"]
    n["keying_cer"] = pct(t["cer"], 3)
    n["keying_errors"] = f"{int(t['char_errors'])} in {int(t['chars']):,}"
    n["keying_controls"] = t["lines"]

    pr = {}
    for r in rows(RES / "bench" / "page_readers.csv"):
        if r["subset"] == "all" and r["set"] == "all" and r["half"] == "both" and r["by"] == "pooled":
            pr.setdefault(r["held_out_tokens"], {})[r["reader"]] = r
    n["wer"] = {k: pct(v["wer_v"]) for k, v in pr[HEADLINE].items()}
    n["wer_counted"] = {k: pct(v["wer_v"]) for k, v in pr["counted"].items()}

    n["cer_old"] = {r["reader"]: pct(r["cer_all_v"], 2) for r in rows(RES / "bench" / "page_readers.csv")
                    if r["held_out_tokens"] == HEADLINE and r["subset"] == "all" and r["set"] == "all" and r["half"] == "test"
                    and r["by"] == "era" and r["group"] == "old_1945_1989"}
    sp = {r["reader"]: r for r in rows(RES / "bench" / "speed.csv")}
    n["gpu_s"] = {k: f"{float(v['gpu_seconds_per_page']):.2f}" for k, v in sp.items()}
    n["usd_1000"] = {k: f"${float(v['usd_per_1000_pages']):.2f}" for k, v in sp.items()}

    lr = {}
    for r in rows(RES / "bench" / "line_readers.csv"):
        if r["held_out_tokens"] == HEADLINE and r["group"].startswith("test "):
            lr.setdefault(r["reader"], {})[r["group"][5:]] = pct(r["cer_v"], 2)
    n["line_cer"] = lr

    g = {}
    for r in rows(RES / "bench" / "grader.csv"):
        key = f"{r['held_out_tokens'].replace(' ', '_')}:{r['era']}:{r['half']}"
        g[key] = {"agreed_share": pct(r["share:agreed_v"]), "agreed_error": pct(r["err:agreed_v"], 2),
                  "wrong": f"{int(r['err:agreed_k'])} of {int(r['err:agreed_n']):,}",
                  "upper": pct(r["agreed_error_upper"], 2), "tokens": f"{int(r['tokens']):,}"}
    n["grader"] = g

    pn = {}
    for r in rows(RES / "bench" / "panels.csv"):
        if r["half"] == "both":
            pn.setdefault(r["held_out_tokens"].replace(" ", "_"), {})[f"{r['group']}|{r['panel']}"] = {
                "coverage": pct(r["coverage"]), "error": pct(r["error"], 2), "wrong": f"{r['agreed_wrong']} of {int(r['agreed'] or 0):,}",
                "upper": pct(r["error_upper"], 2)}
    n["panels"] = pn

    cs = json.loads((RES / "corpus" / "summary.json").read_text())
    pic = sum(v for k, v in cs["pages_by_stratum"].items() if k in ("old_1945_1989", "old_1990_2001", "modern_image"))
    n["picture_pages"] = f"{pic:,}"
    n["picture_share"] = f"{round(100 * pic / cs['pages'])}%"
    n["ads_pages"] = f"{cs['pages_by_kind']['advertisements']:,}"
    n["l4_hours"] = {k: f"{round(pic * float(v['gpu_seconds_per_page']) / 3600, -1):,.0f}" for k, v in sp.items()}
    n["corpus"] = corpus_numbers(cs, pic, float(sp["page_reader"]["gpu_seconds_per_page"])) if "tokens" in cs else None
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "numbers.json").write_text(json.dumps(n, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    print("numbers:", len(json.dumps(n)), "bytes")


def corpus_numbers(cs, picture_pages, page_reader_s):
    """The corpus section's figures, from the store summary (gz summary)."""
    g = cs["tokens_by_stratum_and_grade"]
    by = {}
    for s in ("born_digital", "old_1945_1989", "old_1990_2001", "modern_image"):
        t = {k.split("|")[1]: v for k, v in g.items() if k.split("|")[0] == s}
        tot = sum(t.values())
        by[s] = {"tokens": f"{tot:,}", "tokens_m": f"{tot / 1e6:.1f}",
                 **{k: f"{100 * t.get(k, 0) / tot:.1f}%" if tot else "-" for k in ("exact", "agreed", "disputed", "single", "unread")}}
    rd, src = cs["pages_read_by_reader"], cs["pages_by_text_source"]
    graded = src.get("graded", 0)
    rest = graded - rd.get("page_reader", 0)
    return {"tokens": f"{cs['tokens']:,}", "tokens_m": f"{cs['tokens'] / 1e6:.0f}", "by": by,
            "graded_pages": f"{graded:,}", "layer_pages": f"{src.get('pdf_layer', 0):,}",
            "readers": {k: f"{v:,}" for k, v in rd.items()},
            "without_page_reader": f"{rest:,}", "rest_l4_hours": f"{round(rest * page_reader_s / 3600, -1):,.0f}"}


if __name__ == "__main__":
    main()
