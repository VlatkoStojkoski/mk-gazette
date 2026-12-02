"""Every benchmark in order: `python -m mkgazette.bench all --truth DIR --bench DIR --out DIR [--jobs N]`.

keying (the truth set's own error), page_score (whole-page readers), panel_score (panels of readers), line_score (line readers on the
crops), grade_score (the grader); each writes its tables (CSV and Markdown) to --out. See bench/__init__.py for the folders.
"""
import argparse
import time
from pathlib import Path

from . import grade_score, keying, line_score, page_score, panel_score


def run_all(truth, bench, out, jobs=1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    steps = [("keying", lambda: keying.run(truth, out)), ("page_score", lambda: page_score.run(truth, bench, out, jobs)),
             ("panel_score", lambda: panel_score.run(truth, bench, out, jobs)), ("line_score", lambda: line_score.run(truth, bench, out)),
             ("grade_score", lambda: grade_score.run(truth, bench, out))]
    res = {}
    for name, step in steps:
        t = time.time()
        res[name] = step()
        print(f"{name:<12} done in {time.time() - t:.1f} s", flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mkgazette.bench", description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["all"])
    ap.add_argument("--truth", type=Path, required=True, help="the truth set's folder (lines.jsonl, held_out_tokens.jsonl)")
    ap.add_argument("--bench", type=Path, required=True, help="the benchmark folder (pages.jsonl, readings/)")
    ap.add_argument("--out", type=Path, required=True, help="where the tables go")
    ap.add_argument("--jobs", type=int, default=1, help="processes for the page and panel scores")
    a = ap.parse_args(argv)
    run_all(a.truth, a.bench, a.out, a.jobs)


if __name__ == "__main__":
    main()
