"""`gz`: the command line. Each stage is a subcommand; `gz <stage> --help` says what it reads and writes."""
import argparse
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gz", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("manifest", help="build or check data/manifest/issues.csv")
    m.add_argument("action", choices=["build", "summary"])
    m.add_argument("--pdfs", type=Path, help="folder of <FileName>.pdf (for build)")

    f = sub.add_parser("fetch", help="download PDFs (Hugging Face copy by default), checked against the manifest")
    f.add_argument("--dest", type=Path, default=Path("."))
    f.add_argument("--source", choices=["hf", "official"], default="hf")
    f.add_argument("--series", nargs="*", help="series codes, e.g. rm rsm")
    f.add_argument("--years", help="a range, e.g. 1990-2001")
    f.add_argument("--issues", nargs="*", help="issue ids, e.g. rm-1995-012")

    for name, helptext in (("pages", "the page table of every issue"), ("lexicon", "word lists of the typed text"),
                           ("assemble", "every issue's rows of every table"), ("compact", "Parquet tables by year"),
                           ("search", "the full-text search file"),
                           ("summary", "results/corpus: the corpus figures the case study quotes")):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("--root", type=Path, required=True, help="the working folder (see pipeline.py)")
        if name in ("pages", "lexicon", "assemble", "compact"):
            s.add_argument("--jobs", type=int, default=8)
        if name == "assemble":
            s.add_argument("--issues", nargs="*")

    v = sub.add_parser("verify", help="grade pages again from the published tables and compare (see verify.py)")
    v.add_argument("--data", type=Path, required=True, help="folder with <table>/<year>.parquet")
    v.add_argument("--year", type=int, nargs="+", required=True)
    v.add_argument("--limit", type=int, help="the first N read pages of each year")

    a = ap.parse_args(argv)
    if a.cmd == "verify":
        from . import verify
        raise SystemExit(verify.main(a.data, a.year, a.limit))
    if a.cmd in ("pages", "lexicon", "assemble", "compact", "search", "summary"):
        from . import pipeline
        if a.cmd == "pages":
            pipeline.run_pages(a.root, a.jobs)
        elif a.cmd == "lexicon":
            pipeline.run_lexicon(a.root, a.jobs)
        elif a.cmd == "assemble":
            pipeline.run_assemble(a.root, a.jobs, a.issues)
        elif a.cmd == "compact":
            pipeline.run_compact(a.root, a.jobs)
        elif a.cmd == "search":
            pipeline.run_search(a.root)
        else:
            pipeline.run_summary(a.root)
        return
    if a.cmd == "fetch":
        from . import fetch
        years = tuple(int(x) for x in a.years.split("-")) if a.years else None
        if years and len(years) == 1:
            years = (years[0], years[0])
        fetch.run(a.dest, a.source, a.series, years, a.issues)
        return
    if a.cmd == "manifest":
        from . import manifest
        if a.action == "build":
            if not a.pdfs:
                ap.error("manifest build needs --pdfs")
            rows = manifest.build(a.pdfs)
        else:
            rows = manifest.load()
        from collections import Counter
        ok = [r for r in rows if r["status"] == "ok"]
        print(f"{len(rows)} listings: {dict(Counter(r['status'] for r in rows))}")
        print(f"{len(ok)} issues, {sum(int(r['pages']) for r in ok):,} pages, "
              f"{sum(int(r['bytes']) for r in ok) / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
