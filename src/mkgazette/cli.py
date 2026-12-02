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

    a = ap.parse_args(argv)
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
