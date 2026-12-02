"""`gz`: the command line. Each stage is a subcommand; `gz <stage> --help` says what it reads and writes."""
import argparse
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gz", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("manifest", help="build or check data/manifest/issues.csv")
    m.add_argument("action", choices=["build", "summary"])
    m.add_argument("--pdfs", type=Path, help="folder of <FileName>.pdf (for build)")

    a = ap.parse_args(argv)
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
