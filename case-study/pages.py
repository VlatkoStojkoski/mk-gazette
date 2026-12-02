"""The three page images of the case study: the first page of an issue from three eras, from the published PDFs.

    gz fetch --issues nrm-1952-035 rm-1997-020 rsm-2021-054 --dest work
    python case-study/pages.py work            -> case-study/img/<issue>-p1.jpg
"""
import sys
from pathlib import Path

import pymupdf

PAGES = [("nrm-1952-035", 1), ("rm-1997-020", 1), ("rsm-2021-054", 1)]
OUT = Path(__file__).resolve().parent / "img"


def main(root):
    import csv
    man = {r["issue"]: r for r in csv.DictReader(open(Path(__file__).resolve().parents[1] / "data/manifest/issues.csv"))
           if r["status"] == "ok"}
    OUT.mkdir(exist_ok=True)
    for issue, page in PAGES:
        with pymupdf.open(Path(root) / man[issue]["hf_path"]) as doc:
            pix = doc[page - 1].get_pixmap(dpi=110, colorspace=pymupdf.csGRAY)
            pix.save(OUT / f"{issue}-p{page}.jpg", jpg_quality=82)
        print(issue, page)


if __name__ == "__main__":
    main(sys.argv[1])
