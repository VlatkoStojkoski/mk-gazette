"""Build the case study: figures and numbers from the result files, then the PDF.

    python case-study/build.py        -> case-study.pdf at the repository root
Needs: matplotlib, typst (the Python package), the fonts in case-study/fonts (SIL Open Font License).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    for script in ("figures.py", "quoted.py"):
        subprocess.run([sys.executable, str(HERE / script)], check=True)
    import typst
    typst.compile(str(HERE / "main.typ"), output=str(HERE.parent / "case-study.pdf"), root=str(HERE.parent),
                  font_paths=[str(HERE / "fonts")], ignore_system_fonts=True)
    print("case-study.pdf")


if __name__ == "__main__":
    main()
