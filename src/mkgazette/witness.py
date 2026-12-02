"""Witnesses: the CPU readings kept for every rendered page, made by classical OCR that needs no GPU and no model API.

Four readers, each a "witness" that the grading stage compares with the page readers:

  tesseract      stock Tesseract 5 with the `mkd` (Macedonian) model, page segmentation mode 3, on the upright
                 200-dpi PNG of `render.py`. Words with confidence and box.
  tess_ft        Tesseract fine-tuned per era of print, on the same PNG, for pages printed 1945-2001. Four models,
                 trained on lines of the Gazette itself; their character set adds Љ љ, the em dash and Latin letters,
                 which the stock model cannot write. See TESS_FT_MODELS for which model reads which year.
  tesseract_300  stock Tesseract 5 in an earlier, separate pass at 300 dpi: the page drawn grey at 300 dpi by
                 PyMuPDF, turned upright by OSD with the same rule as render.py, read with `mkd` or `mkd+sqi`
                 (Macedonian and Albanian). The pass's rule was mkd before 2002 and mkd+sqi from 2002, but some of
                 its machines used mkd+sqi throughout, so the language of each page is an input (published per page).
                 Words with confidence and box, and the page text. For image-only pages that OSD did not turn, whose
                 indra text is under 10% Latin letters and that a still earlier pass had read, the reading of that
                 earlier pass was kept: the page drawn by poppler's `pdftoppm` at 300 dpi grey, as it lies, read with
                 `mkd` (see `earlier_reading_applies`, `tesseract_300_pdftoppm`).
  indra          indra-ocr 1.1.2 (ONNX on CPU) on the same 300-dpi upright PNG; its Markdown output.

Inputs
  a PNG (and for tess_ft the year of the issue and a folder holding the four fine-tuned models), or for the 300-dpi
  pass the PDF, the page number and the page's published settings (language; PyMuPDF render or the earlier pdftoppm
  reading).
Outputs (one dict per page and reader)
  words      list of {"text", "conf", "box": [left, top, width, height], "block", "par", "line"}, in Tesseract's
             reading order; boxes are pixels of the image that was read (upright, 200 or 300 dpi)
  text       words joined by a space within a line, lines by a newline (see `text_of`); indra: its Markdown
  model      which Tesseract model read the page (tess_ft, tesseract_300)
  secs       wall seconds; cpu_secs: CPU seconds of the OCR process(es)
  timed_out  true when Tesseract ran past its time limit (no words then)

Deterministic: yes on a given build. Tesseract runs single-threaded per page (OMP_THREAD_LIMIT=1); it and indra-ocr give
the same output on re-run. Tesseract's output depends on the exact binary build, not only its version: other builds
differ in a few uncertain words and in confidences. The published witnesses were made with Ubuntu 26.04's
tesseract-ocr 5.5.0-1build1 (leptonica 1.86.0-1, traineddata 4.1.0-2build1): `tesseract` and `tess_ft` on arm64,
`tesseract_300` on the amd64v3 build, the earlier pdftoppm reading on arm64 (poppler-utils 26.01.0-2ubuntu0.3).
Run in those builds the commands here reproduce the stored readings; indra-ocr's output matched on x86-64 as is.
"""
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .render import draw_grey, file_sha256, osd_file, page_id, tesseract_env, turn, upright_turn

STOCK_LANG = "mkd"
TIMEOUT_200 = 300
TIMEOUT_300 = 900
# the fine-tuned model of each era of print: (last year it reads, model name). The models were trained on the eras
# 1945-59, 1960-69, 1980-90 and 1991-2001; 1970-74 is read by the 1960s model and 1975-79 by the 1980s model.
TESS_FT_MODELS = ((1959, "mkd_ft_1945_1959"), (1974, "mkd_ft_1960_1969"), (1990, "mkd_ft_1980_1990"),
                  (2001, "mkd_ft_1991_2001"))
EARLIER_READING_CLASSES = ("image_only_bd", "image_only_scanned")


# ---------------------------------------------------------------- Tesseract
def _cpu_children() -> float:
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def run(cmd, timeout, env=None):
    """Run one OCR command; returns (stdout or None on timeout, wall seconds, CPU seconds of the child)."""
    t0, c0 = time.time(), _cpu_children()
    try:
        out = subprocess.run(cmd, env=env or tesseract_env(), check=False, capture_output=True, text=True,
                             timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        out = None
    return out, round(time.time() - t0, 2), round(_cpu_children() - c0, 2)


def tsv_words(tsv: str, conf_digits: int | None = None) -> list[dict]:
    """The word rows (level 5) of Tesseract's TSV output that hold more than whitespace."""
    words = []
    for line in tsv.split("\n")[1:]:
        f = line.split("\t")
        if len(f) != 12 or f[0] != "5" or not f[11].strip():
            continue
        conf = float(f[10]) if conf_digits is None else round(float(f[10]), conf_digits)
        words.append({"text": f[11], "conf": conf, "box": [int(f[6]), int(f[7]), int(f[8]), int(f[9])],
                      "block": int(f[2]), "par": int(f[3]), "line": int(f[4])})
    return words


def text_of(words) -> str:
    """Page text of a word list: words joined by " " within a (block, par, line), lines by "\\n", in reading order."""
    lines, cur, key = [], [], None
    for w in words:
        k = (w["block"], w["par"], w["line"])
        if k != key and cur:
            lines.append(" ".join(cur))
            cur = []
        key = k
        cur.append(w["text"])
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines)


def tesseract_words(png_path, lang: str, tessdata_dir=None, timeout: int = TIMEOUT_200) -> dict:
    """Tesseract `--psm 3` TSV on one image, read from stdout: words with unrounded confidences."""
    cmd = ["tesseract", str(png_path), "-", "-l", lang, "--psm", "3"]
    if tessdata_dir:
        cmd += ["--tessdata-dir", str(tessdata_dir)]
    cmd += ["-c", "tessedit_create_tsv=1"]
    out, secs, cpu = run(cmd, timeout)
    words = tsv_words(out) if out is not None else []
    return {"words": words, "secs": secs, "cpu_secs": cpu, "timed_out": out is None}


def tesseract(png_path) -> dict:
    """The `tesseract` witness: stock mkd on the 200-dpi render."""
    r = tesseract_words(png_path, STOCK_LANG)
    return {"model": STOCK_LANG, **r}


def tess_ft_model(year: int) -> str | None:
    """The fine-tuned model that reads a page printed in `year`; None from 2002 on."""
    for last, name in TESS_FT_MODELS:
        if year <= last:
            return name
    return None


def tess_ft(png_path, year: int, model_dir) -> dict | None:
    """The `tess_ft` witness: the era's fine-tuned model on the 200-dpi render; None for pages from 2002 on.
    model_dir holds <model>.traineddata for the four models."""
    name = tess_ft_model(year)
    if name is None:
        return None
    return {"model": name, **tesseract_words(png_path, name, tessdata_dir=model_dir)}


# ---------------------------------------------------------------- the 300-dpi pass
def lang_300(year: int) -> str:
    """The pass's rule: mkd before 2002 (no Albanian was printed then), mkd+sqi from 2002. Some of the pass's
    machines read every page with mkd+sqi; the published per-page settings say which language read each page."""
    return "mkd" if year < 2002 else "mkd+sqi"


def render_300(pdf_path, page: int, png_path) -> dict:
    """The 300-dpi pass's render: grey at 300 dpi, turned upright by OSD, written to png_path.
    Returns {"dpi", "size", "osd": {"rotate", "conf", "applied"}, "secs"}. Unlike render.py, a missing OSD value
    stays None."""
    t0 = time.time()
    im = draw_grey(pdf_path, page, dpi=300)
    size = list(im.size)
    im.save(png_path)
    rotate, conf = osd_file(png_path)
    rotation = upright_turn(rotate, conf)
    if rotation:
        turn(im, rotation).save(png_path)
    return {"dpi": 300, "size": size, "osd": {"rotate": rotate, "conf": conf, "applied": bool(rotation)},
            "secs": round(time.time() - t0, 2)}


def tesseract_300_command(png_path, base, lang: str) -> list[str]:
    """Writes <base>.tsv."""
    return ["tesseract", str(png_path), str(base), "-l", lang, "--psm", "3",
            "-c", "tessedit_create_tsv=1", "-c", "tessedit_create_txt=0"]


def tesseract_300(png_path, lang: str) -> dict:
    """The `tesseract_300` witness on the 300-dpi PNG with the given language (see `lang_300`): TSV written next to a
    temporary base name, confidences to one decimal."""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "page"
        out, secs, cpu = run(tesseract_300_command(png_path, base, lang), TIMEOUT_300,
                             env={**tesseract_env(), "OMP_NUM_THREADS": "1"})
        tsv = base.with_suffix(".tsv")
        words = tsv_words(tsv.read_text(errors="replace"), conf_digits=1) if out is not None and tsv.exists() else []
    return {"model": lang, "words": words, "text": text_of(words), "secs": secs, "cpu_secs": cpu,
            "timed_out": out is None}


def latin_share(text: str) -> float:
    """Share of Latin letters among Latin and Cyrillic letters."""
    cyr = sum(1 for ch in text if "Ѐ" <= ch <= "ӿ")
    lat = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    return lat / (cyr + lat) if cyr + lat else 0.0


def earlier_reading_applies(page_class: str, osd_applied: bool, indra_text: str, in_earlier_pass: bool) -> bool:
    """Whether the 300-dpi pass took the earlier pdftoppm reading (`tesseract_300_pdftoppm`) for this page: an
    image-only page that OSD did not turn, whose indra text is under 10% Latin, and that the earlier pass read."""
    return (in_earlier_pass and page_class in EARLIER_READING_CLASSES and not osd_applied
            and latin_share(indra_text or "") < 0.10)


def pdftoppm_commands(pdf_path, page: int, base) -> tuple[list[str], list[str]]:
    """The earlier reading's two commands: draw <base>.png, then write <base>.txt and <base>.tsv."""
    draw = ["pdftoppm", "-r", "300", "-gray", "-png", "-f", str(page), "-l", str(page), "-singlefile",
            str(pdf_path), str(base)]
    return draw, ["tesseract", f"{base}.png", str(base), "-l", "mkd", "--psm", "3", "txt", "tsv"]


def tesseract_300_pdftoppm(pdf_path, page: int) -> dict:
    """The earlier reading: poppler's pdftoppm draws the page grey at 300 dpi as it lies (not turned), Tesseract mkd
    `--psm 3` writes text and TSV; confidences to one decimal."""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "p"
        draw, read = pdftoppm_commands(pdf_path, page, base)
        subprocess.run(draw, check=True, capture_output=True)
        out, secs, cpu = run(read, TIMEOUT_300)
        tsv = base.with_suffix(".tsv")
        words = tsv_words(tsv.read_text(errors="replace"), conf_digits=1) if out is not None and tsv.exists() else []
    return {"model": "mkd", "render": "pdftoppm 300 dpi grey", "words": words, "text": text_of(words),
            "secs": secs, "cpu_secs": cpu, "timed_out": out is None}


def indra_command() -> str:
    """The indra-ocr command line program of this Python environment."""
    exe = Path(sys.executable).parent / "indra-ocr"
    return str(exe) if exe.exists() else (shutil.which("indra-ocr") or "indra-ocr")


def indra(png_paths, timeout: int = 7200) -> dict:
    """The `indra` witness: indra-ocr's command line program over a batch of PNGs (it uses every core), Markdown
    output. Returns {png stem: text}; a page indra wrote nothing for is missing. Also the batch's wall and CPU
    seconds under the key None."""
    png_paths = [Path(p) for p in png_paths]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "md"
        out.mkdir()
        _, secs, cpu = run([indra_command(), *map(str, png_paths), "--out", str(out)], timeout,
                           env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **_indra_env()})
        texts = {p.stem: (out / f"{p.stem}.md").read_text(errors="replace") for p in png_paths
                 if (out / f"{p.stem}.md").exists()}
    texts[None] = {"secs": secs, "cpu_secs": cpu, "pages": len(png_paths)}
    return texts


def _indra_env() -> dict:
    """What indra-ocr needs from the environment: where Hugging Face keeps the downloaded models, or a local model
    folder."""
    keep = ("HOME", "HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "INDRA_OCR_MODEL_DIR", "XDG_CACHE_HOME")
    return {k: os.environ[k] for k in keep if k in os.environ}


def pass_300(pdf_path, pages, work_dir, settings: dict) -> dict:
    """The whole 300-dpi pass for some pages of one PDF, in its order: render and OSD every page, indra over the
    batch, then Tesseract per page. settings: page -> {"lang": "mkd" | "mkd+sqi", "render": "pymupdf" | "pdftoppm"},
    as published per page ("pdftoppm" marks the pages that kept the earlier reading; `earlier_reading_applies` is
    the rule that chose them). Returns {page: {"render", "indra", "tesseract_300"}}."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    sha = file_sha256(pdf_path)
    out, pngs = {}, {}
    for page in pages:
        png = work_dir / f"{page_id(sha, page)}.png"
        out[page] = {"render": render_300(pdf_path, page, png)}
        pngs[page] = png
    texts = indra(list(pngs.values()))
    for page, png in pngs.items():
        out[page]["indra"] = texts.get(png.stem)
        if settings[page]["render"] == "pdftoppm":
            out[page]["tesseract_300"] = tesseract_300_pdftoppm(pdf_path, page)
        else:
            out[page]["tesseract_300"] = tesseract_300(png, settings[page]["lang"])
        png.unlink()
    return out
