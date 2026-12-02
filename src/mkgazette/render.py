"""Render: every page that is read from its pixels becomes one upright 200-dpi grey PNG.

What it does
  A page is drawn from its PDF with PyMuPDF at 200 dpi in grey. Tesseract's orientation detection (OSD) then says
  whether the page lies on its side or upside down, and the page is turned upright when OSD is sure enough:
  a quarter turn (90 or 270 degrees) at an orientation confidence of 2 or more, a half turn (180) only at 8 or more.
  A render that comes out black or empty-looking (see `looks_bad`) is drawn again in colour without an alpha
  channel and converted to grey, first at 200 dpi, then at 300 dpi scaled back to the 200-dpi size; the first
  retry that looks right is kept. The PNG is encoded by Pillow with its default settings.

Which pages
  Every page whose class sends it to be read from pixels (`read`) or that looks blank (`blank`); pages whose own
  text layer is used (`layer`) are not rendered. See RENDERED_PATHS.

Inputs
  a PDF file and a 1-based page number
Outputs
  the PNG bytes, and a record:
    pid          f"{sha256[:12]}-{page:04d}"
    sha256, page the PDF's SHA-256 and the page number
    dpi          200
    rotation     degrees the page was turned clockwise to stand upright: 0, 90, 180 or 270
    osd          {"rotate": what OSD proposed, "conf": its orientation confidence}
    size         [width, height] of the stored PNG in pixels
    check        {"mean", "std", "bad"} of the grey values of the first render; with a retry also
                 "first_sha256", "rerender" (one entry per try) and "used" ("rerender" or "original")
    png_sha256, bytes
    secs         wall seconds the render took (not part of the result's identity)

Deterministic: yes; the same machine gives the same PNG on every run. The published renders were made on arm64 with
PyMuPDF 2.1 (MuPDF 1.28.6), Pillow 13.0.0 and Tesseract 5.5.0 (osd 4.1.0); there the PNG is byte-identical to them.
On x86-64 MuPDF's anti-aliasing can differ by one grey level in a few pixels of a page (1 page of 405 in the check).
"""
import hashlib
import io
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

DPI = 200
RENDERED_PATHS = ("read", "blank")
QUARTER_TURN_MIN_CONF = 2.0
HALF_TURN_MIN_CONF = 8.0
OSD_TIMEOUT = 120


def page_id(sha256: str, page: int) -> str:
    return f"{sha256[:12]}-{page:04d}"


def tesseract_env() -> dict:
    """The environment every Tesseract call runs in: one thread per process, nothing else inherited but PATH
    (and TESSDATA_PREFIX when the caller set it, for systems whose models are not in the default place)."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "OMP_THREAD_LIMIT": "1"}
    if os.environ.get("TESSDATA_PREFIX"):
        env["TESSDATA_PREFIX"] = os.environ["TESSDATA_PREFIX"]
    return env


# ---------------------------------------------------------------- drawing
def draw_grey(pdf_path, page: int, dpi: int = DPI):
    """The page as a Pillow grey image, drawn by PyMuPDF in its grey colour space."""
    import pymupdf
    from PIL import Image
    with pymupdf.open(pdf_path) as doc:
        pm = doc[page - 1].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        return Image.frombytes("L", (pm.width, pm.height), pm.samples)


def draw_colour_as_grey(pdf_path, page: int, dpi: int):
    """The retry render: colour without alpha, converted to grey, scaled to the 200-dpi size when drawn finer."""
    import pymupdf
    from PIL import Image
    with pymupdf.open(pdf_path) as doc:
        pm = doc[page - 1].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        im = Image.frombytes("RGB", (pm.width, pm.height), pm.samples).convert("L")
    if dpi != DPI:
        im = im.resize((round(im.width * DPI / dpi), round(im.height * DPI / dpi)), Image.LANCZOS)
    return im


def png_bytes(im) -> bytes:
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


# ---------------------------------------------------------------- orientation
def osd_file(path) -> tuple[int | None, float | None]:
    """Tesseract OSD on an image file: (proposed clockwise turn in degrees, orientation confidence); None where
    Tesseract printed no value (a page with too little text)."""
    out = subprocess.run(["tesseract", str(path), "-", "--psm", "0", "-l", "osd"], check=False, capture_output=True,
                         text=True, timeout=OSD_TIMEOUT, env=tesseract_env()).stdout
    m = re.search(r"Rotate:\s*(\d+)", out)
    c = re.search(r"Orientation confidence:\s*([\d.]+)", out)
    return (int(m.group(1)) if m else None), (float(c.group(1)) if c else None)


def osd(im) -> tuple[int, float]:
    """OSD on a grey image, a missing value read as 0."""
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "page.png"
        im.save(f)
        rotate, conf = osd_file(f)
    return rotate or 0, conf or 0.0


def upright_turn(rotate: int | None, conf: float | None) -> int:
    """The turn applied: OSD's proposal when it is confident enough for that kind of turn, else none."""
    if not rotate or conf is None:
        return 0
    need = QUARTER_TURN_MIN_CONF if rotate in (90, 270) else HALF_TURN_MIN_CONF
    return rotate if conf >= need else 0


def turn(im, rotation: int):
    """Turn clockwise by `rotation` degrees, growing the canvas to fit."""
    return im.rotate(-rotation, expand=True) if rotation else im


# ---------------------------------------------------------------- the check for black or empty renders
def pixel_stats(png: bytes) -> tuple[float, float]:
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(png)).convert("L"), dtype=np.float32)
    return round(float(a.mean()), 2), round(float(a.std()), 2)


def looks_bad(mean: float, std: float) -> bool:
    """Nearly black, nearly flat, or white with almost no ink."""
    return mean < 8 or std < 2 or (mean > 252 and std < 3)


def _retry(pdf_path, page: int, rotation: int, first: bytes, check: dict) -> bytes:
    check["first_sha256"] = hashlib.sha256(first).hexdigest()
    tries, png = [], first
    for dpi in (DPI, 300):
        t = time.time()
        p2 = png_bytes(turn(draw_colour_as_grey(pdf_path, page, dpi), rotation))
        m, s = pixel_stats(p2)
        tries.append({"how": f"rgb_noalpha_{dpi}", "mean": m, "std": s, "bad": looks_bad(m, s),
                      "secs": round(time.time() - t, 2)})
        if not looks_bad(m, s):
            png = p2
            break
    check["rerender"] = tries
    check["used"] = "rerender" if not tries[-1]["bad"] else "original"
    return png


# ---------------------------------------------------------------- one page
def render_page(pdf_path, page: int, sha256: str | None = None, rotation: int | None = None) -> tuple[bytes, dict]:
    """Render one page upright at 200 dpi. `rotation` given skips OSD and uses it as is."""
    t0 = time.time()
    im = draw_grey(pdf_path, page)
    proposed = None
    if rotation is None:
        rotate, conf = osd(im)
        rotation = upright_turn(rotate, conf)
        proposed = {"rotate": rotate, "conf": conf}
    im = turn(im, rotation)
    png = png_bytes(im)
    mean, std = pixel_stats(png)
    check = {"mean": mean, "std": std, "bad": looks_bad(mean, std)}
    if check["bad"]:
        png = _retry(pdf_path, page, rotation, png, check)
        if check["used"] == "rerender":
            im = _open(png)
    sha256 = sha256 or file_sha256(pdf_path)
    info = {"pid": page_id(sha256, page), "sha256": sha256, "page": page, "dpi": DPI, "rotation": rotation,
            "osd": proposed, "size": list(im.size), "check": check, "png_sha256": hashlib.sha256(png).hexdigest(),
            "bytes": len(png), "secs": round(time.time() - t0, 2)}
    return png, info


def _open(png: bytes):
    from PIL import Image
    return Image.open(io.BytesIO(png))


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render_pages(pdf_path, pages, out_dir, sha256: str | None = None):
    """Render the given pages of one PDF into out_dir/<pid>.png; yields each page's record."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sha256 = sha256 or file_sha256(pdf_path)
    for page in pages:
        png, info = render_page(pdf_path, page, sha256)
        (out_dir / f"{info['pid']}.png").write_bytes(png)
        yield info
