"""The line reader: our CTC model reads every text line of a page image, one crop at a time.

What it does
  For one page: Tesseract's lines (lines.page_lines) are cut as 300-dpi crops (lines.cut_page) and each crop is read by the line
  reader, a PP-OCRv5 mobile recogniser (PPLCNetV3 backbone, SVTR neck, CTC head, input height 48) fine-tuned from
  mjurukov/macedonian-ocr-v8 on Gazette lines. Every line of the page is kept, in Tesseract's reading order, also those whose
  `verdict` says they are not one printed line, so a later stage can leave them out. A crop under 8 px high or 16 px wide is not
  read (`skip: tiny`).

The reading
  Paddle Inference on the CPU, oneDNN on, one thread, one line per call. The crop is resized to height 48 (bilinear, width by
  aspect, at least 16 px), padded on the right with white to a multiple of 8, scaled to [-1, 1] and repeated to three channels.
  The model emits one softmax over 205 classes per 8 px column ("frame"); class 0 is the CTC blank. The text is the best class of
  each frame with runs collapsed and blanks dropped. Each character has
    conf         the highest probability of its class over the run of frames that emitted it, in per mille (0-1000)
    start_frame  the frame where that run starts; the character's x in the crop is about start_frame * 8 * crop_width / width_48

Inputs (read_page)
  pid, sha256, page   the page's key: the PDF's SHA-256 and the 1-based page number (pid = sha256[:12]-page)
  tesseract           stock Tesseract's result on the 200-dpi render: {"words": [[text, conf, left, top, width, height, block, par,
                      line], ...], "timeout": bool}, or None when there is none
  size                (width, height) of the 200-dpi render
  render200           the 200-dpi render, a 2-D uint8 array, or None
  pdf_path, rotation  the PDF and the rotation (degrees clockwise) the render was turned by; rgb as for lines.render_300
  reader              a LineReader

Output: one record per page
  pid, sha256, page, rotation, render_size, pdf_bytes, crop_from_pdf, version
  status          ok, or a typed gap: no_tesseract (no Tesseract result for the page), tesseract_mismatch (the result is of another
                  image), tesseract_timeout, no_lines (Tesseract found no word), no_image (neither the PDF page nor the render could be
                  had), page_error (anything else raised; `error` holds the message)
  skew            degrees the page was turned to make its lines level (0.0 when it was not)
  text            the page's reading: each read line's text stripped, empty ones left out, one per line
  tesseract_lines, lines_read, skipped {reason: n}, sources {pdf300|render200: n lines read}, seconds {lines, cut, read, rest}
  flags           upright (lines that stand upright), sideways (half or more of at least 5 lines are upright: print set sideways
                  that the render's rotation did not turn), gap_lines (lines with a wide gap: rows of a table)
  lines[]         id ("<pid>-<order:04d>"), order, tesseract_key [block, par, line], verdict, box_200, level_box_200, words,
                  word_height, wide_gaps, source, rect_300 (the crop on the 300-dpi image), box_300, ncc, ncc_pdf, note, width,
                  height, text, conf[], start_frame[], width_48, skip (tiny|error, with text None)

Deterministic for one CPU build: the reading is an argmax on one thread. oneDNN picks kernels by CPU instruction set, so another
CPU family can move a confidence by a per mille and, rarely, a character (see the stage report).
"""
import collections
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import lines as L

VERSION = "line_reader-1"
HEIGHT = 48
FRAME_PX = 8
TINY = (8, 16)            # a crop under this many px high or wide is not read
SIDEWAYS = (0.5, 5)       # share of upright lines, and the least number of lines, that flag a page as sideways
MODEL_FILES = {           # SHA-256 of the files the reader loads
    "model.json": "cafc6bdc6f0410972367dc92e156612003ed79dabd3f40fcad494133d3c2aab6",
    "model.pdiparams": "e4c2229a5727de032bc1a6a910b218c39d65be17db272c876fa61e9befaca640",
    "charset.json": "843fb8417086b5844e59359077b5f596e5573f1ebdbe91afa7ca7e93c38f9a30",
}
GAPS = ("no_tesseract", "tesseract_mismatch", "tesseract_timeout", "no_lines", "no_image", "page_error")


# ---------------------------------------------------------------- characters and frames (pure)
class Charset:
    """class 0 is the CTC blank; class i + 1 is chars[i]"""

    def __init__(self, chars):
        self.chars = list(chars)

    def decode(self, best):
        out, prev = [], 0
        for i in best:
            if i != prev and i != 0:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)


def char_conf(probs, best):
    """probs [T, C] (softmax), best [T] (argmax) -> (confidence per character in per mille, frame where each character's run
    starts), for exactly the characters Charset.decode emits"""
    conf, fx, prev = [], [], 0
    for t, i in enumerate(best):
        i = int(i)
        if i != 0 and i != prev:
            conf.append(float(probs[t][i]))
            fx.append(t)
        elif i != 0 and i == prev:
            conf[-1] = max(conf[-1], float(probs[t][i]))
        prev = i
    return [int(round(1000 * c)) for c in conf], fx


def prep(gray):
    """uint8 [h, w] crop -> uint8 [48, w'] (bilinear, width by aspect, at least 16)"""
    h, w = gray.shape
    w2 = max(16, int(math.ceil(w * HEIGHT / max(1, h))))
    return np.asarray(Image.fromarray(gray).resize((w2, HEIGHT), Image.BILINEAR), dtype="uint8")


def to_batch(ims):
    """uint8 [48, w] list -> uint8 [B, 48, W], padded on the right with white, W a multiple of 8"""
    wmax = int(math.ceil(max(i.shape[1] for i in ims) / float(FRAME_PX)) * FRAME_PX)
    x = np.full((len(ims), HEIGHT, wmax), 255, dtype="uint8")
    for j, i in enumerate(ims):
        x[j, :, :i.shape[1]] = i
    return x


def to_net(x):
    """uint8 [B, 48, W] -> float32 [B, 3, 48, W] in [-1, 1]"""
    x = (x.astype("float32") / 255.0 - 0.5) / 0.5
    return np.repeat(x[:, None], 3, axis=1)


# ---------------------------------------------------------------- the model
def check_model(model_dir):
    """raise when a model file is missing or is not the one MODEL_FILES names"""
    for name, want in MODEL_FILES.items():
        got = hashlib.sha256((Path(model_dir) / name).read_bytes()).hexdigest()
        if got != want:
            raise ValueError(f"{name}: sha256 {got} is not the line reader's {want}")


class LineReader:
    """the model through Paddle Inference on the CPU (oneDNN on, `threads` threads), built once per process"""

    def __init__(self, model_dir, threads=1, check=True):
        from paddle import inference as pi
        md = Path(model_dir)
        if check:
            check_model(md)
        self.charset = Charset(json.loads((md / "charset.json").read_text(encoding="utf-8")))
        cfg = pi.Config(str(md / "model.json"), str(md / "model.pdiparams"))
        cfg.disable_gpu()
        cfg.set_cpu_math_library_num_threads(threads)
        cfg.enable_mkldnn()
        cfg.disable_glog_info()
        self.pred = pi.create_predictor(cfg)
        self.inp = self.pred.get_input_handle(self.pred.get_input_names()[0])
        self.out = self.pred.get_output_names()[0]

    def probs(self, gray):
        """uint8 [h, w] crop -> (softmax [T, C] over the crop's own frames, width at height 48)"""
        im = prep(gray)
        x = to_net(to_batch([im]))
        self.inp.reshape(list(x.shape))
        self.inp.copy_from_cpu(x)
        self.pred.run()
        p = self.pred.get_output_handle(self.out).copy_to_cpu()[0]
        return p[:int(math.ceil(im.shape[1] / float(FRAME_PX)))], int(im.shape[1])

    def read(self, gray):
        """uint8 [h, w] crop -> (text, conf per mille per character, start frame per character, width at height 48)"""
        p, w48 = self.probs(gray)
        best = p.argmax(-1)
        conf, fx = char_conf(p, best)
        return self.charset.decode(best.tolist()), conf, fx, w48


# ---------------------------------------------------------------- one page
def gap_of(tesseract, image_sha256=None):
    """the typed gap of a page before any image is touched, or None. image_sha256: when given, (the render's SHA-256, the SHA-256
    of the image Tesseract read): a difference is tesseract_mismatch"""
    if tesseract is None:
        return "no_tesseract"
    if image_sha256 is not None and image_sha256[0] != image_sha256[1]:
        return "tesseract_mismatch"
    if tesseract.get("timeout"):
        return "tesseract_timeout"
    if not any((w[0] or "").strip() for w in (tesseract.get("words") or [])):
        return "no_lines"
    return None


def page_text(lines):
    """each line's text stripped, empty ones left out, one per line"""
    return "\n".join(t for t in ((x.get("text") or "").strip() for x in lines) if t)


def flags_of(lines):
    up = sum(1 for x in lines if x.get("verdict") == "upright")
    return {"upright": up, "sideways": len(lines) >= SIDEWAYS[1] and up >= SIDEWAYS[0] * len(lines),
            "gap_lines": sum(1 for x in lines if x.get("wide_gaps"))}


def line_record(pid, line, deg, words, size, info):
    """the fields of one line before it is read"""
    out = {"id": f"{pid}-{line['order']:04d}", "order": line["order"], "tesseract_key": line["key"], "verdict": line["verdict"],
           "box_200": line["box"], "level_box_200": line["level_box"], "words": line["words"], "word_height": line["word_height"],
           "wide_gaps": L.wide_gaps(words, size, deg), "source": info.get("source"), "rect_300": info.get("rect"),
           "box_300": info.get("box300"), "ncc": info.get("ncc"), "width": info.get("width"), "height": info.get("height")}
    for k in ("ncc_pdf", "note", "error"):
        if info.get(k) is not None:
            out[k] = info[k]
    return out


def read_page(pid, sha256, page, tesseract, size, render200, reader, pdf_path=None, rotation=0, rgb=False, pdf_bytes=None,
              image_sha256=None):
    """one page -> its record (see the module text). pdf_bytes defaults to the PDF file's size."""
    if pdf_path is not None and pdf_bytes is None:
        pdf_bytes = L.pdf_size(pdf_path)
    rec = {"pid": pid, "sha256": sha256, "page": int(page), "rotation": rotation, "render_size": list(size), "pdf_bytes": pdf_bytes,
           "crop_from_pdf": pdf_path is not None and L.use_pdf(pdf_bytes), "version": VERSION}
    empty = {"lines": [], "text": "", "tesseract_lines": 0, "lines_read": 0}
    t0 = time.time()
    gap = gap_of(tesseract, image_sha256)
    if gap:
        return {**rec, "status": gap, **empty}
    try:
        words = tesseract.get("words")
        lines, deg = L.page_lines(words, size)
        by_key = L.group_words(words)
        t1 = time.time()
        crops = L.cut_page(lines, deg, size, render200, pdf_path, page, rotation, rgb, pdf_bytes)
        t2 = time.time()
        if all(c is None and "error" in info for c, info in crops):
            return {**rec, "status": "no_image", **empty, "error": crops[0][1]["error"], "tesseract_lines": len(lines),
                    "seconds": {"lines": round(t1 - t0, 3), "cut": round(t2 - t1, 3)}}
        out, sources, t_read = [], collections.Counter(), 0.0
        for line, (c, info) in zip(lines, crops):
            ln = line_record(pid, line, deg, by_key.get(tuple(line["key"]), []), size, info)
            if c is None or info.get("height", 0) < TINY[0] or info.get("width", 0) < TINY[1]:
                ln.update(skip="error" if c is None else "tiny", text=None)
            else:
                t3 = time.time()
                text, conf, fx, w48 = reader.read(c)
                t_read += time.time() - t3
                ln.update(text=text, conf=conf, start_frame=fx, width_48=w48)
                sources[info.get("source")] += 1
            out.append(ln)
        return {**rec, "status": "ok", "skew": deg, "lines": out, "text": page_text(out), "tesseract_lines": len(lines),
                "lines_read": sum(1 for x in out if x.get("text") is not None),
                "skipped": dict(collections.Counter(x["skip"] for x in out if x.get("skip"))), "sources": dict(sources),
                "flags": flags_of(out),
                "seconds": {"lines": round(t1 - t0, 3), "cut": round(t2 - t1, 3), "read": round(t_read, 3),
                            "rest": round(time.time() - t2 - t_read, 3)}}
    except Exception as e:  # noqa: BLE001 - one odd page must not stop a run; it is a typed gap with its message
        return {**rec, "status": "page_error", **empty, "tesseract_lines": None, "error": f"{type(e).__name__}: {str(e)[:300]}"}


def decode_png(body):
    """PNG bytes of a render -> 2-D uint8 array (grey)"""
    import io
    return np.asarray(Image.open(io.BytesIO(body)).convert("L"))
