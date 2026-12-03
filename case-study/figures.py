"""Every figure of the case study, drawn from the result files in this repository.

    python case-study/figures.py            -> case-study/out/*.svg

Inputs: results/bench/*.csv, results/history/readers_joined.csv, results/corpus/*.json|csv.
"""
import csv
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
# the headline figures leave out the truth tokens with no single right answer (see docs/benchmarks.md)
HEADLINE = "left out"
ROOT = HERE.parent
RES = ROOT / "results"
OUT = HERE / "out"
for f in (HERE / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    "font.family": "Inter", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa0aa", "axes.linewidth": 0.6,
    "xtick.color": "#3b4250", "ytick.color": "#3b4250", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "svg.fonttype": "path", "svg.hashsalt": "mk-gazette", "figure.dpi": 100,
})
INK, MUTE, RULE = "#10131a", "#6b7280", "#d9dce2"
OURS, OPEN, HOSTED, CLASSIC = "#0b4f8a", "#7fa7c9", "#c1121f", "#9aa0aa"
KIND = {
    "line_reader": OURS, "page_reader": OURS, "page_reader_4b": OURS, "page_reader_08b": OURS, "tess_ft": OURS,
    "pdf_layer": CLASSIC, "pdf_layer_corrected": CLASSIC, "tesseract": CLASSIC, "tesseract_300": CLASSIC, "indra": CLASSIC,
    "haiku": HOSTED, "kimi-k3": HOSTED, "kimi-k2.5": HOSTED, "qwen3-vl-235b": HOSTED, "sonnet-4.6": HOSTED,
    "mistral-large-3": HOSTED,
}
LABEL = {
    "line_reader": "line reader (ours)", "page_reader": "page reader, 2B (ours)", "page_reader_4b": "page reader, 4B (ours)",
    "page_reader_08b": "page reader, 0.8B (ours)", "tess_ft": "Tesseract fine-tuned (ours)", "pdf_layer": "PDF's own OCR layer",
    "tesseract": "Tesseract", "tesseract_300": "Tesseract, 300 dpi", "indra": "indra-ocr", "haiku": "Claude Haiku 5.5",
    "kimi-k3": "Kimi K3", "kimi-k2.5": "Kimi K2.5", "qwen3-vl-235b": "Qwen3-VL 235B", "sonnet-4.6": "Claude Sonnet 4.6",
    "mistral-large-3": "Mistral Large 3", "dots.mocr": "dots.mocr", "chandra-2": "Chandra 2", "lightonocr-3-4b": "LightOnOCR-3 4B",
    "lightonocr-3-1b": "LightOnOCR-3 1B", "lightonocr-3-0.8b": "LightOnOCR-3 0.8B", "mineru-2.5": "MinerU 2.5",
    "paddleocr-vl-1.6": "PaddleOCR-VL 1.6", "ovisocr2": "OvisOCR2",
}


def rows(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", metadata={"Date": None, "Creator": None})
    plt.close(fig)


def page_readers(era="pooled", half="both"):
    by = "pooled" if era == "pooled" else "era"
    return {r["reader"]: r for r in rows(RES / "bench" / "page_readers.csv")
            if r["held_out_tokens"] == HEADLINE and r["subset"] == "all" and r["set"] == "all" and r["half"] == half
            and r["by"] == by and r["group"] == era}


def fig_readers():
    """Word error of every whole-page reader on the truth pages, both halves, best first."""
    pr = page_readers()
    keep = [k for k in LABEL if k in pr and k != "pdf_layer_corrected"]
    keep.sort(key=lambda k: float(pr[k]["wer_v"]))
    fig, ax = plt.subplots(figsize=(6.3, 0.22 * len(keep) + 0.6))
    y = range(len(keep))[::-1]
    for yi, k in zip(y, keep):
        v, lo, hi = (100 * float(pr[k][f]) for f in ("wer_v", "wer_lo", "wer_hi"))
        c = KIND.get(k, OPEN)
        ax.barh(yi, v, color=c, height=0.62)
        ax.plot([lo, hi], [yi, yi], color=INK, lw=0.6)
        ax.text(hi + 0.25, yi, f"{v:.1f}%", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(list(y), [LABEL[k] for k in keep])
    ax.set_xlabel("words wrong, all truth pages (line: 95% interval)")
    ax.set_xlim(0, max(100 * float(pr[k]["wer_hi"]) for k in keep) + 2.5)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (OURS, OPEN, HOSTED, CLASSIC)]
    ax.legend(handles, ["ours", "open models, one GPU", "hosted models", "classical OCR"], loc="upper right", frameon=False,
              fontsize=7.5)
    save(fig, "readers")


def fig_speed():
    """Open page readers: GPU seconds per page against word error."""
    pr = page_readers()
    sp = {r["reader"]: r for r in rows(RES / "bench" / "speed.csv")}
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    nudge = {"page_reader_4b": (5, 5), "lightonocr-3-4b": (5, -9), "lightonocr-3-1b": (5, 3), "page_reader": (5, -10),
             "mineru-2.5": (5, 3), "dots.mocr": (-38, -10), "chandra-2": (5, 2), "lightonocr-3-0.8b": (-66, -11),
             "paddleocr-vl-1.6": (5, 6), "page_reader_08b": (5, 3), "ovisocr2": (5, 3)}
    for k, s in sp.items():
        if k not in pr or k not in LABEL:
            continue
        x, yv = float(s["gpu_seconds_per_page"]), 100 * float(pr[k]["wer_v"])
        ours = k.startswith("page_reader")
        ax.scatter(x, yv, s=46 if ours else 30, color=OURS if ours else OPEN, zorder=3, edgecolor="white", lw=0.6)
        ax.annotate(LABEL.get(k, k), (x, yv), xytext=nudge.get(k, (5, 3)), textcoords="offset points", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8], ["1 s", "2 s", "4 s", "8 s"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("GPU seconds per page on one NVIDIA L4 (log scale)")
    ax.set_ylabel("words wrong (%)")
    ax.grid(axis="y", color=RULE, lw=0.5)
    save(fig, "speed")


def fig_lines():
    """Line readers on the truth crops of the test half, character error by era."""
    lr = [r for r in rows(RES / "bench" / "line_readers.csv") if r["held_out_tokens"] == HEADLINE]
    eras = [("old_1945_1989", "1945–89"), ("old_1990_2001", "1990–2001"), ("modern_2002on", "2002 on")]
    readers = [("line_reader", "line reader (ours)", OURS), ("tess_ft-psm7", "Tesseract fine-tuned (ours)", OPEN),
               ("macedonian-ocr-v8", "public base model", CLASSIC), ("tesseract-psm7", "Tesseract", "#c7cbd2")]
    val = {}
    for r in lr:
        if r["group"].startswith("test "):       # the line reader was trained on dev-half pages only
            val[(r["reader"], r["group"][5:])] = 100 * float(r["cer_v"])
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    w = 0.2
    for j, (k, name, c) in enumerate(readers):
        xs = [i + (j - 1.5) * w for i in range(len(eras))]
        vs = [val.get((k, e), float("nan")) if not (k.startswith("tess_ft") and e == "modern_2002on") else float("nan")
              for e, _ in eras]            # the fine-tuned Tesseract models cover print up to 2001 only
        ax.bar(xs, vs, width=w * 0.92, color=c, label=name)
        for x, v in zip(xs, vs):
            if v == v:
                ax.text(x, v + 0.3, f"{v:.1f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(eras)), [n for _, n in eras])
    ax.set_ylabel("characters wrong (%)")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
    ax.grid(axis="y", color=RULE, lw=0.5)
    save(fig, "lines")


def fig_joined():
    """Readers in the order they came into use, all scored on the same truth lines (1945-89, test half)."""
    pr = page_readers("old_1945_1989", "test")
    joined = rows(RES / "history" / "readers_joined.csv")
    pts = [(date.fromisoformat(r["joined"]), r["reader"]) for r in joined if r["reader"] in pr and int(pr[r["reader"]]["lines"]) > 100]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    start = date(2026, 10, 26)
    best = None
    for d, k in sorted(pts):
        x = max(d, start)
        v = 100 * float(pr[k]["cer_all_v"])
        best = v if best is None else min(best, v)
        ax.scatter(x, v, s=34, color=KIND.get(k, OPEN), zorder=3, edgecolor="white", lw=0.6)
        off = {"page_reader": (6, 4), "page_reader_4b": (6, -9), "tess_ft": (6, -3), "tesseract_300": (6, -9),
               "pdf_layer": (6, -3)}.get(k, (5, 2))
        ax.annotate(LABEL.get(k, k) + (" (before 1 Nov)" if d < start else ""), (x, v), xytext=off, textcoords="offset points",
                    fontsize=7, color=INK)
    ax.set_ylabel("characters wrong (%)")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    ax.set_xlim(start, date(2026, 12, 9))
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.grid(axis="y", color=RULE, lw=0.5)
    save(fig, "joined")


def fig_grades():
    """The grader on the truth pages: where tokens land, and how often agreed tokens are wrong, by era."""
    g = {(r["era"], r["half"]): r for r in rows(RES / "bench" / "grader.csv") if r["held_out_tokens"] == HEADLINE}
    eras = [("old_1945_1989", "1945–89"), ("old_1990_2001", "1990–2001"), ("modern_2002on", "2002 on")]
    parts = [("agreed", OURS), ("disputed", OPEN), ("single", "#c7cbd2"), ("missing", HOSTED)]
    fig, ax = plt.subplots(figsize=(6.3, 1.7))
    for i, (e, name) in enumerate(eras):
        r = g.get((e, "both"))
        if not r:
            continue
        left = 0
        for p, c in parts:
            v = 100 * float(r.get(f"share:{p}_v") or 0)
            ax.barh(i, v, left=left, color=c, height=0.6)
            if v > 6:
                ax.text(left + v / 2, i, f"{v:.0f}%", va="center", ha="center", fontsize=7, color="white" if c in (OURS, HOSTED) else INK)
            left += v
    ax.set_yticks(range(len(eras)), [n for _, n in eras])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the truth pages' tokens")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in parts], [p for p, _ in parts], ncol=4, frameon=False,
              fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.tick_params(axis="y", length=0)
    save(fig, "grades")


def fig_corpus():
    """Pages per year, by how their text is obtained (needs results/corpus/pages_by_year.csv)."""
    f = RES / "corpus" / "pages_by_year.csv"
    if not f.exists():
        return
    data = rows(f)
    years = [int(r["year"]) for r in data]
    cats = [("born_digital", "typed text (copied exactly)", OURS), ("ocr_layer", "scan with the Gazette's OCR layer", OPEN),
            ("image_only", "picture only", "#c7cbd2"), ("advertisements", "advertisements (left out)", "#f2c4c7")]
    fig, ax = plt.subplots(figsize=(6.3, 2.2))
    bottom = [0] * len(years)
    for k, name, c in cats:
        v = [int(r.get(k) or 0) for r in data]
        ax.bar(years, v, bottom=bottom, color=c, width=0.85, label=name)
        bottom = [b + x for b, x in zip(bottom, v)]
    ax.set_ylabel("pages")
    ax.set_xlim(1944, 2026)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
    ax.grid(axis="y", color=RULE, lw=0.5)
    save(fig, "corpus")


if __name__ == "__main__":
    for f in (fig_readers, fig_speed, fig_lines, fig_joined, fig_grades, fig_corpus):
        f()
    print("figures:", sorted(p.name for p in OUT.glob("*.svg")))
