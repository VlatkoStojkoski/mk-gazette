"""The keying of the truth set, and its own error measured on blind control lines.

How the truth was keyed
  Every line crop was typed by two vision models that never saw each other's answer (keyer 1, keyer 2), and by a third (keyer 3)
  only where those two differ. Each call got one crop and nothing else: no other line, no stored reading, no file name, with the
  instructions in SYSTEM and the request PROMPT below, at temperature 0. A line's truth is the text two keyers typed alike in the
  comparison form compare.fold() (NFC, white space as one space, every dash one dash, every double quotation mark one mark, every
  apostrophe one apostrophe, leader dots as three dots, the cell separator and emphasis marks out, look-alike Latin letters as the
  Cyrillic ones); any other difference, a letter, a digit, a comma, is a difference. Where no two keyers agree the line is undecided
  and left out. decide() is that rule.

The keying error
  300 control lines were drawn from born-digital pages, whose text is known exactly from the PDF, rendered at 300 dpi clean and
  made to look scanned, and keyed blind among the real lines (the keyers could not tell them apart). keying_error() compares the
  truth (and each keyer alone) with the known text in the comparison form: character edits (Levenshtein) / characters of the known
  text, lines wrong, and coverage (controls with a decided truth / controls). The truth set ships the controls that survive its cut
  (none from the advertisements part) with their known text in `layer_text`.

Inputs: truth rows (bench.load_truth). Output: a dict (see keying_error). Deterministic; no I/O.
"""
import re

from ..compare import fold, norm

NO_TEXT = "[NO TEXT]"
UNREADABLE = "⍰"            # one character the keyer could not read

KEYERS = {  # who keyed, as recorded with the truth set
    "k1": {"model": "Claude Sonnet 4.6", "model_id": "anthropic.claude-sonnet-4-6", "role": "keys every line"},
    "k2": {"model": "Qwen3-VL 235B A22B", "model_id": "qwen.qwen3-vl-235b-a22b", "role": "keys every line"},
    "k3": {"model": "Kimi K3", "model_id": "moonshotai.kimi-k3", "role": "keys the lines keyers 1 and 2 differ on"},
}
DECIDED_BY = {"k1=k2": "keyers 1 and 2 agree", "k3=k1": "keyer 3 sides with keyer 1", "k3=k2": "keyer 3 sides with keyer 2"}
UNDECIDED = "undecided"

SYSTEM = """You transcribe one printed line from a scan of an official gazette. Most lines are Macedonian in Cyrillic; some are \
Serbo-Croatian in Latin or Cyrillic, Albanian, or another language. Type exactly what is printed on the line, character for character.

Rules:
1. Keep every letter in the script it is printed in. Do not translate, modernise, complete or correct anything. A misprint or an \
old spelling is typed as printed.
2. Keep digits, punctuation, brackets and quotation marks exactly as printed, including a hyphen at the end of the line.
3. One space between words. A word printed with spaces between its letters for emphasis is typed as a normal word.
4. A line of a table: type the content of each cell from left to right, with " | " between cells. Empty cells are skipped. Do \
not type ruling lines, borders or boxes. A row of leader dots is typed as three dots.
5. Subscripts and superscripts are typed as ordinary characters in their place.
6. If slivers of the line above or below show at the edge of the image, ignore them. Transcribe only the one full line.
7. A character you cannot read is typed as ⍰. If the image holds no text at all (a picture, a rule, noise), answer exactly [NO TEXT].

8. Plain text only: no markdown, no asterisks for bold, no comments, no second attempt.

Answer with the transcription only, on a single line, with nothing before or after it."""

PROMPT = "Transcribe this line."


def clean_answer(text):
    """a keyer's raw answer -> its text: bold marks and code fences out, its lines joined by one space, white space normalised"""
    t = (text or "").strip()
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
    if t.startswith("```"):
        t = "\n".join(x for x in t.split("\n") if not x.strip().startswith("```")).strip()
    lines = [x for x in t.split("\n") if x.strip()]
    return norm(lines[0]) if len(lines) == 1 else norm(" ".join(lines)) if lines else ""


def decide(keyers):
    """{k1, k2, k3: raw answer} -> (truth text or None, how it was decided). k1 and k2 must both have answered."""
    t = {k: clean_answer(v) for k, v in keyers.items() if v is not None}
    if "k1" not in t or "k2" not in t:
        return None, UNDECIDED
    f = {k: fold(v) for k, v in t.items()}
    if f["k1"] == f["k2"]:
        return t["k1"], DECIDED_BY["k1=k2"]
    if "k3" in f and f["k3"] in (f["k1"], f["k2"]):
        w = "k1" if f["k3"] == f["k1"] else "k2"
        return t[w], DECIDED_BY["k3=" + w]
    return None, UNDECIDED


def edit_distance(a, b):
    """Levenshtein distance of two strings (unit costs)"""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(pairs):
    """[(known text, typed text)] in the comparison form -> lines, lines wrong, characters, character errors, error rate"""
    chars = sum(len(t) for t, _ in pairs)
    errs = sum(edit_distance(t, g) for t, g in pairs)
    return {"lines": len(pairs), "lines_wrong": sum(t != g for t, g in pairs), "chars": chars, "char_errors": errs,
            "cer": round(errs / chars, 6) if chars else None}


def keying_error(rows):
    """truth rows -> the keying error on the blind controls: {controls, truth: score, coverage, k1, k2, k3: score of one keyer alone,
    wrong: [{id, known, truth}] the controls whose truth is not the known text}"""
    controls = [r for r in rows if r.get("set") == "control" and r.get("layer_text") is not None]
    known = {r["id"]: fold(r["layer_text"]) for r in controls}
    decided = [r for r in controls if r.get("gold") is not None]
    out = {"controls": len(controls), "truth": score([(known[r["id"]], fold(r["gold"])) for r in decided]),
           "coverage": round(len(decided) / len(controls), 4) if controls else None}
    for k in KEYERS:
        pairs = [(known[r["id"]], fold(clean_answer(r["keyers"][k]))) for r in controls if (r.get("keyers") or {}).get(k) is not None]
        if pairs:
            out[k] = score(pairs)
    out["wrong"] = [{"id": r["id"], "known": known[r["id"]], "truth": r["gold"]} for r in decided if known[r["id"]] != fold(r["gold"])]
    return out


def markdown(res):
    """keying_error() -> a short Markdown table"""
    def row(name, s):
        return f"| {name} | {s['lines']} | {s['lines_wrong']} | {s['chars']} | {s['char_errors']} | {100 * s['cer']:.3f} |"
    out = ["| who | control lines | lines wrong | characters | character errors | character error % |", "|---|---|---|---|---|---|",
           row("truth (two keyers agree)", res["truth"])]
    out += [row(f"{k}: {KEYERS[k]['model']} alone", res[k]) for k in KEYERS if k in res]
    return "\n".join(out) + f"\n\nControls: {res['controls']}; with a decided truth: {100 * res['coverage']:.2f}%.\n"


def run(truth_dir, out_dir):
    """the truth set's folder -> keying_error.{csv,md} and truth_undecided.{csv,md} in out_dir; returns keying_error()"""
    from pathlib import Path
    from . import load_truth, undecided_table, write_csv
    out_dir = Path(out_dir)
    truth = load_truth(Path(truth_dir) / "lines.jsonl")
    res = keying_error(list(truth.values()))
    rows = [{"who": "truth", **res["truth"]}] + [{"who": f"{k} {KEYERS[k]['model']}", **res[k]} for k in KEYERS if k in res]
    write_csv(out_dir / "keying_error.csv", rows, ["who", "lines", "lines_wrong", "chars", "char_errors", "cer"])
    (out_dir / "keying_error.md").write_text("# Keying error on the blind controls\n\n" + markdown(res), encoding="utf-8")
    und = undecided_table(truth)
    write_csv(out_dir / "truth_undecided.csv", [{"group": k, **v} for k, v in und.items()], ["group", "lines", "undecided", "share"])
    (out_dir / "truth_undecided.md").write_text(
        "# Truth lines left undecided (no two keyers agree)\n\n| group | lines | undecided | share % |\n|---|---|---|---|\n" +
        "".join(f"| {k} | {v['lines']} | {v['undecided']} | {100 * v['share']:.2f} |\n" for k, v in und.items()), encoding="utf-8")
    return res


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser(description="the keying error on the blind controls")
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print(markdown(run(a.truth, a.out)))
