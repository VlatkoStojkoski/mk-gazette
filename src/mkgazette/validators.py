"""Validators: checks run in code on every answer of a page reader, which decide whether the answer is kept.

What it does
  A generative page reader can fail in ways that leave plausible text: it stops at its output limit, repeats itself, skips half
  the page, answers in the wrong script, or leaks its own tags. Each answer is checked against the page's witness (counts taken
  from a non-generative reading of the same page, see `witness_fields`). The page reader pass (page_reader.py) keeps an answer
  only when no check fires, and its retry ladder goes by which checks fired.

The checks on one answer (`check`), each a verdict {"name", "fired", "value"}
  empty     no text, or a refusal (stop reason `refusal`, or the text opens with "I can't / I cannot / I am unable"), or under
            20 words where the witness has 50 or more
  cut       the answer stopped at the output limit (stop reason `length` or `max_tokens`), or reached the token cap
  loop      the reader repeats itself. The repetition pattern: one 8-word sequence repeated 6 or more times over a quarter of the
            words, or one line 8 or more times, or 20 or more lines of which under half are distinct (lines without a word of two
            letters, such as table rules, empty cells and dots, do not count as lines). Printed pages repeat themselves too
            (contents lists, empty forms), so the check fires only where the pattern is there AND the repetition is not the
            page's own: 4 or more back-to-back identical copies of one block of words covering a quarter of the answer, or a
            line with letters 8 times in a row; or the answer has over 1.25 x the witness's word count; or there is no witness
            of 50 or more words to tell
  dropout   under 0.85 x the witness's word count where the witness has 50 or more words
  script    the answer's Cyrillic share of letters differs from the script witness's by more than 0.30, with 100 or more letters
            in both; without a script witness it does not fire
  leak      the answer holds a reader-internal tag (`<reasoning`, `<thinking`, `<invoke`, `<budget:`, opening or closing)
  thinking  a signal, never a failure: the answer's usage shows thinking tokens (the page reader has none: always not fired)
  A half page ("tile", tile=True) is judged alone only on what needs no witness: empty (no text or a refusal), cut, loop and
  leak; dropout and script are recorded as not fired with value "pair" and are judged on the two halves together (`check_pair`).

The checks on a pair of halves (`check_pair`), on the two answers joined
  empty, dropout and script as above; loop: a half showed the repetition pattern and the joined text has over 1.25 x the
  witness's word count.

Words (`words`)
  Reader markup is taken out (HTML/OTSL tags, LaTeX wrappers, Markdown table rules, `|`, `**`, headings), words broken at a line
  end are joined, the text is lower-cased and cut into runs of letters and digits; a run of 3 or more single letters is one
  letter-spaced word; Latin look-alike letters inside a word that holds Cyrillic are folded to Cyrillic.

Inputs: an answer's text and stop reason, its output token count, and the page's witness fields. Outputs: lists of verdicts;
`passed` and `fired` read them. The value strings ("v2", "v2: no_script_witness") are the rule names as the published
records carry them. Deterministic; no I/O.
"""
import collections
import re

VERSION = "validators-5"

REFUSAL = re.compile(r"\W*I (can.t|cannot|am unable)")
CYR = re.compile(r"[Ѐ-ӿ]")
LAT = re.compile(r"[A-Za-zÀ-ɏ]")
LETTERS = re.compile(r"[^\W\d_]{2,}")                     # a line with a word of 2+ letters; others are rules, cells, dots, blanks
LEAK = re.compile(r"</?(?:reasoning|thinking|invoke)|</?budget:")
LOOP_REP, LOOP_LINES, LOOP_DISTINCT = 8, 20, 0.5
LOOP_TANDEM, LOOP_TANDEM_MAX_P, LOOP_EXCESS = 4, 200, 1.25
NGRAM, NGRAM_REPEATS = 8, 6
SCRIPT_T = 0.30
EMPTY_WORDS, WITNESS_MIN, DROPOUT = 20, 50, 0.85
SCRIPT_MIN_LETTERS = 100


# ---------------------------------------------------------------------------------------------------- words
TAGS = re.compile(r"<\|[^|>]{0,40}\|>|<\/?(?:t[dhr]|table|thead|tbody|tfoot|caption|colgroup|col|div|span|p|b|i|u|em|strong|sup|sub|br|hr|"
                  r"img|page|fcel|ecel|lcel|ucel|xcel|nl|otsl|ched|rhed|srow|figure|section|header|footer|li|ul|ol|h\d)\b[^>]{0,200}>", re.I)
GROUNDING = re.compile(r"<\|det\|>.*?<\|/det\|>|\[\[\s*\d+(?:\s*,\s*\d+){3}\s*\]\]", re.S)
LOOK_ALIKE = dict(zip("aeopcxykmthbij", "аеорсхукмтнвиј"))


def strip_md(t):
    """Markdown table rules, cell bars, bold marks, headings and `[illegible]` out"""
    t = re.sub(r"^\s*\|?[\s:\-|]+\|\s*$", " ", t, flags=re.M)
    t = t.replace("|", " ")
    return re.sub(r"\*\*|__|^#+\s*|\[illegible\]", " ", t, flags=re.M)


def clean(t):
    """reader markup out: grounding boxes, HTML/OTSL tags, LaTeX wrappers, entities; a line-end hyphen kept on one line joined"""
    t = GROUNDING.sub(" ", t or "")
    t = TAGS.sub(" ", t)
    t = re.sub(r"\\\(|\\\)|\\\[|\\\]|\$\$?|\\text\{|\\mathrm\{|\\textbf\{", " ", t)
    t = t.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return re.sub(r"([а-яѓќѕљњџјѐѝa-zа-я])-[ \t]+(?=[а-яѓќѕљњџјѐѝ])", r"\1", t)


def norm(t):
    t = re.sub(r"-[ \t]*\n\s*", "", strip_md(clean(t)).lower())
    t = re.sub(r"[^0-9a-zа-яѓќѕљњџјѐѝ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def fold(w):
    if any("а" <= c <= "џ" or c in "ѓќѕљњџјѐѝ" for c in w):
        return "".join(LOOK_ALIKE.get(c, c) for c in w)
    return w


def words(text):
    """the normalized words of a text (module docstring)"""
    out, run = [], []
    for w in norm(text or "").split():
        if len(w) == 1 and w.isalpha():
            run.append(w)
            continue
        out += ["".join(run)] if len(run) >= 3 else run
        run = []
        out.append(w)
    out += ["".join(run)] if len(run) >= 3 else run
    return [fold(w) for w in out]


def letters(text):
    """(Cyrillic letters, Latin letters) in a text"""
    return len(CYR.findall(text or "")), len(LAT.findall(text or ""))


def witness_fields(witness_text, script_text=None):
    """The witness fields the checks need, from two non-generative readings of the page:
    witness_text  the page's 200-dpi Tesseract text: `tess_ft` for pages of 2001 and before when it found words, else
                  `tesseract` (witness.text_of of the words) -> witness_words, the count of `words`
    script_text   a reading that writes both scripts: the 300-dpi Tesseract with `mkd+sqi` (`tesseract_300`), or None
                  -> script_cyr (Cyrillic share of its letters, 4 decimals) and script_letters"""
    out = {"witness_words": len(words(witness_text)) if witness_text else None, "script_cyr": None, "script_letters": None}
    if script_text is not None:
        c, l = letters(script_text)
        out["script_cyr"] = round(c / (c + l), 4) if c + l else None
        out["script_letters"] = c + l
    return out


# ---------------------------------------------------------------------------------------------------- loop
def ngram_loop(ws):
    """one 8-word sequence (more than 2 distinct words) repeated 6+ times over a quarter of the words"""
    c = collections.Counter(tuple(ws[i:i + NGRAM]) for i in range(0, max(0, len(ws) - NGRAM)))
    if not c:
        return False
    g, k = c.most_common(1)[0]
    return k >= NGRAM_REPEATS and len(set(g)) > 2 and k * NGRAM > 0.25 * len(ws)


def line_loop(text, letters_only=False):
    ls = [x.strip() for x in (text or "").split("\n") if x.strip()]
    if letters_only:
        ls = [x for x in ls if LETTERS.search(x)]
    if not ls:
        return False
    if max(collections.Counter(ls).values()) >= LOOP_REP:
        return True
    return len(ls) >= LOOP_LINES and len(set(ls)) / len(ls) < LOOP_DISTINCT


def tandem(ws):
    """(copies, block words, words covered) of the longest run of back-to-back identical copies of one block of
    1..LOOP_TANDEM_MAX_P words with more than 2 distinct words"""
    n, best = len(ws), (1, 0, 0)
    for p in range(1, min(LOOP_TANDEM_MAX_P, n // 2) + 1):
        i = 0
        while i + p < n:
            if ws[i] != ws[i + p]:
                i += 1
                continue
            j = i
            while j + p < n and ws[j] == ws[j + p]:
                j += 1
            run = j - i                                   # ws[i:j+p] is a block of p repeated (run + p) / p times
            c = 1 + run // p
            if c >= 2 and len(set(ws[i:i + p])) > 2 and (c, run + p) > best[0::2]:
                best = (c, p, run + p)
            i = j + 1
    return best


def line_tandem(text):
    """the longest run of one line with letters repeated on consecutive non-empty lines"""
    ls = [x.strip() for x in (text or "").split("\n") if x.strip()]
    best, run = 0, 0
    for k, x in enumerate(ls):
        run = run + 1 if k and x == ls[k - 1] and LETTERS.search(x) else 1
        best = max(best, run)
    return best


def loop_verdict(text, ws, witness_words):
    """(fired, value) of the loop check (module docstring)"""
    v2 = bool(ngram_loop(ws)) or line_loop(text)
    pattern = v2 and (bool(ngram_loop(ws)) or line_loop(text, letters_only=True))
    if not pattern:
        return False, {"v2": v2, "pattern": False}
    c, p, cov = tandem(ws)
    lt = line_tandem(text)
    tand = (c >= LOOP_TANDEM and cov >= 0.25 * len(ws)) or lt >= LOOP_REP
    w = witness_words if witness_words is not None and witness_words >= WITNESS_MIN else None
    excess = w is not None and len(ws) > LOOP_EXCESS * w
    why = [k for k, b in (("tandem", tand), ("excess", excess), ("no_witness", w is None)) if b]
    return bool(why), {"v2": v2, "pattern": True, "why": why, "tandem": [c, p, cov], "line_run": lt,
                       "ratio": round(len(ws) / w, 3) if w else None}


# ---------------------------------------------------------------------------------------------------- script and leak
def script_verdict(text, script_cyr, script_letters):
    c, l = letters(text)
    share = c / (c + l) if c + l else None
    enough = c + l >= SCRIPT_MIN_LETTERS and script_letters is not None and script_letters >= SCRIPT_MIN_LETTERS
    fired = bool(share is not None and script_cyr is not None and enough and abs(share - script_cyr) > SCRIPT_T)
    return {"name": "script", "fired": fired, "value": {"cyr": round(share, 4) if share is not None else None, "script_cyr": script_cyr,
                                                        "rule": "v2" if script_cyr is not None else "v2: no_script_witness"}}


def leak_verdict(text):
    """reader-internal tags in the answer; value: the distinct tags found (at most 5)"""
    found = sorted({m.group(0) for m in LEAK.finditer(text or "")})
    return {"name": "leak", "fired": bool(found), "value": found[:5]}


# ---------------------------------------------------------------------------------------------------- the checks
def check(text, stop_reason, witness_words=None, text_tokens=None, text_cap=None, script_cyr=None, script_letters=None, tile=False,
          thinking_tokens=None, requests=1):
    """the verdicts on one answer (a whole page, or a half page with tile=True)"""
    text = text or ""
    ws = words(text)
    n = len(ws)
    ref = float(witness_words or 0)          # a float, as the published verdicts give it (458.0)
    refusal = stop_reason == "refusal" or bool(REFUSAL.match(text))
    blank = (not text.strip()) or refusal
    if tile:
        v = [{"name": "empty", "fired": blank, "value": {"words": n, "refusal": refusal}}]
    else:
        v = [{"name": "empty", "fired": blank or (ref >= WITNESS_MIN and n < EMPTY_WORDS), "value": {"words": n, "refusal": refusal}}]
    v.append({"name": "cut", "fired": stop_reason in ("max_tokens", "length") or (requests or 1) > 1
              or bool(text_cap and text_tokens is not None and text_tokens >= text_cap),
              "value": {"stop_reason": stop_reason, "requests": requests, "text_tokens": text_tokens}})
    lf, lv = loop_verdict(text, ws, witness_words)
    v.append({"name": "loop", "fired": lf, "value": lv})
    if tile:
        v.append({"name": "dropout", "fired": False, "value": "pair"})
        v.append({"name": "script", "fired": False, "value": "pair"})
    else:
        v.append({"name": "dropout", "fired": ref >= WITNESS_MIN and n < DROPOUT * ref,
                  "value": {"words": n, "witness_words": round(ref, 1) if witness_words is not None else None}})
        v.append(script_verdict(text, script_cyr, script_letters))
    v.append(leak_verdict(text))
    v.append({"name": "thinking", "fired": bool(thinking_tokens), "value": thinking_tokens, "signal": True})
    return v


def check_pair(top, bottom, joined, witness_words=None, script_cyr=None, script_letters=None):
    """the two passed halves as one page, on `joined` (their stitched text), against the page's witness"""
    ws = words(joined)
    n = len(ws)
    ref = witness_words or 0
    pattern = any(bool(ngram_loop(words(t))) or line_loop(t, letters_only=True) for t in (top or "", bottom or ""))
    return [{"name": "empty", "fired": ref >= WITNESS_MIN and n < EMPTY_WORDS, "value": {"words": n}},
            {"name": "loop", "fired": pattern and ref >= WITNESS_MIN and n > LOOP_EXCESS * ref,
             "value": {"pattern": pattern, "ratio": round(n / ref, 3) if ref else None}},
            {"name": "dropout", "fired": ref >= WITNESS_MIN and n < DROPOUT * ref, "value": {"words": n, "witness_words": witness_words}},
            script_verdict(joined, script_cyr, script_letters)]


def passed(verdicts):
    """no check fired (signals do not count)"""
    return not any(x["fired"] and not x.get("signal") for x in verdicts)


def fired(verdicts):
    """the names of the checks that fired, signals included"""
    return [x["name"] for x in verdicts if x["fired"]]
