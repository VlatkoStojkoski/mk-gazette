"""The page reader: our fine-tuned Qwen3.5-2B reads a whole page image and writes its text, line by line.

What it does
  The model is Qwen/Qwen3.5-2B-Base with a LoRA adapter (r 16, alpha 32) trained on Gazette pages, merged into the weights
  (MODEL_FILES). It runs in vLLM's offline engine (continuous batching: many pages in flight at once, a new request added as
  soon as one finishes). Every answer is judged by the validators (validators.py) against the page's witness, and a retry
  ladder decides what to ask next:

    p1   the whole page: the image shrunk so its long side is at most 1,540 px (Pillow LANCZOS, never enlarged), greedy
         decoding, repetition penalty 1.05, at most 8,192 output tokens. Passes -> read, how "page".
    p2   only when p1 failed on cut, loop or empty (a re-read cannot cure a dropout or a script miss under greedy decoding):
         the whole page again at repetition penalty 1.15. Passes -> read, how "page_retry".
    h1   the page as two halves, top 0-55 % and bottom 45-100 % of the height, each shrunk by the same rule and read at 1.05.
         A half is judged alone (empty, cut, loop, leak). A half failing on cut, loop or empty is read once more at 1.15 (h2).
         When both halves passed, their texts are stitched (`stitch`) and the pair is judged against the page's witness
         (validators.check_pair). Passes -> read, how "halves".
    else unread, with the reason: the checks that fired at each failed step, e.g. "p1:cut,dropout|p2:cut|t1:loop|pair:dropout"
         (p1/p2 the page reads, t1/t2 and b1/b2 the top and bottom halves, pair the stitched pair).

  Runaway guard: every 128 output tokens, a request whose recent text has stopped transcribing is aborted: the last 4,000
  characters hold at most 3 distinct characters (". . . .", "| | |"), or the last 64 non-empty lines are one line with a letter
  or digit. Its stop is "runaway", judged as a cut. The guard changes no text that would pass.

The request
  The model's chat turn with an empty think block (thinking off), exactly TURN; stop tokens <|im_end|> and <|endoftext|>;
  bfloat16; context 12,288 tokens; the image processor's max_pixels 1540 x 1540; seed 0; prefix caching off.

Inputs (PageReader.read_pages)
  pages   a list; each a page image (a PNG path, PNG bytes or a Pillow image) or a dict {"image", "pid", "witness"}.
          The image is the page's 200-dpi render (render.render_page). witness: the page's witness fields
          (validators.witness_fields: witness_words, script_cyr, script_letters); without them the checks that need a witness
          do not fire (dropout, script) or judge loops without one.
Outputs: one record per page, in input order
  pid, status (read | unread), how (page | page_retry | halves | None), reason (None when read), text ("" when unread),
  stop (of the answer kept: stop, or "stop" for a stitched pair), verdicts and fired (of the answer kept, or of the pair),
  pair ({verdicts, fired, passed, stitch} when the halves were stitched and judged, else None),
  attempts[]: step (p1 p2 h1 h2), part (page top bottom), repetition_penalty, image_size [w, h] as sent, input_tokens,
              output_tokens, seconds, first_token_seconds, stop (stop | length | runaway), text, verdicts, fired, passed
  requests, input_tokens, output_tokens (sums over the attempts), prompt_sha256, model_sha256, settings

Deterministic: no. Decoding is greedy, but vLLM batches requests continuously on the GPU in bfloat16, and which requests share
a batch changes the arithmetic, so a page read twice can differ in a few tokens; the ladder's later steps follow from earlier
verdicts. The pure parts (the image shrink, the prompt, the judging, the ladder, the stitch, the guard) are deterministic and
are tested without a GPU. Needs a CUDA GPU with vLLM 0.33.0 (see docs/page-reader.md).
"""
import collections
import concurrent.futures as cf
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path

from . import validators as V

PROMPT = ("Transcribe this page of the Official Gazette of North Macedonia line by line, exactly as printed (Cyrillic and Latin as "
          "printed), one printed line per output line.")
TURN = ("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>" + PROMPT + "<|im_end|>\n<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n")
PROMPT_SHA256 = hashlib.sha256(TURN.encode()).hexdigest()
STOP_TOKENS = ["<|im_end|>", "<|endoftext|>"]
ENGINE = "vllm==0.33.0"
LONG_SIDE = 1540
MAX_PIXELS = 1540 * 1540
MAX_LEN = 12288
MAX_TOKENS = 8192
REP, REP_RETRY = 1.05, 1.15
TOP_END, BOTTOM_START = 0.55, 0.45
RETRY_ON = ("cut", "loop", "empty")
RUNAWAY = {"tail_chars": 4000, "max_distinct": 3, "same_lines": 64, "every_tokens": 128}
LADDER_VERSION = "ladder-1"
STITCH_VERSION = "stitch-1"
PARTS = ("page", "top", "bottom")
MODEL_FILES = {           # name -> (bytes, SHA-256) of the merged model's files
    "chat_template.jinja": (7755, "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"),
    "config.json": (2699, "1bf1f05ad8bf60de3bbaf13301549b37097d9d6c138de4b9678e57c2d3d634b3"),
    "generation_config.json": (116, "e1b6129cc934dbc0a6e8f5fbc279e69cbc50d116a92ceb843db9caa68d40ffd0"),
    "model.safetensors": (4426558864, "11f7614b7d7d4663b9d2d8f585e8b34cc665c337aca08cae980b2229dcb876e0"),
    "processor_config.json": (1221, "9ad79dcc3fc51f5eaa519b43adcb3ff5b748a5a0af959237ad7b68b710b9e041"),
    "tokenizer.json": (19989339, "a5cd9732badce41de57e6efce8302930ded1c1188c5f81feb2bd6c24c4a1941f"),
    "tokenizer_config.json": (1510, "301100baf509775662aa053109b12cc6c250147d7532d2f0dc734b207d196e86"),
}
MODEL_SHA256 = "6f666b299f5050330d8f96e5939063672d6f06d7a582afdf8c0657ba451a0d75"   # model_manifest(...)["sha256"] of those files


def settings():
    """everything besides the page, the prompt and the weights that decides a page's text"""
    return {"image": {"long_side": LONG_SIDE}, "max_pixels": MAX_PIXELS, "max_tokens": MAX_TOKENS, "temperature": 0, "rep": REP,
            "rep_retry": REP_RETRY, "retry_on": list(RETRY_ON), "stop_tokens": STOP_TOKENS, "dtype": "bfloat16", "max_len": MAX_LEN,
            "engine": ENGINE, "runaway": RUNAWAY, "halves": [TOP_END, BOTTOM_START], "stitch": STITCH_VERSION,
            "validators": V.VERSION, "ladder": LADDER_VERSION}


def model_manifest(model_dir):
    """[name, bytes, sha256] of every file under model_dir (sorted) and the SHA-256 of that list as JSON: MODEL_SHA256 for the
    published model"""
    model_dir = Path(model_dir)
    files = []
    for f in sorted(model_dir.rglob("*")):
        if f.is_file():
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 22), b""):
                    h.update(block)
            files.append([str(f.relative_to(model_dir)), f.stat().st_size, h.hexdigest()])
    return {"files": files, "sha256": hashlib.sha256(json.dumps(files).encode()).hexdigest()}


# ---------------------------------------------------------------------------------------------------- the image (pure)
def fit_long(w, h, long_side=LONG_SIDE):
    """the size an image is sent at: shrunk so its long side is at most long_side, never enlarged"""
    m = max(w, h)
    if not long_side or m <= long_side:
        return w, h
    s = long_side / m
    return max(1, round(w * s)), max(1, round(h * s))


def half_box(w, h, part):
    """the crop box of a half page: top 0-55 %, bottom 45-100 % of the height"""
    return (0, 0, w, round(TOP_END * h)) if part == "top" else (0, round(BOTTOM_START * h), w, h)


def open_image(src):
    """a PNG path, PNG bytes or a Pillow image -> a Pillow RGB image"""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    if isinstance(src, Image.Image):
        return src.convert("RGB")
    if isinstance(src, (bytes, bytearray)):
        return Image.open(io.BytesIO(src)).convert("RGB")
    return Image.open(src).convert("RGB")


def page_image(src, part="page"):
    """the image sent for one request: the page or one half of it, shrunk by fit_long"""
    from PIL import Image
    im = open_image(src)
    if part != "page":
        im = im.crop(half_box(im.width, im.height, part))
    w, h = fit_long(im.width, im.height)
    return im if (w, h) == im.size else im.resize((w, h), Image.LANCZOS)


# ---------------------------------------------------------------------------------------------------- judging (pure)
SPACE_RUN = re.compile(r"[ \t]{3,}")
TRAIL_WS = re.compile(r"[ \t]+\n")
BLANK_RUN = re.compile(r"\n{3,}")


def fold_ws(text):
    """white space folded before judging (runs of 3+ spaces to 2, trailing spaces, 3+ newlines to 2); the text kept is not folded"""
    return BLANK_RUN.sub("\n\n", TRAIL_WS.sub("\n", SPACE_RUN.sub("  ", text or "")))


def judge(text, stop, output_tokens, witness, tile=False):
    """the validators on one answer -> (verdicts, fired, passed). A runaway is judged as a cut (stop "length")."""
    w = witness or {}
    v = V.check(fold_ws(text), "length" if stop in ("length", "runaway") else stop, w.get("witness_words"), output_tokens, MAX_TOKENS,
                w.get("script_cyr"), w.get("script_letters"), tile=tile)
    return v, V.fired(v), V.passed(v)


def judge_pair(top, bottom, joined, witness):
    w = witness or {}
    v = V.check_pair(fold_ws(top), fold_ws(bottom), fold_ws(joined), w.get("witness_words"), w.get("script_cyr"), w.get("script_letters"))
    return v, V.fired(v), V.passed(v)


def hard(fired):
    """the fired checks that fail an answer (the `thinking` signal does not)"""
    return [f for f in fired or [] if f != "thinking"]


def runaway(text):
    """True when the answer has stopped transcribing: its tail is one to three marks repeated, or one line again and again"""
    n = RUNAWAY["tail_chars"]
    if len(text) >= n and len(set(text[-n:])) <= RUNAWAY["max_distinct"]:
        return True
    k = RUNAWAY["same_lines"]
    tail = text[-(k * 400):]
    ls = [x.strip() for x in tail.split("\n") if x.strip()]
    if len(ls) > k:                       # the last line may be unfinished: the k before it; a line without a letter or digit
        last = ls[-k - 1:-1]              # (an empty table row, a rule) may be printed that often and does not count
        return len(set(last)) == 1 and bool(re.search(r"[^\W_]", last[0]))
    return False


# ---------------------------------------------------------------------------------------------------- stitch (pure)
def _norm_line(s):
    return re.findall(r"\w+", s.lower())


def _line_sim(a, b):
    wa, wb = _norm_line(a), _norm_line(b)
    if len(wa) < 2 or len(wb) < 2:
        return 1.0 if wa and wa == wb else 0.0
    ca, cb = collections.Counter(wa), collections.Counter(wb)
    return 2 * sum((ca & cb).values()) / (len(wa) + len(wb))


def stitch(top, bottom, window=40, sim=0.6, tail=2):
    """Join the two halves' texts where they overlap. The overlap is a run of lines, starting within the last `window` lines of
    the top and the first `window` of the bottom, whose words match (Dice >= sim) line by line and that reaches to within `tail`
    lines of the top's end; a single matched line needs 4+ words. The longest run wins, then the earliest in the bottom, then
    the latest in the top. The top is kept up to the run and the bottom from it (blank lines dropped). Without an overlap the
    two texts are joined by a blank line. -> (text, {"rule", "matched_lines", ...})"""
    T = [ln for ln in (top or "").split("\n") if ln.strip()]
    B = [ln for ln in (bottom or "").split("\n") if ln.strip()]
    best = None
    for i0 in range(max(0, len(T) - window), len(T)):
        for j0 in range(min(window, len(B))):
            m = 0
            while i0 + m < len(T) and j0 + m < len(B) and _line_sim(T[i0 + m], B[j0 + m]) >= sim:
                m += 1
            if m == 0 or i0 + m < len(T) - tail:
                continue
            if m == 1 and len(_norm_line(T[i0])) < 4:
                continue
            cand = (m, -j0, i0)
            if best is None or cand > best:
                best = cand
    if best is None:
        return (top or "") + "\n\n" + (bottom or ""), {"rule": STITCH_VERSION, "matched_lines": 0, "fallback": True}
    m, j0, i0 = best[0], -best[1], best[2]
    return "\n".join(T[:i0] + B[j0:]), {"rule": STITCH_VERSION, "matched_lines": m, "top_lines_kept": i0, "bottom_from_line": j0,
                                        "top_lines": len(T), "bottom_lines": len(B), "fallback": False}


# ---------------------------------------------------------------------------------------------------- the ladder (pure)
def decide(state):
    """state: {"witness", "attempts": [{"step", "part", "repetition_penalty", "text", "stop", "fired", "passed", ..}], "pair"}
    with no request in flight -> ("ask", [(step, part, repetition_penalty), ..]) or ("final", {status, how, text, reason, ..}).
    Sets state["pair"] when it judges a stitched pair."""
    at = state["attempts"]
    if not at:
        return "ask", [("p1", "page", REP)]
    page = [a for a in at if a["part"] == "page"]
    halves = {p: [a for a in at if a["part"] == p] for p in ("top", "bottom")}
    for a in page:
        if a["passed"]:
            return "final", final_read(state, a["text"], "page" if a["step"] == "p1" else "page_retry", a)
    if not any(halves.values()):
        if len(page) == 1 and set(hard(page[0]["fired"])) & set(RETRY_ON):
            return "ask", [("p2", "page", REP_RETRY)]
        return "ask", [("h1", "top", REP), ("h1", "bottom", REP)]
    ask = []
    for p, xs in halves.items():
        if not xs:
            ask.append(("h1", p, REP))
            continue
        last = xs[-1]
        if last["passed"]:
            continue
        if len(xs) == 1 and set(hard(last["fired"])) & set(RETRY_ON):
            ask.append(("h2", p, REP_RETRY))
            continue
        return "final", final_unread(state)
    if ask:
        return "ask", ask
    top, bottom = halves["top"][-1], halves["bottom"][-1]
    joined, how = stitch(top["text"], bottom["text"])
    v, fired, ok = judge_pair(top["text"], bottom["text"], joined, state.get("witness"))
    state["pair"] = {"verdicts": v, "fired": fired, "passed": ok, "stitch": how}
    if ok:
        return "final", final_read(state, joined, "halves", None)
    return "final", final_unread(state)


def reason(state):
    """the checks that fired at each failed step, in the order the answers came: "p1:cut|p2:loop|t1:loop|pair:dropout" """
    parts = []
    for a in state["attempts"]:
        name = a["step"] if a["part"] == "page" else f"{a['part'][0]}{a['step'][1:]}"
        if not a["passed"]:
            parts.append(f"{name}:{','.join(hard(a['fired'])) or 'failed'}")
    if state.get("pair") and not state["pair"]["passed"]:
        parts.append("pair:" + ",".join(hard(state["pair"]["fired"])))
    return "|".join(parts)


def reason_class(r):
    """an unread reason folded to its last step's checks, for counts: 'p1:cut|p2:cut|t2:loop' -> 'halves:loop'"""
    if not r:
        return None
    step, _, checks = r.split("|")[-1].partition(":")
    where = "pair" if step == "pair" else "halves" if step[:1] in "tb" else "page"
    return f"{where}:{checks}"


def final_read(state, text, how, attempt):
    src = attempt or state["pair"]
    return {"status": "read", "how": how, "text": text, "reason": None, "stop": attempt["stop"] if attempt else "stop",
            "verdicts": src["verdicts"], "fired": src["fired"]}


def final_unread(state):
    return {"status": "unread", "how": None, "text": "", "reason": reason(state), "stop": None, "verdicts": None, "fired": None}


ATTEMPT_FIELDS = ("step", "part", "repetition_penalty", "image_size", "input_tokens", "output_tokens", "seconds", "first_token_seconds",
                  "stop", "text", "verdicts", "fired", "passed")


def page_record(state, final, model_sha256=MODEL_SHA256):
    """the output record of one page"""
    at = [{k: a.get(k) for k in ATTEMPT_FIELDS} for a in state["attempts"]]
    return {"pid": state.get("pid"), **{k: final[k] for k in ("status", "how", "reason", "text", "stop", "verdicts", "fired")},
            "pair": state.get("pair"), "attempts": at, "requests": len(at),
            "input_tokens": sum(a.get("input_tokens") or 0 for a in at), "output_tokens": sum(a.get("output_tokens") or 0 for a in at),
            "prompt_sha256": PROMPT_SHA256, "model_sha256": model_sha256, "settings": settings()}


# ---------------------------------------------------------------------------------------------------- vLLM
class Engine:
    """vLLM's offline engine, driven one step at a time so requests can be added and aborted while others run"""

    def __init__(self, model_dir, max_seqs=160, gpu_memory_utilization=0.90):
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")      # as the corpus pass ran
        import vllm
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import RequestOutputKind
        self.SamplingParams, self.delta = SamplingParams, RequestOutputKind.DELTA
        self.engine_args = dict(model=str(model_dir), revision=None, tokenizer_revision=None, trust_remote_code=False, dtype="bfloat16",
                                max_model_len=MAX_LEN, gpu_memory_utilization=gpu_memory_utilization, limit_mm_per_prompt={"image": 1},
                                seed=0, max_num_seqs=max_seqs, enforce_eager=False, enable_prefix_caching=False, mm_processor_cache_gb=0,
                                mm_processor_kwargs={"max_pixels": MAX_PIXELS}, disable_log_stats=False)
        t0 = time.time()
        self.llm = LLM(**self.engine_args)
        self.engine = self.llm.llm_engine
        tok = self.llm.get_tokenizer()
        self.stop_ids = [i for i in (tok.convert_tokens_to_ids(t) for t in STOP_TOKENS) if isinstance(i, int) and i >= 0]
        self.info = {"vllm": vllm.__version__, "load_seconds": round(time.time() - t0, 1), "stop_ids": self.stop_ids}

    def add(self, rid, image, repetition_penalty):
        sp = self.SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, repetition_penalty=repetition_penalty, ignore_eos=False,
                                 output_kind=self.delta, stop_token_ids=self.stop_ids)
        self.engine.add_request(rid, {"prompt": TURN, "multi_modal_data": {"image": image}}, sp)

    def step(self):
        """-> [(request id, new tokens, new text, finished, finish reason, prompt tokens)]"""
        out = []
        for o in self.engine.step():
            c = o.outputs[0] if o.outputs else None
            ids, text = (c.token_ids or [], c.text or "") if c is not None else ([], "")
            out.append((o.request_id, len(ids), text, bool(o.finished), c.finish_reason if c is not None else None,
                        len(o.prompt_token_ids or [])))
        return out

    def abort(self, rids):
        if rids:
            self.engine.abort_request(list(rids))


def check_model_files(model_dir, hash_weights=True):
    """the model's files against MODEL_FILES (sizes always, SHA-256 of every file when hash_weights) -> list of problems"""
    bad = []
    for name, (size, sha) in MODEL_FILES.items():
        f = Path(model_dir) / name
        if not f.is_file():
            bad.append(f"{name}: missing")
        elif f.stat().st_size != size:
            bad.append(f"{name}: {f.stat().st_size} bytes, expected {size}")
        elif hash_weights or name != "model.safetensors":
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 22), b""):
                    h.update(block)
            if h.hexdigest() != sha:
                bad.append(f"{name}: SHA-256 {h.hexdigest()}, expected {sha}")
    return bad


class PageReader:
    """The page reader on one GPU.

        reader = PageReader("models/page_reader")
        records = reader.read_pages([{"pid": "...", "image": "page.png", "witness": {...}}, ...])

    max_seqs: requests in flight at once (160 on a 24 GB L4); gpu_memory_utilization: vLLM's share of the card.
    Construction checks the model files (hash_weights=False checks the weights' size only) and loads the engine."""

    def __init__(self, model_dir, max_seqs=160, gpu_memory_utilization=0.90, hash_weights=True, log=print):
        bad = check_model_files(model_dir, hash_weights)
        if bad:
            raise ValueError("not the page reader's model files: " + "; ".join(bad))
        self.max_seqs = max_seqs
        self.log = log or (lambda *a: None)
        self.engine = Engine(model_dir, max_seqs, gpu_memory_utilization)
        self.prep = cf.ThreadPoolExecutor(3)          # images are opened and shrunk ahead of their requests

    def read_pages(self, pages):
        """read every page through the ladder; -> one record per page, in input order (module docstring)"""
        states = []
        for k, p in enumerate(pages):
            p = p if isinstance(p, dict) else {"image": p}
            states.append({"pid": p.get("pid", str(k)), "image": p["image"], "witness": p.get("witness"), "attempts": [], "pair": None,
                           "wait": 0, "final": None})
        pending, inflight, seq, t0 = collections.deque(), {}, 0, time.time()

        def queue(k, asks, front=False):
            states[k]["wait"] += len(asks)
            specs = [{"k": k, "step": s, "part": part, "rep": rep} for s, part, rep in asks]
            if front:
                pending.extendleft(reversed(specs))
            else:
                pending.extend(specs)

        def finish(rid, stop):
            r = inflight.pop(rid)
            st = states[r["k"]]
            text, now = "".join(r["parts"]), time.time()
            v, fired, ok = judge(text, stop, r["n_out"], st["witness"], tile=r["part"] != "page")
            st["attempts"].append({"step": r["step"], "part": r["part"], "repetition_penalty": r["rep"], "image_size": r["size"],
                                   "input_tokens": r["n_in"], "output_tokens": r["n_out"], "seconds": round(now - r["t_add"], 2),
                                   "first_token_seconds": round((r["t_first"] or now) - r["t_add"], 2), "stop": stop, "text": text,
                                   "verdicts": v, "fired": fired, "passed": ok})
            st["wait"] -= 1
            if st["wait"] > 0:
                return
            what, x = decide(st)
            if what == "ask":
                queue(r["k"], x, front=True)
            else:
                st["final"] = x

        for k in range(len(states)):
            queue(k, [("p1", "page", REP)])
        while pending or inflight:
            for spec in list(pending)[:self.max_seqs // 2 + 8]:
                if "img" not in spec:
                    spec["img"] = self.prep.submit(page_image, states[spec["k"]]["image"], spec["part"])
            while pending and len(inflight) < self.max_seqs:
                spec = pending.popleft()
                seq += 1
                rid = f"{spec['k']}#{spec['step']}#{spec['part']}#{seq}"
                im = (spec.pop("img", None) or self.prep.submit(page_image, states[spec["k"]]["image"], spec["part"])).result()
                self.engine.add(rid, im, spec["rep"])
                inflight[rid] = {**spec, "t_add": time.time(), "t_first": None, "n_out": 0, "n_in": 0, "parts": [], "size": list(im.size),
                                 "checked": 0}
            for rid, n_new, delta, done, stop, n_in in self.engine.step():
                r = inflight.get(rid)
                if r is None:
                    continue
                if n_new:
                    r["t_first"] = r["t_first"] or time.time()
                    r["n_out"] += n_new
                if delta:
                    r["parts"].append(delta)
                if n_in:
                    r["n_in"] = n_in
                if done:
                    finish(rid, stop)
                elif r["n_out"] - r["checked"] >= RUNAWAY["every_tokens"]:
                    r["checked"] = r["n_out"]
                    if runaway("".join(r["parts"][-4000:])):
                        self.engine.abort([rid])
                        finish(rid, "runaway")
        self.log(f"page reader: {len(states)} pages in {time.time() - t0:.0f} s")
        return [page_record(st, st["final"]) for st in states]
