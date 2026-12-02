"""The page reader without a GPU: prompt, image shrink, judging, ladder, stitch, runaway guard, and the read loop driven by a
stand-in for vLLM's engine."""
import collections
import hashlib
import io
import random

import pytest
from PIL import Image

from mkgazette import page_reader as PR
from mkgazette import validators as V

WORDS = ("закон член став точка одлука влада собрание република министерство членот согласно одредбите на за во со од се "
         "година број службен весник рок денот објавувањето примена донесување орган надлежен право обврска постапка "
         "управа решение услови начин корисник средства буџет плата износ денари сметка општина град").split()


def text(lines=30, seed=1):
    rng = random.Random(seed)
    return "\n".join(" ".join(rng.choice(WORDS) for _ in range(8)) + f" {k}." for k in range(lines))


TEXT = text()
WIT = {"witness_words": len(V.words(TEXT))}


def att(step, part, passed, fired=(), t=TEXT, stop="stop"):
    return {"step": step, "part": part, "repetition_penalty": PR.REP, "text": t, "stop": stop, "fired": list(fired), "passed": passed,
            "verdicts": [{"name": f, "fired": True, "value": None} for f in fired]}


def st(*atts, witness=None):
    return {"witness": witness or WIT, "attempts": list(atts), "pair": None}


# ---------------------------------------------------------------------------------------------------- prompt and settings
def test_turn_and_its_hash():
    assert PR.TURN.startswith("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Transcribe this page")
    assert PR.TURN.endswith("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert PR.PROMPT_SHA256 == hashlib.sha256(PR.TURN.encode()).hexdigest()
    assert PR.PROMPT_SHA256 == "31f0c16a7bad17fbbc5ae0efed391fda5849fe6cf0ace76cdaed52d15eca31e4"


def test_settings():
    s = PR.settings()
    assert s["max_tokens"] == 8192 and s["image"] == {"long_side": 1540} and s["max_pixels"] == 1540 * 1540
    assert (s["rep"], s["rep_retry"], s["halves"]) == (1.05, 1.15, [0.55, 0.45])
    assert s["validators"] == V.VERSION


def test_model_manifest_of_the_published_files(tmp_path):
    import json
    files = [[n, size, sha] for n, (size, sha) in sorted(PR.MODEL_FILES.items())]
    assert hashlib.sha256(json.dumps(files).encode()).hexdigest() == PR.MODEL_SHA256
    (tmp_path / "a.json").write_bytes(b"{}")
    m = PR.model_manifest(tmp_path)
    assert m["files"] == [["a.json", 2, hashlib.sha256(b"{}").hexdigest()]]
    assert "config.json: missing" in PR.check_model_files(tmp_path)


# ---------------------------------------------------------------------------------------------------- image
def test_fit_long_never_enlarges():
    assert PR.fit_long(1654, 2339) == (1089, 1540)
    assert PR.fit_long(2339, 1654) == (1540, 1089)
    assert PR.fit_long(1000, 1200) == (1000, 1200)


def test_half_boxes():
    assert PR.half_box(1654, 2339, "top") == (0, 0, 1654, 1286)
    assert PR.half_box(1654, 2339, "bottom") == (0, 1053, 1654, 2339)


def test_page_image_from_png_bytes_and_halves():
    buf = io.BytesIO()
    Image.new("L", (1654, 2339), 255).save(buf, "PNG")
    png = buf.getvalue()
    assert PR.page_image(png).size == (1089, 1540) and PR.page_image(png).mode == "RGB"
    assert PR.page_image(png, "top").size == PR.fit_long(1654, 1286)
    assert PR.page_image(Image.open(io.BytesIO(png)), "bottom").size == PR.fit_long(1654, 2339 - 1053)


# ---------------------------------------------------------------------------------------------------- judging
def test_runaway_is_judged_as_a_cut():
    v, fired, ok = PR.judge(TEXT, "runaway", 900, WIT)
    assert "cut" in fired and not ok
    assert PR.judge(TEXT, "stop", 900, WIT)[2]
    assert PR.judge(TEXT, "stop", 900, {"witness_words": 2000})[1] == ["dropout"]


def test_white_space_folded_before_judging_only():
    assert PR.fold_ws("а    б  \n\n\n\nв") == "а  б\n\nв"


# ---------------------------------------------------------------------------------------------------- ladder
def test_first_request_and_first_pass():
    assert PR.decide(st()) == ("ask", [("p1", "page", PR.REP)])
    what, fin = PR.decide(st(att("p1", "page", True)))
    assert (what, fin["status"], fin["how"], fin["text"]) == ("final", "read", "page", TEXT)


def test_cut_loop_empty_retry_once_at_higher_penalty():
    for f in (["cut"], ["loop"], ["empty", "cut", "dropout"], ["cut", "thinking"]):
        assert PR.decide(st(att("p1", "page", False, f))) == ("ask", [("p2", "page", PR.REP_RETRY)])
    what, fin = PR.decide(st(att("p1", "page", False, ["cut"]), att("p2", "page", True)))
    assert (fin["status"], fin["how"]) == ("read", "page_retry")


def test_dropout_script_leak_go_to_halves():
    for f in (["dropout"], ["script"], ["leak"]):
        assert PR.decide(st(att("p1", "page", False, f))) == ("ask", [("h1", "top", PR.REP), ("h1", "bottom", PR.REP)])
    assert PR.decide(st(att("p1", "page", False, ["cut"]), att("p2", "page", False, ["cut"]))) == \
        ("ask", [("h1", "top", PR.REP), ("h1", "bottom", PR.REP)])


def test_half_retry_then_unread_with_reason():
    base = [att("p1", "page", False, ["cut"]), att("p2", "page", False, ["loop"])]
    assert PR.decide(st(*base, att("h1", "top", False, ["loop"]), att("h1", "bottom", True))) == \
        ("ask", [("h2", "top", PR.REP_RETRY)])
    what, fin = PR.decide(st(*base, att("h1", "top", False, ["loop"]), att("h1", "bottom", True), att("h2", "top", False, ["cut"])))
    assert (what, fin["status"], fin["text"], fin["reason"]) == ("final", "unread", "", "p1:cut|p2:loop|t1:loop|t2:cut")
    assert PR.reason_class(fin["reason"]) == "halves:cut"
    what, fin = PR.decide(st(att("p1", "page", False, ["dropout"]), att("h1", "top", True), att("h1", "bottom", False, ["leak"])))
    assert (fin["status"], fin["reason"]) == ("unread", "p1:dropout|b1:leak")


def test_halves_stitched_and_judged_as_a_pair():
    lines = TEXT.split("\n")
    top, bottom = "\n".join(lines[:18]), "\n".join(lines[14:])
    s = st(att("p1", "page", False, ["dropout"]), att("h1", "top", True, t=top), att("h1", "bottom", True, t=bottom))
    what, fin = PR.decide(s)
    assert (fin["status"], fin["how"], fin["text"], fin["stop"]) == ("read", "halves", TEXT, "stop")
    assert not s["pair"]["stitch"]["fallback"] and s["pair"]["stitch"]["matched_lines"] == 4
    s = st(att("p1", "page", False, ["dropout"]), att("h1", "top", True, t=top), att("h1", "bottom", True, t=bottom),
           witness={"witness_words": 2000})
    what, fin = PR.decide(s)
    assert (fin["status"], fin["reason"], PR.reason_class(fin["reason"])) == ("unread", "p1:dropout|pair:dropout", "pair:dropout")


def test_one_half_pending_asks_only_for_it():
    assert PR.decide(st(att("p1", "page", False, ["dropout"]), att("h1", "top", True))) == ("ask", [("h1", "bottom", PR.REP)])


# ---------------------------------------------------------------------------------------------------- stitch
def test_stitch_without_overlap_joins_with_a_blank_line():
    assert PR.stitch("a b c d\ne f g h", "x y z w\nq r s t") == \
        ("a b c d\ne f g h\n\nx y z w\nq r s t", {"rule": PR.STITCH_VERSION, "matched_lines": 0, "fallback": True})
    assert PR.stitch("", "only bottom")[0] == "\n\nonly bottom"


def test_stitch_overlap_must_reach_the_end_of_the_top():
    lines = TEXT.split("\n")
    joined, how = PR.stitch("\n".join(lines[:20]), "\n".join(lines[19:]))
    assert joined == TEXT and how["matched_lines"] == 1 and how["top_lines_kept"] == 19


# ---------------------------------------------------------------------------------------------------- runaway guard
def test_runaway_marks():
    assert PR.runaway(TEXT + " ." * 2100)
    assert PR.runaway(TEXT + " |" * 2100)
    assert not PR.runaway(TEXT + " ." * 1900)
    assert not PR.runaway(TEXT * 20)
    assert not PR.runaway("".join(f"{i} | {i + 1} | {2 * i} | {i % 7}\n" for i in range(600)))
    assert not PR.runaway(TEXT + "\n" + "| | | | |\n" * 300)


def test_runaway_lines():
    assert PR.runaway(TEXT + "\n" + "21.6.2021\n" * 70 + "21.6")
    assert not PR.runaway(TEXT + "\n" + "21.6.2021\n" * 40)


# ---------------------------------------------------------------------------------------------------- the read loop
class Out:
    def __init__(self, rid, ids, text, finished, reason):
        self.request_id, self.finished, self.prompt_token_ids = rid, finished, [0] * 49
        self.outputs = [type("C", (), {"token_ids": ids, "text": text, "finish_reason": reason})()]


class FakeEngine:
    """answers by (part, repetition penalty): a list of (text pieces, finish reason); each step emits one piece per request"""

    def __init__(self, script):
        self.script, self.live, self.added, self.aborted = script, {}, [], []

    def add(self, rid, image, rep):
        part = rid.split("#")[2]
        self.added.append((rid.split("#")[1], part, rep, image.size))
        pieces, reason = self.script[(part, rep)]
        self.live[rid] = (collections.deque(pieces), reason)

    def step(self):
        out = []
        for rid, (q, reason) in list(self.live.items()):
            piece = q.popleft()
            done = not q
            out.append((rid, max(1, len(piece) // 4), piece, done, reason if done else None, 49 + 1600))
            if done:
                del self.live[rid]
        return out

    def abort(self, rids):
        self.aborted += rids
        for r in rids:
            self.live.pop(r, None)


def reader(script, max_seqs=4):
    r = PR.PageReader.__new__(PR.PageReader)
    r.max_seqs, r.log = max_seqs, (lambda *a: None)
    r.engine = FakeEngine(script)
    import concurrent.futures as cf
    r.prep = cf.ThreadPoolExecutor(1)
    return r


def png(w=1654, h=2339):
    buf = io.BytesIO()
    Image.new("L", (w, h), 255).save(buf, "PNG")
    return buf.getvalue()


def test_read_loop_page_read_first_time():
    lines = TEXT.split("\n")
    r = reader({("page", PR.REP): ([ln + "\n" for ln in lines], "stop")})
    recs = r.read_pages([{"pid": "x-0001", "image": png(), "witness": WIT}])
    rec = recs[0]
    assert (rec["pid"], rec["status"], rec["how"], rec["text"].strip(), rec["requests"]) == ("x-0001", "read", "page", TEXT, 1)
    a = rec["attempts"][0]
    assert (a["step"], a["part"], a["repetition_penalty"], a["image_size"], a["input_tokens"]) == ("p1", "page", 1.05, [1089, 1540], 1649)
    assert rec["output_tokens"] == a["output_tokens"] > 0 and rec["prompt_sha256"] == PR.PROMPT_SHA256


def test_read_loop_cut_retry_then_halves_then_stitched():
    lines = TEXT.split("\n")
    top, bottom = lines[:18], lines[14:]
    script = {("page", PR.REP): ([ln + "\n" for ln in lines[:10]], "length"),
              ("page", PR.REP_RETRY): ([ln + "\n" for ln in lines[:10]], "length"),
              ("top", PR.REP): ([ln + "\n" for ln in top], "stop"),
              ("bottom", PR.REP): ([ln + "\n" for ln in bottom], "stop")}
    r = reader(script)
    rec = r.read_pages([png()])[0]
    assert (rec["pid"], rec["status"], rec["how"], rec["text"]) == ("0", "read", "halves", TEXT)
    assert [(a["step"], a["part"]) for a in rec["attempts"]][:2] == [("p1", "page"), ("p2", "page")]
    assert sorted((a["step"], a["part"]) for a in rec["attempts"][2:]) == [("h1", "bottom"), ("h1", "top")]
    assert rec["pair"]["passed"] and rec["requests"] == 4
    assert ("h1", "top", 1.05, PR.fit_long(1654, 1286)) in r.engine.added


def test_read_loop_runaway_is_aborted_and_retried():
    dots = [" ." * 200] * 40                                # 16,000 characters of dots, many tokens per piece
    script = {("page", PR.REP): ([TEXT + "\n"] + dots, "length"), ("page", PR.REP_RETRY): ([ln + "\n" for ln in TEXT.split("\n")], "stop")}
    r = reader(script)
    rec = r.read_pages([{"pid": "p", "image": png(), "witness": WIT}])[0]
    assert r.engine.aborted and rec["attempts"][0]["stop"] == "runaway" and "cut" in rec["attempts"][0]["fired"]
    assert (rec["status"], rec["how"]) == ("read", "page_retry")


def test_read_loop_many_pages_keep_their_order():
    lines = TEXT.split("\n")
    r = reader({("page", PR.REP): ([ln + "\n" for ln in lines], "stop")}, max_seqs=2)
    recs = r.read_pages([{"pid": f"p{k}", "image": png(800, 1000), "witness": WIT} for k in range(5)])
    assert [x["pid"] for x in recs] == [f"p{k}" for k in range(5)]
    assert all(x["status"] == "read" and x["attempts"][0]["image_size"] == [800, 1000] for x in recs)
