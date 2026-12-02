"""The validators on synthetic answers: each check fires where it should and not on ordinary print."""
import random

from mkgazette import validators as V

WORDS = ("закон член став точка одлука влада собрание република министерство членот согласно одредбите на за во со од се "
         "година број службен весник рок денот објавувањето примена донесување орган надлежен право обврска постапка "
         "управа решение услови начин корисник средства буџет плата износ денари сметка општина град").split()


def page_text(lines=40, seed=1, per_line=8):
    rng = random.Random(seed)
    return "\n".join(" ".join(rng.choice(WORDS) for _ in range(per_line)) + f" {k}." for k in range(lines))


def names(verdicts):
    return [v["name"] for v in verdicts]


def test_words_join_line_end_hyphens_letter_spacing_and_look_alikes():
    assert V.words("одре-\nдбите") == ["одредбите"]
    assert V.words("О Д Л У К А за тоа") == ["одлука", "за", "тоа"]
    assert V.words("Мaкедонија") == ["македонија"]           # Latin a inside a Cyrillic word
    assert V.words("<td>Член</td> | **1** |") == ["член", "1"]
    assert V.words("") == []


def test_ordinary_page_passes_and_records_every_check():
    t = page_text()
    v = V.check(t, "stop", witness_words=len(V.words(t)), text_tokens=900, text_cap=8192)
    assert names(v) == ["empty", "cut", "loop", "dropout", "script", "leak", "thinking"]
    assert V.passed(v) and V.fired(v) == []


def test_empty_refusal_and_too_few_words():
    assert "empty" in V.fired(V.check("", "stop"))
    assert "empty" in V.fired(V.check("I can't read this page.", "stop"))
    assert "empty" in V.fired(V.check("член 1", "stop", witness_words=300))
    assert "empty" not in V.fired(V.check("член 1", "stop", witness_words=40))       # a witness under 50 words cannot tell


def test_cut_on_length_or_token_cap():
    t = page_text()
    assert "cut" in V.fired(V.check(t, "length"))
    assert "cut" in V.fired(V.check(t, "stop", text_tokens=8192, text_cap=8192))
    assert "cut" not in V.fired(V.check(t, "stop", text_tokens=8191, text_cap=8192))


def test_dropout_against_the_witness():
    t = page_text(lines=10)
    n = len(V.words(t))
    assert "dropout" in V.fired(V.check(t, "stop", witness_words=int(n / 0.8)))
    assert "dropout" not in V.fired(V.check(t, "stop", witness_words=int(n / 0.9)))
    d = [x for x in V.check(t, "stop", witness_words=100) if x["name"] == "dropout"][0]
    assert d["value"]["witness_words"] == 100.0 and isinstance(d["value"]["witness_words"], float)


def test_loop_model_repeat_fires_printed_repeat_does_not():
    block = "Решение за именување членови на училишниот одбор во општина Струга број"
    looped = page_text(lines=10) + "\n" + (block + " ") * 30
    v = V.check(looped, "stop", witness_words=len(V.words(page_text(lines=10))) + 20)
    assert "loop" in V.fired(v)
    loop = [x for x in v if x["name"] == "loop"][0]["value"]
    assert loop["pattern"] and "tandem" in loop["why"]
    # a contents list: the same title on many lines, each with its own number and page; the answer is no longer than the witness
    contents = "\n".join(f"{k}. Решение за именување членови на училишниот одбор во општина {w} ... {10 + k}"
                         for k, w in enumerate(WORDS[:30]))
    v = V.check(contents, "stop", witness_words=len(V.words(contents)))
    assert "loop" not in V.fired(v)
    # the same contents list judged without a witness of 50 words: the pattern is there and nothing tells it apart
    assert "loop" in V.fired(V.check(contents, "stop"))


def test_empty_table_rows_are_not_lines():
    t = page_text(lines=20) + "\n" + "| | | |\n" * 40
    assert V.line_loop(t) and not V.line_loop(t, letters_only=True)
    assert "loop" not in V.fired(V.check(t, "stop", witness_words=len(V.words(t))))


def test_tandem_and_line_tandem():
    ws = "а б в г д".split() * 5
    assert V.tandem(ws)[:2] == (5, 5)
    assert V.line_tandem("x\nчлен 5\nчлен 5\nчлен 5\ny") == 3
    assert V.line_tandem("| |\n| |\n| |") == 1                    # no letters


def test_script_against_the_script_witness():
    cyr = page_text(lines=10)
    lat = "Ligji per organizimin dhe funksionimin e administrates shteterore ne Republiken e Maqedonise se Veriut " * 3
    assert "script" in V.fired(V.check(lat, "stop", script_cyr=0.98, script_letters=900))
    assert "script" not in V.fired(V.check(cyr, "stop", script_cyr=0.98, script_letters=900))
    assert "script" not in V.fired(V.check(lat, "stop", script_cyr=0.98, script_letters=90))    # too few witness letters
    s = [x for x in V.check(lat, "stop") if x["name"] == "script"][0]
    assert not s["fired"] and s["value"]["rule"] == "v2: no_script_witness"


def test_leak_tags_but_not_printed_angle_brackets():
    assert "leak" in V.fired(V.check(page_text() + "\n</thinking>", "stop"))
    assert "leak" in V.fired(V.check("<invoke name=x>" + page_text(), "stop"))
    assert "leak" not in V.fired(V.check(page_text() + "\nR < V² и <br> и <M", "stop"))


def test_tile_judged_alone_on_what_needs_no_witness():
    t = page_text(lines=5)
    v = V.check(t, "stop", witness_words=5000, script_cyr=0.0, script_letters=900, tile=True)
    assert V.passed(v)
    assert [x["value"] for x in v if x["name"] in ("dropout", "script")] == ["pair", "pair"]


def test_check_pair():
    top, bottom = page_text(lines=20, seed=1), page_text(lines=20, seed=2)
    joined = top + "\n" + bottom
    n = len(V.words(joined))
    assert V.passed(V.check_pair(top, bottom, joined, witness_words=n))
    assert V.fired(V.check_pair(top, bottom, joined, witness_words=3 * n)) == ["dropout"]


def test_thinking_is_a_signal():
    v = V.check(page_text(), "stop", thinking_tokens=12)
    assert V.fired(v) == ["thinking"] and V.passed(v)


def test_witness_fields():
    f = V.witness_fields("Член 1\nЗакон за тоа", "Член 1 Ligji")
    assert f == {"witness_words": 5, "script_cyr": round(4 / 9, 4), "script_letters": 9}
    assert V.witness_fields(None) == {"witness_words": None, "script_cyr": None, "script_letters": None}
