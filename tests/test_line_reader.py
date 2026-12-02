"""The line reader's decoding and page record, with a stand-in for the model (no Paddle needed)."""
import os

import numpy as np
import pytest

from mkgazette import line_reader as LR


def test_charset_decode_collapses_runs_and_drops_blanks():
    cs = LR.Charset(["а", "б", " "])
    assert cs.decode([0, 1, 1, 0, 1, 2, 2, 3, 0, 0]) == "ааб "
    assert cs.decode([]) == ""


def test_char_conf_one_value_and_one_start_frame_per_decoded_character():
    probs = np.array([[0.9, 0.1, 0.0], [0.2, 0.7, 0.1], [0.1, 0.85, 0.05], [0.95, 0.05, 0.0], [0.1, 0.3, 0.6], [0.0, 0.5, 0.5]])
    best = probs.argmax(-1)                      # 0 1 1 0 2 1
    conf, fx = LR.char_conf(probs, best)
    assert LR.Charset(["а", "б"]).decode(best.tolist()) == "аба"
    assert conf == [850, 600, 500] and fx == [1, 4, 5]


def test_prep_to_batch_to_net_shapes():
    crop = np.full((24, 100), 200, np.uint8)
    im = LR.prep(crop)
    assert im.shape == (48, 200)
    x = LR.to_batch([im, LR.prep(np.zeros((48, 3), np.uint8))])
    assert x.shape == (2, 48, 200) and x[1, 0, 16:].min() == 255
    n = LR.to_net(x)
    assert n.shape == (2, 3, 48, 200) and n.dtype == np.float32 and n.max() == 1.0


def test_gap_of():
    words = [["Број", 90.0, 0, 0, 10, 10, 1, 1, 1]]
    assert LR.gap_of(None) == "no_tesseract"
    assert LR.gap_of({"words": words}, ("a", "b")) == "tesseract_mismatch"
    assert LR.gap_of({"words": words, "timeout": True}) == "tesseract_timeout"
    assert LR.gap_of({"words": [[" ", 0, 0, 0, 1, 1, 1, 1, 1]]}) == "no_lines"
    assert LR.gap_of({"words": words}, ("a", "a")) is None


def test_page_text_and_flags():
    lines = [{"text": " еден ", "verdict": None, "wide_gaps": 0}, {"text": None, "verdict": "upright", "wide_gaps": 0},
             {"text": "", "verdict": None, "wide_gaps": 2}]
    assert LR.page_text(lines) == "еден"
    assert LR.flags_of(lines) == {"upright": 1, "sideways": False, "gap_lines": 1}


class FakeReader:
    def read(self, gray):
        return "ред", [990, 980, 970], [1, 3, 5], 64


def test_read_page_record_from_the_render(monkeypatch):
    page = np.full((300, 400), 255, np.uint8)
    page[100:118, 50:300] = 0
    words = [["еден", 90.0, 50, 100, 150, 18, 1, 1, 1], ["два", 90.0, 205, 100, 95, 18, 1, 1, 1],
             [".", 50.0, 50, 200, 2, 3, 2, 1, 1]]
    cut = LR.L.cut_page

    def cut_with_a_tiny_crop(*a, **k):          # the second line's crop comes out 6 px high
        out = cut(*a, **k)
        info = {**out[1][1], "height": 6}
        return [out[0], (np.zeros((6, 30), np.uint8), info)]
    monkeypatch.setattr(LR.L, "cut_page", cut_with_a_tiny_crop)
    r = LR.read_page("0123456789ab-0001", "0123456789ab" + "0" * 52, 1, {"words": words}, (400, 300), page, FakeReader())
    assert r["status"] == "ok" and r["tesseract_lines"] == 2 and r["lines_read"] == 1
    assert r["text"] == "ред" and r["sources"] == {"render200": 1} and r["crop_from_pdf"] is False
    a, b = r["lines"]
    assert a["id"] == "0123456789ab-0001-0000" and a["conf"] == [990, 980, 970] and a["start_frame"] == [1, 3, 5]
    assert a["width_48"] == 64 and a["verdict"] is None and a["tesseract_key"] == [1, 1, 1] and a["ncc"] > 0.9
    assert b["skip"] == "tiny" and b["text"] is None and b["verdict"] == "low"
    assert r["skipped"] == {"tiny": 1} and r["flags"]["upright"] == 0


def test_read_page_gaps_and_errors():
    r = LR.read_page("x-0001", "x", 1, None, (10, 10), None, FakeReader())
    assert r["status"] == "no_tesseract" and r["lines"] == [] and r["text"] == ""
    words = [["еден", 90.0, 1, 1, 5, 5, 1, 1, 1]]
    r = LR.read_page("x-0001", "x", 1, {"words": words}, (10, 10), None, FakeReader())
    assert r["status"] == "no_image"


def test_check_model_refuses_another_file(tmp_path):
    for name in LR.MODEL_FILES:
        (tmp_path / name).write_bytes(b"not the model")
    with pytest.raises(ValueError):
        LR.check_model(tmp_path)


@pytest.mark.skipif(not os.environ.get("MKGAZETTE_LINE_READER"), reason="set MKGAZETTE_LINE_READER to the model folder")
def test_the_model_reads_a_rendered_line():
    from PIL import Image, ImageDraw
    reader = LR.LineReader(os.environ["MKGAZETTE_LINE_READER"])
    im = Image.new("L", (400, 60), 255)
    ImageDraw.Draw(im).text((10, 15), "2012", fill=0, font_size=36)
    text, conf, fx, w48 = reader.read(np.asarray(im))
    assert len(conf) == len(text) == len(fx) and w48 == 320
