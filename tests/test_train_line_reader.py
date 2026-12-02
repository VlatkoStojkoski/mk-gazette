"""The line reader's training code without Paddle: the charset, the widened head, which lines train, the schedule, the batches."""
import json

import numpy as np

from mkgazette.train import line_reader as LT


def test_extend_adds_frequent_missing_characters_most_frequent_first():
    counts = {"а": 900, "ћ": 120, "ђ": 120, "ë": 60, "µ": 49, " ": 500, "\x07": 99, "�": 70}
    assert LT.extend(["а", "б"], counts) == ["а", "б", "ђ", "ћ", "ë"]      # ties by character; under 50, space, control, U+FFFD out


def test_widen_head_keeps_known_columns_and_starts_new_ones_from_look_alikes():
    old = ["ќ", "а"]
    w = np.arange(12, dtype="float32").reshape(4, 3)          # [in 4, 1 + 2 classes]
    b = np.array([0.5, 1.0, 2.0], dtype="float32")
    nw, nb, how = LT.widen_head(w, b, old, ["а", "ќ", "ћ", "µ"], seed=2)
    assert nw.shape == (4, 5) and how == {"ћ": "ќ", "µ": None}
    assert (nw[:, 0] == w[:, 0]).all() and (nw[:, 1] == w[:, 2]).all() and (nw[:, 2] == w[:, 1]).all()
    assert np.abs(nw[:, 3] - w[:, 1]).max() < 0.1 and nb[3] == b[1] - 1.0     # ћ from ќ, its bias one lower
    assert np.abs(nw[:, 4] - w[:, 1:].mean(axis=1)).max() < 0.1 and nb[4] == b[1:].min()
    again = LT.widen_head(w, b, old, ["а", "ќ", "ћ", "µ"], seed=2)[0]
    assert (again == nw).all()                                # the noise is seeded


def test_which_lines_train():
    cs = LT.Charset(["а", "б"])
    assert cs.encode("аб") == [1, 2] and cs.encode("аx") is None
    rows = [{"line_id": "L1", "group": "e45", "set": "train", "label": "аб", "width48": 64},
            {"line_id": "L2", "group": "e45", "set": "train", "label": "аx", "width48": 64},
            {"line_id": "L3", "group": "e45", "set": "train", "label": "аааа", "width48": 24},   # 4 classes + 3 repeats need 7 frames
            {"line_id": "L4", "group": "e45", "set": "val", "label": "аб", "width48": 64},
            {"line_id": "L5", "group": "e70", "set": "train", "label": "аб", "width48": 64}]
    train, dropped = LT.training_lines(rows, cs, ["e45"])
    assert dict(train) == {"e45": [0]} and dropped == {"charset": 1, "width": 1}
    assert LT.width_48(100, 24) == 200 and LT.width_48(3, 48) == 16


def test_learning_rate_warms_up_then_follows_the_clock_to_two_percent():
    assert LT.lr_at(0, 0.0, 1.0) == 1 / 300
    assert LT.lr_at(299, 0.0, 1.0) == 1.0
    assert abs(LT.lr_at(5000, 0.5, 1.0) - 0.51) < 1e-9
    assert abs(LT.lr_at(5000, 1.0, 1.0) - 0.02) < 1e-9


def test_a_batch_is_one_bin_of_one_group_within_max_px():
    widths = [100] * 10 + [400] * 10
    bins = LT.width_bins({"e45": list(range(10)), "mod": list(range(10, 20))}, widths)
    rng = np.random.default_rng(2)
    for _ in range(20):
        pick = LT.draw_batch(rng, sorted(bins), bins, widths, 1000)
        assert len({widths[i] for i in pick}) == 1 and len(pick) * widths[pick[0]] <= 1000 and len(set(pick)) == len(pick)


def test_augment_keeps_shape_and_type():
    x = np.full((2, 48, 64), 200, dtype="uint8")
    rng = np.random.default_rng(0)
    for _ in range(10):
        y = LT.augment(x, rng)
        assert y.shape == x.shape and y.dtype == np.uint8


def test_the_shipped_settings():
    s = LT.settings()
    assert s["job"]["lr"] == 0.00015 and s["job"]["minutes"] == 110 and s["job"]["seed"] == 2 and s["classes"] == 205
    assert s["hyper"]["warmup"] == LT.WARMUP and s["min_char"] == LT.MIN_CHAR and s["max_width"] == LT.MAX_WIDTH
    assert json.loads(LT.SETTINGS.read_text())["base_model"]["revision"].startswith("145c91a9")


def test_cer_collapses_white_space():
    assert LT.cer([("а б", "а  б"), ("аб", "ав")]) == 0.2


def test_pack_reads_line_data_crops_resized_to_height_48_without_vetoed_lines(tmp_path):
    import gzip

    from mkgazette.train import line_data as LD
    d = tmp_path / "crops" / "e45" / "train"
    d.mkdir(parents=True)
    crops = [(lid, LD.crop_png(np.full((24, 50 * (k + 1)), 255, np.uint8)), {"group": "e45", "set": "train", "label": "а" * (k + 1)})
             for k, lid in enumerate(["L2", "L1", "L3"])]
    rows = LD.write_crops(d / "pdf.tar", crops)
    assert [r["line_id"] for r in rows] == ["L1", "L2", "L3"]
    (d / "pdf.jsonl.gz").write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
    packed = LT.pack(tmp_path / "crops", {"L3"}, tmp_path / "pack")
    assert [(r["line_id"], r["width48"], r["label"]) for r in packed] == [("L1", 200, "аа"), ("L2", 100, "а")]
    raw = np.fromfile(tmp_path / "pack" / "lines.u8", dtype=np.uint8)
    assert raw.size == 48 * 300 and raw.min() == 255
