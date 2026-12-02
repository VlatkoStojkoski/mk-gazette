"""Training the line reader: a CTC fine-tune of the public Macedonian recogniser mjurukov/macedonian-ocr-v8 on line_data's crops.

The base model
  mjurukov/macedonian-ocr-v8 (Hugging Face, revision in line_reader.json; weights CC BY 4.0) is a PaddleOCR PP-OCRv5 mobile
  recogniser: PPLCNetV3 backbone (scale 0.95), SVTR neck (dims 120, depth 2), CTC head over its 172-character dictionary plus the
  blank, input height 48. It is released as an inference graph only (inference.json + inference.pdiparams, PIR format: Paddle 3.3
  or later), with no training checkpoint. `convert` builds the matching trainable model from PaddleOCR's own classes
  (re-parameterised as for export; the release has no NRTR branch and none is used), maps the weights by saving a copy filled
  with distinct random values and matching values, and refuses to go on unless the converted model's output equals the
  official predictor's (largest difference under 1e-4 on a random batch; 1.1e-6 when the shipped model was made).
  PaddleOCR's code must be importable (`ppocr`): clone the repository at the commit in line_reader.json and put it on
  PYTHONPATH.

The head
  Widened by the characters the training labels hold that the dictionary lacks, seen MIN_CHAR times or more (extend), most
  frequent first. A known character keeps its column; a new one starts from a look-alike's column plus a little noise and its
  bias minus 1 (SIMILAR: ћ from ќ, ђ from ѓ, ë from e, ...), or from the mean column when it has none (widen_head). The shipped
  model has 205 classes: the blank, 172 known characters and 32 new ones.

Training (train)
  The whole network trains: the SVTR neck's use_guide switch, which keeps the CTC gradient out of the backbone, is turned off.
  BatchNorm statistics stay frozen. Adam, L2 weight decay 3e-5, gradient norm clipped at 5. A step takes one group at random (each
  of e45, e60, e80, e91, mod, modx), one random bin of 512 lines of like width in it, and as many random lines of that bin as fit
  max_px columns at height 48; half the batches get a contrast (x0.7-1.3) and brightness (+-25) change, and half of those noise
  (sigma 2-10). The learning rate warms up over WARMUP steps, then follows a cosine to 2% of lr over the job's wall-clock budget
  (`minutes`), so a job ends annealed whatever the machine's speed. A checkpoint (weights, optimiser, clock, curve) is written
  every CHECKPOINT_MINUTES; a restarted job goes on from the last one. Validation lines never train; EVAL_PER_GROUP of each
  group are read every EVAL_MINUTES and the character error against their labels is logged.

Inputs   a crop folder from line_data (per PDF a tar of PNGs and a JSON Lines index with line_id, label, group, set, offset,
         bytes), the set of vetoed line ids, the base model folder, line_reader.json
Outputs  <out>/model.pdparams (training weights), model.json + model.pdiparams (the inference graph mkgazette.line_reader
         loads), charset.json, train.json (settings, data counts, curve, file hashes), train.log
Not deterministic: the schedule follows wall-clock time, so the number of steps depends on the machine; a resumed job restarts
its random stream; GPU kernels are not bit-exact. Rerun with line_reader.json on the same data it gives a similar model, not the
same weights. The shipped weights are fixed by their SHA-256 in mkgazette.line_reader.MODEL_FILES.
"""
import collections
import gzip
import hashlib
import io
import json
import math
import tarfile
import time
from pathlib import Path

from .. import line_reader as reader

SETTINGS = Path(__file__).with_name("line_reader.json")
HEIGHT = reader.HEIGHT
BASE_CLASSES = 173        # the base model's head: 172 characters and the blank
MIN_CHAR = 50             # a character outside the dictionary gets a class when this many training labels hold it
MAX_WIDTH = 3200          # px at height 48: longer lines are left out
BIN = 512                 # lines per width bin
WARMUP = 300
LR_FLOOR = 0.02           # the cosine ends at this share of lr
CHECKPOINT_MINUTES = 5
EVAL_MINUTES = 6
EVAL_PER_GROUP = 250
SIMILAR = {"ћ": "ќ", "ђ": "ѓ", "Ћ": "Ќ", "Ђ": "Ѓ", "”": "“", "’": "'", "‘": "'", "°": "o", "§": "S", "…": ".", "‚": ",", "×": "x",
           "•": "-", "·": ".", "½": "2", "²": "2", "³": "3", "º": "o", "ё": "е", "э": "е", "ы": "и", "й": "и", "ь": "б", "ъ": "б",
           "щ": "ш", "ю": "о", "я": "а", "Й": "И", "Ы": "И", "Э": "Е", "Щ": "Ш", "Ю": "О", "Я": "А", "Ь": "Б", "Ъ": "Б", "ç": "c",
           "ë": "e", "Ç": "C", "Ë": "E", "č": "c", "š": "s", "ž": "z", "ć": "c", "đ": "d", "Č": "C", "Š": "S", "Ž": "Z", "Ć": "C",
           "Đ": "D", "é": "e", "è": "e", "ö": "o", "ü": "u", "ä": "a", "<": "(", "―": "—"}


def settings():
    """the shipped model's training settings (line_reader.json)"""
    return json.loads(SETTINGS.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- characters (pure)
class Charset(reader.Charset):
    """class 0 is the CTC blank; class i + 1 is chars[i]"""

    def __init__(self, chars):
        super().__init__(chars)
        self.index = {c: i + 1 for i, c in enumerate(self.chars)}

    def encode(self, text):
        """-> class ids, or None when the text holds a character the head cannot emit"""
        try:
            return [self.index[c] for c in text]
        except KeyError:
            return None


def base_chars(yml_path):
    """the base model's dictionary, from its inference.yml"""
    import yaml
    with open(yml_path, encoding="utf-8") as f:
        return yaml.safe_load(f)["PostProcess"]["character_dict"]


def extend(base, counts, min_n=MIN_CHAR):
    """the dictionary plus the label characters it lacks, most frequent first (the order is part of the model).
    counts: {character: number of times it occurs in the training labels}"""
    import unicodedata
    extra = [c for c, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c not in base and n >= min_n and not c.isspace()
             and c != "�" and unicodedata.category(c)[0] != "C"]
    return list(base) + extra


def widen_head(old_w, old_b, old_chars, new_chars, seed=0):
    """head weights [in, 1 + old] and bias -> [in, 1 + new], and {new character: its look-alike or None}: a known character keeps
    its column, a new one starts from its look-alike's (SIMILAR) or from the mean column"""
    import numpy as np
    rng = np.random.default_rng(seed)
    oi = {c: i + 1 for i, c in enumerate(old_chars)}
    w = np.zeros((old_w.shape[0], len(new_chars) + 1), dtype="float32")
    b = np.zeros(len(new_chars) + 1, dtype="float32")
    w[:, 0], b[0] = old_w[:, 0], old_b[0]
    mean_w, min_b = old_w[:, 1:].mean(axis=1), float(old_b[1:].min())
    how = {}
    for j, c in enumerate(new_chars, 1):
        if c in oi:
            w[:, j], b[j] = old_w[:, oi[c]], old_b[oi[c]]
        elif SIMILAR.get(c) in oi:
            w[:, j] = old_w[:, oi[SIMILAR[c]]] + rng.normal(0, 0.01, old_w.shape[0])
            b[j] = old_b[oi[SIMILAR[c]]] - 1.0
            how[c] = SIMILAR[c]
        else:
            w[:, j], b[j] = mean_w + rng.normal(0, 0.01, old_w.shape[0]), min_b
            how[c] = None
    return w, b, how


def width_48(width, height):
    """a crop's width once resized to height 48 (line_reader.prep)"""
    return max(16, int(math.ceil(width * HEIGHT / max(1, height))))


def fits(ids, width, max_width=MAX_WIDTH):
    """a CTC frame is 8 px: the line needs a frame per character and one more between equal neighbours"""
    need = len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)
    return 16 <= width <= max_width and -(-width // 8) >= need and len(ids) > 0


def training_lines(rows, charset, groups):
    """index rows (line_id, group, set, label, width48), sorted by line_id -> ({group: [row index]}, {dropped reason: n}) of the
    lines that train: set train, a group of `groups`, every character in the charset, a width that fits"""
    train, dropped = collections.defaultdict(list), collections.Counter()
    for i, r in enumerate(rows):
        if r["set"] != "train" or r["group"] not in groups:
            continue
        ids = charset.encode(r["label"])
        if ids is None:
            dropped["charset"] += 1
        elif not fits(ids, r["width48"]):
            dropped["width"] += 1
        else:
            train[r["group"]].append(i)
    return train, dropped


def lr_at(step, frac, lr0, warmup=WARMUP):
    """the learning rate at a step, `frac` of the wall-clock budget spent"""
    warm = min(1.0, (step + 1) / warmup)
    return lr0 * warm * (LR_FLOOR + (1 - LR_FLOOR) * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))


def width_bins(train, widths):
    """{group: [line]} -> {group: [bins of BIN lines of like width]} (stable sort by width)"""
    bins = {}
    for g, v in train.items():
        v = sorted(v, key=lambda i: widths[i])
        bins[g] = [v[k:k + BIN] for k in range(0, len(v), BIN)]
    return bins


def draw_batch(rng, groups, bins, widths, max_px):
    """one step's lines: a random group, a random bin of it, as many random lines of the bin as fit max_px columns"""
    g = groups[int(rng.integers(len(groups)))]
    b = bins[g][int(rng.integers(len(bins[g])))]
    wmax = widths[b[-1]]
    return rng.choice(b, size=min(len(b), max(1, max_px // max(wmax, 1))), replace=False)


def augment(x, rng):
    """uint8 [B, 48, W] -> the same, half the time with a contrast and brightness change, and noise on half of those"""
    import numpy as np
    if rng.random() < 0.5:
        xf = (x.astype("float32") - 128.0) * rng.uniform(0.7, 1.3) + 128.0 + rng.uniform(-25, 25)
        if rng.random() < 0.5:
            xf += rng.normal(0, rng.uniform(2, 10), xf.shape).astype("float32")
        x = np.clip(xf, 0, 255).astype("uint8")
    return x


def cer(pairs):
    """character error of (label, reading) pairs, white space collapsed"""
    from rapidfuzz.distance import Levenshtein
    k = sum(Levenshtein.distance(" ".join(t.split()), " ".join((p or "").split())) for t, p in pairs)
    return round(k / max(1, sum(len(" ".join(t.split())) for t, _ in pairs)), 5)


# ---------------------------------------------------------------- the data
def pack(crop_dir, veto, out_dir):
    """every crop of a line_data crop folder (<group>/<set>/<pdf>.tar and <pdf>.jsonl.gz), vetoed lines out -> one raw file of
    height-48 images (<out>/lines.u8) and its rows {line_id, group, set, label, width48, offset}, sorted by line_id"""
    import numpy as np
    from PIL import Image
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, off = [], 0
    with open(out_dir / "lines.u8", "wb") as f:
        for idx in sorted(Path(crop_dir).glob("*/*/*.jsonl.gz")):
            tar = idx.with_name(idx.name[:-len(".jsonl.gz")] + ".tar").read_bytes()
            for r in (json.loads(x) for x in gzip.decompress(idx.read_bytes()).decode("utf-8").split("\n") if x.strip()):
                if r["line_id"] in veto:
                    continue
                im = reader.prep(np.asarray(Image.open(io.BytesIO(tar[r["offset"]:r["offset"] + r["bytes"]])).convert("L")))
                f.write(im.tobytes())
                rows.append({"line_id": r["line_id"], "group": r["group"], "set": r["set"], "label": r["label"], "width48": int(im.shape[1]),
                             "offset": off})
                off += im.size
    rows.sort(key=lambda r: r["line_id"])
    (out_dir / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows


def read_tar(path):
    """{member name: bytes} of a tar"""
    with tarfile.open(path) as t:
        return {m.name: t.extractfile(m).read() for m in t if m.isfile()}


# ---------------------------------------------------------------- the model (Paddle and PaddleOCR)
def build(n_classes):
    """the recogniser as a trainable Paddle layer, re-parameterised as for export, in eval mode"""
    import paddle
    from ppocr.modeling.backbones.rec_lcnetv3 import PPLCNetV3
    from ppocr.modeling.heads.rec_ctc_head import CTCHead
    from ppocr.modeling.necks.rnn import SequenceEncoder

    class Recogniser(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.backbone = PPLCNetV3(scale=0.95)
            self.neck = SequenceEncoder(self.backbone.out_channels, encoder_type="svtr", dims=120, depth=2, hidden_dims=120,
                                        kernel_size=[1, 3], use_guide=True)
            self.head = CTCHead(self.neck.out_channels, n_classes)

        def forward(self, x):
            # PPLCNetV3 pools to 40 steps when training on 320-px word crops; whole lines keep W/8 steps, as when reading
            b = self.backbone
            x = b.blocks6(b.blocks5(b.blocks4(b.blocks3(b.blocks2(b.conv1(x))))))
            return self.head(self.neck(paddle.nn.functional.avg_pool2d(x, [3, 2])))

    m = Recogniser()
    m.eval()
    for layer in m.sublayers():
        if hasattr(layer, "rep") and not getattr(layer, "is_repped", True):
            layer.rep()
    return m


def predictor(prefix, threads=1):
    from paddle import inference as pi
    cfg = pi.Config(prefix + ".json", prefix + ".pdiparams")
    cfg.disable_gpu()
    cfg.set_cpu_math_library_num_threads(threads)
    return pi.create_predictor(cfg)


def run_predictor(pred, x):
    h = pred.get_input_handle(pred.get_input_names()[0])
    h.reshape(list(x.shape))
    h.copy_from_cpu(x)
    pred.run()
    return pred.get_output_handle(pred.get_output_names()[0]).copy_to_cpu()


def export(model, prefix):
    """the inference graph (prefix.json + prefix.pdiparams), input [N, 3, 48, W]"""
    import paddle
    model.eval()
    paddle.jit.save(model, prefix, input_spec=[paddle.static.InputSpec([None, 3, HEIGHT, None], "float32", "x")])


def convert(base_prefix, work_dir):
    """the base model's inference graph (base_prefix.json + .pdiparams) -> (trainable model holding its weights, largest
    difference against the official predictor). Run on the CPU, once per process (parameter names follow the first model built)."""
    import numpy as np
    import paddle
    rng = np.random.default_rng(0)
    m = build(BASE_CLASSES)
    sd = m.state_dict()
    for v in sd.values():
        v.set_value(rng.uniform(0.5, 1.5, v.shape).astype("float32"))
    key = lambda a: hashlib.sha1(np.ascontiguousarray(a, dtype="float32").tobytes()).hexdigest()
    by = {}
    for k, v in sd.items():
        by.setdefault(key(v.numpy()), []).append(k)
    export(m, str(Path(work_dir) / "probe"))
    probe = {k: v.numpy() for k, v in paddle.jit.load(str(Path(work_dir) / "probe")).state_dict().items()}
    base = {k: v.numpy() for k, v in paddle.jit.load(base_prefix).state_dict().items()}
    assert set(probe) == set(base), (len(probe), len(base))
    m2 = build(BASE_CLASSES)
    s2 = m2.state_dict()
    for k, a in probe.items():
        ks = by[key(a)]
        assert len(ks) == 1 and base[k].shape == a.shape, (k, ks)
        s2[ks[0]].set_value(base[k])
    x = rng.uniform(-1, 1, (2, 3, HEIGHT, 320)).astype("float32")
    diff = float(np.abs(run_predictor(predictor(base_prefix), x) - m2(paddle.to_tensor(x)).numpy()).max())
    if diff > 1e-4:
        raise RuntimeError(f"the converted model differs from the base model's predictor: {diff}")
    return m2, diff


def load_start(model, start, old_chars, charset, seed):
    """the converted weights ({name: array}) into the widened model -> {new character: look-alike or None}"""
    sd = model.state_dict()
    for k, v in start.items():
        if not k.startswith("head.fc."):
            sd[k].set_value(v)
    w, b, how = widen_head(start["head.fc.weight"], start["head.fc.bias"], old_chars, charset.chars, seed)
    sd["head.fc.weight"].set_value(w)
    sd["head.fc.bias"].set_value(b)
    return how


def freeze_batchnorm(model):
    import paddle
    for layer in model.sublayers():
        if isinstance(layer, (paddle.nn.BatchNorm2D, paddle.nn.BatchNorm1D, paddle.nn.BatchNorm)):
            layer.eval()


def forward_texts(model, charset, ims, max_px=32000):
    """the trainable model reads height-48 images -> texts (greedy CTC)"""
    import paddle
    model.eval()
    order = sorted(range(len(ims)), key=lambda i: ims[i].shape[1])
    out, i = [None] * len(ims), 0
    with paddle.no_grad():
        while i < len(order):
            j, wmax = i, 0
            while j < len(order) and max(wmax, ims[order[j]].shape[1]) * (j - i + 1) <= max_px:
                wmax = max(wmax, ims[order[j]].shape[1])
                j += 1
            j = max(j, i + 1)
            b = order[i:j]
            p = model(paddle.to_tensor(reader.to_net(reader.to_batch([ims[k] for k in b])))).argmax(-1).numpy()
            for row, k in zip(p, b):
                out[k] = charset.decode(row[:int(math.ceil(ims[k].shape[1] / 8.0))].tolist())
            i = j
    return out


# ---------------------------------------------------------------- one training job
def train(pack_dir, base_dir, out_dir, conf=None):
    """train the line reader. pack_dir: pack()'s output; base_dir: the base model (inference.json, inference.pdiparams,
    inference.yml); out_dir: checkpoints, log and the model. conf: line_reader.json's settings (default: the shipped ones)."""
    import numpy as np
    import paddle
    import paddle.nn.functional as F
    conf = conf or settings()
    job = conf["job"]
    out = Path(out_dir)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    paddle.set_device("cpu")                                 # the conversion is checked against the CPU predictor
    start, diff = convert(str(Path(base_dir) / "inference"), str(out))
    start = {k: v.numpy() for k, v in start.state_dict().items()}
    paddle.set_device("gpu" if paddle.device.is_compiled_with_cuda() else "cpu")
    paddle.seed(int(job["seed"]))
    rng = np.random.default_rng(int(job["seed"]))
    rows = [json.loads(x) for x in (Path(pack_dir) / "rows.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()]
    images = np.memmap(Path(pack_dir) / "lines.u8", dtype="uint8", mode="r")
    image = lambda r: images[r["offset"]:r["offset"] + HEIGHT * r["width48"]].reshape(HEIGHT, r["width48"])

    # characters and the start
    old_chars = base_chars(Path(base_dir) / "inference.yml")
    counts = collections.Counter(c for r in rows if r["set"] == "train" for c in r["label"])
    charset = Charset(extend(old_chars, counts, conf.get("min_char", MIN_CHAR)))
    (out / "charset.json").write_text(json.dumps(charset.chars, ensure_ascii=False), encoding="utf-8")
    train_idx, dropped = training_lines(rows, charset, job["groups"])
    widths = [r["width48"] for r in rows]
    labels = {i: charset.encode(rows[i]["label"]) for v in train_idx.values() for i in v}
    val = collections.defaultdict(list)
    for i, r in enumerate(rows):
        if r["set"] == "val":
            val[r["group"]].append(i)
    evals = {g: sorted(v, key=lambda i: hashlib.sha256(rows[i]["line_id"].encode()).hexdigest())[:EVAL_PER_GROUP] for g, v in val.items()}
    bins = width_bins(train_idx, widths)
    groups = sorted(bins)
    model = build(len(charset.chars) + 1)
    how = load_start(model, start, old_chars, charset, int(job["seed"]))
    if job.get("backbone", "train") == "train":
        # the SVTR neck's use_guide cuts the gradient to the backbone (the released recipe trains it through an NRTR branch);
        # with the CTC branch alone the backbone would stay frozen
        assert model.neck.encoder.use_guide is True
        model.neck.encoder.use_guide = False
    lr0, budget, max_px = float(job["lr"]), float(job["minutes"]) * 60, int(job["max_px"])
    opt = paddle.optimizer.Adam(learning_rate=lr0, parameters=model.parameters(), weight_decay=paddle.regularizer.L2Decay(3e-5),
                                grad_clip=paddle.nn.ClipGradByGlobalNorm(5.0))
    state = {"step": 0, "elapsed": 0.0, "lines_seen": 0, "curve": [], "resumed_from": None}
    last = sorted((out / "ckpt").glob("step-*.json"), key=lambda p: int(p.stem.split("-")[1]))
    if last:                                                 # a restarted job goes on from its last checkpoint
        state = json.loads(last[-1].read_text())
        model.set_state_dict(paddle.load(str(last[-1].with_suffix(".pdparams"))))
        opt.set_state_dict(paddle.load(str(last[-1].with_suffix(".pdopt"))))
        state["resumed_from"] = last[-1].name
    model.train()
    freeze_batchnorm(model)
    log = open(out / "train.log", "a", encoding="utf-8")

    def say(d):
        log.write(json.dumps(d, ensure_ascii=False) + "\n")
        log.flush()

    def evaluate():
        res = {g: cer([(rows[i]["label"], t) for i, t in zip(idx, forward_texts(model, charset, [image(rows[i]) for i in idx]))])
               for g, idx in sorted(evals.items())}
        model.train()
        freeze_batchnorm(model)
        return res

    def checkpoint():
        base = out / "ckpt" / f"step-{state['step']}"
        paddle.save(model.state_dict(), str(base) + ".pdparams")
        paddle.save(opt.state_dict(), str(base) + ".pdopt")
        Path(str(base) + ".json").write_text(json.dumps(state))      # last: a checkpoint exists when its json does

    say({"job": job, "train_lines": {g: len(v) for g, v in train_idx.items()}, "dropped": dict(dropped), "classes": len(charset.chars) + 1,
         "new_classes": how, "convert_max_abs_diff": diff, "resumed_from": state["resumed_from"], "device": str(paddle.get_device())})
    if not state["curve"]:
        state["curve"].append({"step": 0, "elapsed": 0, "val_cer": evaluate()})
        say(state["curve"][-1])
    t_run, e0 = time.time(), state["elapsed"]
    last_ck = last_ev = time.time()
    run_loss = []
    while True:
        state["elapsed"] = e0 + time.time() - t_run
        frac = state["elapsed"] / budget
        if frac >= 1.0 or (job.get("max_steps") and state["step"] >= job["max_steps"]):
            break
        pick = draw_batch(rng, groups, bins, widths, max_px)
        x = augment(reader.to_batch([image(rows[i]) for i in pick]), rng)
        lab = [labels[i] for i in pick]
        y = np.zeros((len(pick), max(map(len, lab))), dtype="int32")
        for j, ids in enumerate(lab):
            y[j, :len(ids)] = ids
        frames = x.shape[2] // 8
        opt.set_lr(lr_at(state["step"], frac, lr0))
        logits = model(paddle.to_tensor(reader.to_net(x)))
        loss = F.ctc_loss(logits.transpose([1, 0, 2]), paddle.to_tensor(y), paddle.to_tensor(np.full(len(pick), frames, dtype="int64")),
                          paddle.to_tensor(np.array([len(ids) for ids in lab], dtype="int64")), blank=0, reduction="mean")
        value = float(loss)
        if not math.isfinite(value):                         # a batch CTC cannot align is left out (none was in the shipped run)
            opt.clear_grad()
            continue
        loss.backward()
        opt.step()
        opt.clear_grad()
        run_loss.append(value)
        state["step"] += 1
        state["lines_seen"] += len(pick)
        now = time.time()
        if now - last_ev > EVAL_MINUTES * 60 or state["step"] in (100, 500):
            state["elapsed"] = e0 + now - t_run
            state["curve"].append({"step": state["step"], "elapsed": round(state["elapsed"], 1), "lines_seen": state["lines_seen"],
                                   "loss": round(float(np.mean(run_loss)), 4), "lr": round(opt.get_lr(), 8), "val_cer": evaluate()})
            say(state["curve"][-1])
            run_loss, last_ev = [], time.time()
        if now - last_ck > CHECKPOINT_MINUTES * 60:
            checkpoint()
            last_ck = time.time()
    state["curve"].append({"step": state["step"], "elapsed": round(state["elapsed"], 1), "lines_seen": state["lines_seen"],
                           "loss": round(float(np.mean(run_loss)), 4) if run_loss else None, "val_cer": evaluate(), "final": True})
    say(state["curve"][-1])
    checkpoint()
    paddle.save(model.state_dict(), str(out / "model.pdparams"))
    export(model, str(out / "model"))
    files = {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in ("charset.json", "model.json", "model.pdiparams", "model.pdparams")}
    manifest = {"job": job, "hyper": conf["hyper"], "classes": len(charset.chars) + 1, "new_classes": how, "steps": state["step"],
                "lines_seen": state["lines_seen"], "train_seconds": round(state["elapsed"], 1),
                "train_lines": {g: len(v) for g, v in train_idx.items()}, "dropped": dict(dropped), "curve": state["curve"],
                "resumed_from": state["resumed_from"], "start": {"max_abs_diff_vs_predictor": diff}, "paddle": paddle.__version__,
                "files": files, "val_cer_final": state["curve"][-1]["val_cer"]}
    (out / "train.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    return manifest
