"""Training the page reader: a LoRA fine-tune of Qwen/Qwen3.5-2B-Base on page_data's examples, merged into the base for reading.

The base model
  Qwen/Qwen3.5-2B-Base (Hugging Face, revision in page_reader.json; Apache-2.0), a vision-language model (hybrid Gated DeltaNet
  and attention language model with a vision tower), loaded in bfloat16 with transformers.

The task as the model sees it
  One user turn: the page image and PROMPT; then the assistant turn opens with an empty thinking block, and the target is the
  page's label text followed by <|im_end|>. The loss is the cross-entropy over the target tokens only (the turn is masked), at
  most max_target tokens of target (longer labels are cut: 230 of 7,480 in the shipped run). It is computed LOSS_CHUNK tokens at
  a time through the output head, so the logits of a whole page never sit in memory at once (checked against the library's own
  loss on the first validation page before training: within 2%).

LoRA
  r 16, alpha 32, dropout 0.05, no bias, on every attention, MLP and linear-attention projection of the language model
  (target_modules, a regex); the vision tower and the token embeddings stay frozen. 16,819,200 trainable parameters.

Training
  One epoch over the examples in their fixed order, one page per forward pass, gradients accumulated over `accum` pages (8);
  steps = examples // accum (935 for 7,480 examples). torch AdamW, lr 1e-4, no weight decay; the learning rate warms up over
  WARMUP_STEPS steps and falls linearly to 0 at the last step; gradient norm clipped at 1.0. Gradient checkpointing on. A
  checkpoint (adapter and optimiser) every CHECKPOINT_MINUTES; a restarted job goes on from it. The token loss of VAL_PAGES
  validation pages is measured before and after. At the end the adapter is saved, merged into the base (merge_and_unload), and
  the merged model is saved with the processor: that folder is what the reading pass loads.

Inputs   page_data.examples rows, their page images (page_data.page_image, PNG, named <id>.png), validation rows, page_reader.json
Outputs  <out>/lora/ (adapter_model.safetensors, adapter_config.json), <out>/model/ (merged weights, config, processor files),
         <out>/train.jsonl (log)
Not deterministic: bf16 arithmetic and attention kernels on a GPU, and a resumed job does not replay the exact data loader state
of the lost machine. Rerun with page_reader.json on the same examples it gives a similar model, not the same weights.
"""
import collections
import json
import sys
import time
from pathlib import Path

SETTINGS = Path(__file__).with_name("page_reader.json")
PROMPT = ("Transcribe this page of the Official Gazette of North Macedonia line by line, exactly as printed (Cyrillic and Latin as "
          "printed), one printed line per output line.")
TURN = ("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{prompt}<|im_end|>\n<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n")
END = "<|im_end|>"
LOSS_CHUNK = 512          # target tokens per output-head + cross-entropy chunk
WARMUP_STEPS = 20
CHECKPOINT_MINUTES = 10
VAL_PAGES = 40


def settings():
    """the shipped model's training settings (page_reader.json)"""
    return json.loads(SETTINGS.read_text(encoding="utf-8"))


def turn():
    return TURN.format(prompt=PROMPT)


def lr_factor(step, steps, warmup=WARMUP_STEPS):
    """the learning rate's share of lr at a step: linear warm-up, then linear decay to 0 at `steps`"""
    return min(1.0, (step + 1) / warmup) * max(0.0, 1 - step / steps)


def steps_of(n_examples, accum):
    return max(1, n_examples // accum)


def bad_load(missing, unexpected):
    """a load report -> the weights that bar training: any missing but a tied head, any unexpected vision or projector weight"""
    import re
    miss = sorted(k for k in missing or [] if not k.endswith("lm_head.weight"))
    vis = sorted(k for k in unexpected or [] if re.search(r"vision|visual|projector|projection|patch", k))
    return miss, vis


def train(examples, val, image_dir, out_dir, conf=None):
    """train, merge and save the page reader. examples / val: [{id, text}]; image_dir: <id>.png per page; conf: page_reader.json"""
    import torch
    import torch.utils.checkpoint
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    conf = conf or settings()
    base, lora = conf["base_model"], conf["lora"]
    out, ck = Path(out_dir), Path(out_dir) / "ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    log = open(out / "train.jsonl", "a", encoding="utf-8")

    def say(**k):
        k["t"] = round(time.time(), 1)
        log.write(json.dumps(k) + "\n")
        log.flush()

    state = json.loads((ck / "state.json").read_text()) if (ck / "state.json").exists() else None
    torch.manual_seed(conf["seed"])
    proc = AutoProcessor.from_pretrained(base["repo"], revision=base["revision"])
    model, info = AutoModelForImageTextToText.from_pretrained(base["repo"], revision=base["revision"], dtype=torch.bfloat16,
                                                              output_loading_info=True)
    miss, vis = bad_load(info.get("missing_keys"), info.get("unexpected_keys"))
    if miss or vis:                                          # a weight left at its random start: never train on that
        sys.exit(f"{len(miss)} weights missing, {len(vis)} vision weights unused, e.g. {(miss + vis)[:3]}")
    model = model.cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False
    model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["lora_alpha"], lora_dropout=lora["lora_dropout"],
                                             bias=lora["bias"], target_modules=lora["target_modules"]))
    if state:
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(ck / "adapter_model.safetensors")))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=conf["lr"], weight_decay=conf["weight_decay"])
    if state and (ck / "optimizer.pt").exists():
        opt.load_state_dict(torch.load(ck / "optimizer.pt", weights_only=False))
    accum, max_target = conf["accum"], conf["max_target"]
    steps = steps_of(len(examples), accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, steps))
    say(event="data", examples=len(examples), kinds=dict(collections.Counter(e.get("kind") for e in examples)), val=len(val), steps=steps,
        trainable=sum(p.numel() for p in params), params=sum(p.numel() for p in model.parameters()), gpu=torch.cuda.get_device_name(0))
    the_turn, cut = turn(), collections.Counter()

    def batch(e):
        im = Image.open(Path(image_dir) / f"{e['id']}.png").convert("RGB")
        enc = proc(text=[the_turn], images=[im], return_tensors="pt")
        tid = proc.tokenizer(e["text"] + END, add_special_tokens=False, return_tensors="pt")["input_ids"]
        if tid.shape[1] > max_target:
            cut["cut"] += 1
            tid = tid[:, :max_target]
        ids = torch.cat([enc["input_ids"], tid], 1)
        lab = torch.cat([torch.full_like(enc["input_ids"], -100), tid], 1)
        n = enc["input_ids"].shape[1]
        b = {}
        for k, v in enc.items():
            if k in ("input_ids", "attention_mask"):
                continue
            b[k] = torch.cat([v, torch.zeros((v.shape[0], tid.shape[1]), dtype=v.dtype)], 1) if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == n else v
        b.update(input_ids=ids, attention_mask=torch.ones_like(ids), labels=lab)
        return {k: v.cuda() if torch.is_tensor(v) else v for k, v in b.items()}

    core, head = model.get_base_model().model, model.get_base_model().get_output_embeddings()

    def chunk_ce(x, y):
        return torch.nn.functional.cross_entropy(head(x).float(), y, reduction="sum")

    def loss_of(b):
        b = dict(b)
        lab = b.pop("labels")[0, 1:]
        hs = core(**b, use_cache=False).last_hidden_state[0, :-1]
        keep = lab != -100
        hs, lab = hs[keep], lab[keep]
        tot = hs.new_zeros((), dtype=torch.float32)
        for i in range(0, len(lab), LOSS_CHUNK):
            tot = tot + torch.utils.checkpoint.checkpoint(chunk_ce, hs[i:i + LOSS_CHUNK], lab[i:i + LOSS_CHUNK], use_reentrant=False)
        return tot / max(1, len(lab))

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot = n = 0
        for v in val:
            b = batch(v)
            k = int((b["labels"] != -100).sum())
            tot += float(loss_of(b)) * k
            n += k
        model.train()
        return round(tot / max(n, 1), 4)

    if val and not state:
        with torch.no_grad():                                # the chunked loss must be the model's own
            b = batch(val[0])
            c, lib = float(loss_of(b)), float(model(**b).loss)
        say(event="loss_check", chunked=round(c, 5), library=round(lib, 5))
        if abs(c - lib) > 0.02 * max(abs(lib), 1e-3):
            sys.exit("the chunked loss is not the model's own")
        say(event="start", val_loss=val_loss())
    step0 = state["step"] if state else 0
    for _ in range(step0):
        sched.step()
    model.train()
    t0 = tck = time.time()
    seen, run = (state or {}).get("secs", 0), 0.0
    for step in range(step0, steps):
        for j in range(accum):
            loss = loss_of(batch(examples[step * accum + j])) / accum
            loss.backward()
            run += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, conf["grad_clip"])
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 10 == 0:
            say(event="step", step=step + 1, of=steps, loss=round(run / 10, 4), secs=round(seen + time.time() - t0), **cut)
            run = 0.0
        if time.time() - tck > CHECKPOINT_MINUTES * 60 and step + 1 < steps:
            tck = time.time()
            model.save_pretrained(ck)
            torch.save(opt.state_dict(), ck / "optimizer.pt")
            (ck / "state.json").write_text(json.dumps({"step": step + 1, "secs": round(seen + time.time() - t0)}))
    say(event="end", val_loss=val_loss(), train_secs=round(seen + time.time() - t0), **cut)
    model.save_pretrained(out / "lora")
    merged = model.merge_and_unload()
    merged.save_pretrained(out / "model", safe_serialization=True)
    proc.save_pretrained(out / "model")
    say(event="saved")
