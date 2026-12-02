"""The page reader's training settings and schedule, without torch."""
import re

from mkgazette.train import page_reader as PT


def test_schedule_warms_up_over_20_steps_and_ends_at_zero():
    assert PT.lr_factor(0, 935) == 1 / 20
    assert PT.lr_factor(19, 935) == 1.0 * (1 - 19 / 935)
    assert PT.lr_factor(935, 935) == 0.0
    assert PT.steps_of(7480, 8) == 935 and PT.steps_of(3, 8) == 1


def test_the_turn_opens_an_empty_thinking_block():
    t = PT.turn()
    assert t.startswith("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Transcribe this page")
    assert t.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_the_shipped_settings():
    s = PT.settings()
    lora = s["lora"]
    assert (lora["r"], lora["lora_alpha"], lora["lora_dropout"], lora["bias"]) == (16, 32, 0.05, "none")
    assert s["lr"] == 1e-4 and s["accum"] == 8 and s["max_target"] == 3000 and s["long_side"] == 1540
    assert PT.steps_of(s["examples"], s["accum"]) == s["steps"]
    rx = re.compile(lora["target_modules"])
    assert rx.fullmatch("model.language_model.layers.3.linear_attn.in_proj_qkv")
    assert rx.fullmatch("model.language_model.layers.3.self_attn.q_proj")
    assert not rx.fullmatch("model.visual.blocks.0.attn.qkv") and not rx.fullmatch("model.language_model.embed_tokens")


def test_a_load_with_missing_or_unused_vision_weights_is_refused():
    assert PT.bad_load(["lm_head.weight"], ["x.y"]) == ([], [])
    assert PT.bad_load(["model.layers.0.mlp.up_proj.weight"], ["model.visual.patch_embed.w"]) == (
        ["model.layers.0.mlp.up_proj.weight"], ["model.visual.patch_embed.w"])
