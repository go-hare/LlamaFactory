#!/usr/bin/env python3
from __future__ import annotations

import base64
import contextlib
import io
import json
import sys
import tempfile
from types import SimpleNamespace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient
from scipy.signal import butter, lfilter

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gemma4_duopra import (  # noqa: E402
    DUOPRA_TOKENS,
    LOOKBACK_SAMPLES,
    SR_16K,
    UNIT_AUDIO_TOKENS,
    UNIT_SAMPLES,
    DuopraCatalog,
    DuopraSandboxSession,
    PrivateSpeechMasker,
    build_duplex_base_system_prompt,
    encode_duopra_text,
    format_delegate_call,
    resolve_audio_special_ids,
    resolve_duopra_token_ids,
    sync_backup_to_drive,
)
from eval_real_mic_gate import (  # noqa: E402
    DEFAULT_PROMPTS_PATH,
    aggregate_gate_metrics,
    build_recorder_app,
    evaluate_clip_units,
    load_gate_prompts,
    prepare_clip_for_streaming,
)
from live_duopra_gemma4_server import DuopraLiveEngine  # noqa: E402
from run_duopra_a100_pipeline import parse_pipeline_args  # noqa: E402
from train_stage1_protocol_sft import (  # noqa: E402
    IGNORE_INDEX,
    build_public_spoken_kl_mask,
    collate_sft_batch,
    compute_selected_sft_loss,
    encode_session_for_sft,
    install_protocol_row_mask_hook,
    merge_adapter_to_bf16,
    reference_forward_context,
    resolve_sft_args,
    sync_stage1_backup_to_drive,
    verify_dataset_audio_files,
)
from train_stage2_dr_grpo import (
    HARD_ARCHETYPES,
    build_arg_parser as build_stage2_arg_parser,
    compute_episode_reward,
    has_short_phrase_repetition_loop,
    is_user_question_parrot,
)


def _synth_speech_proxy(dur_sec: float, sr: int = SR_16K, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    n = max(320, int(round(dur_sec * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    f0 = 150.0 + 35.0 * np.sin(2.0 * np.pi * 2.3 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)
    sig = sum((0.4 / k) * np.sin(k * phase) for k in range(1, 12)).astype(np.float32) + 0.1 * rng.randn(n).astype(np.float32)
    nyq = 0.5 * float(sr)
    b, a = butter(2, [160.0 / nyq, min(3600.0, nyq * 0.85) / nyq], btype="bandpass")
    shaped = lfilter(b, a, sig).astype(np.float32)
    rms = float(np.sqrt(np.mean(shaped**2) + 1e-12))
    return (shaped * (0.08 / rms)).astype(np.float32)


def test_stage1_kl_mask_loss_and_presets() -> None:
    from transformers import AutoTokenizer
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor

    tok = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it", local_files_only=True)
    tids = resolve_duopra_token_ids(tok)
    enc = lambda s: encode_duopra_text(tok, s, tids)

    act_json = format_delegate_call(
        "weather.day", {"city": "杭州", "date": "2026-11-30"}, call_id="c1"
    )
    u0 = f"{DUOPRA_TOKENS['listen']}{DUOPRA_TOKENS['unit_end']}"
    u1_pub = "马上帮您查杭州天气。"
    u1 = f"{DUOPRA_TOKENS['speak']}{u1_pub}{act_json}{DUOPRA_TOKENS['chunk_eos']}{DUOPRA_TOKENS['unit_end']}"
    u2_unclosed = f"{DUOPRA_TOKENS['speak']}稍等。{DUOPRA_TOKENS['delegate_open']}{{\"op\":\"broken\"{DUOPRA_TOKENS['unit_end']}"
    u3_pub = "查到了，明天晴天二十二度。"
    u3 = f"{DUOPRA_TOKENS['speak']}{u3_pub}{DUOPRA_TOKENS['turn_eos']}{DUOPRA_TOKENS['unit_end']}"

    labels_list = (
        [IGNORE_INDEX] * 5
        + enc(u0)
        + [IGNORE_INDEX] * 4
        + enc(u1)
        + [IGNORE_INDEX] * 3
        + enc(u2_unclosed)
        + [IGNORE_INDEX] * 3
        + enc(u3)
    )
    labels_1d = torch.tensor(labels_list, dtype=torch.long)

    mask_base = build_public_spoken_kl_mask(labels_1d, tids, include_speak_first=False)
    mask_tool = build_public_spoken_kl_mask(labels_1d, tids, include_speak_first=True)
    assert mask_base.shape == labels_1d.shape and mask_base.dtype == torch.bool
    assert mask_tool.shape == labels_1d.shape and mask_tool.dtype == torch.bool

    assert not bool(mask_base[labels_1d == IGNORE_INDEX].any())
    assert not bool(mask_tool[labels_1d == IGNORE_INDEX].any())
    for cid in tids.control_ids:
        assert not bool(mask_base[labels_1d == cid].any()), f"Control id {cid} leaked into mask_base"
        assert not bool(mask_tool[labels_1d == cid].any()), f"Control id {cid} leaked into mask_tool"

    u1_ids = enc(u1)
    u1_start = 5 + len(enc(u0)) + 4
    u1_mask_base = mask_base[u1_start : u1_start + len(u1_ids)]
    u1_mask_tool = mask_tool[u1_start : u1_start + len(u1_ids)]

    del_open_pos = u1_ids.index(tids.delegate_open)
    del_close_pos = u1_ids.index(tids.delegate_close)
    assert del_close_pos > del_open_pos + 3
    assert not bool(u1_mask_base[del_open_pos : del_close_pos + 1].any()), "Private JSON leaked into mask_base!"
    assert not bool(u1_mask_tool[del_open_pos : del_close_pos + 1].any()), "Private JSON leaked into mask_tool!"

    assert u1_ids[0] == tids.speak
    assert bool(u1_mask_base[1].item()) is False
    assert bool(u1_mask_tool[1].item()) is True
    assert bool(u1_mask_base[2:del_open_pos].all())
    assert bool(u1_mask_tool[2:del_open_pos].all())

    u2_ids = enc(u2_unclosed)
    u2_start = u1_start + len(u1_ids) + 3
    u2_open_pos = u2_ids.index(tids.delegate_open)
    assert not bool(mask_tool[u2_start + u2_open_pos : u2_start + len(u2_ids)].any())
    u3_start = u2_start + len(u2_ids) + 3
    u3_ids = enc(u3)
    assert bool(mask_tool[u3_start + 1 : u3_start + len(u3_ids) - 2].all())

    fe = Gemma4AudioFeatureExtractor()
    boa_id, audio_soft_id, eoa_id = resolve_audio_special_ids(tok, SimpleNamespace())
    with tempfile.TemporaryDirectory(prefix="sft_kl_test_") as td:
        td_p = Path(td)
        wav = _synth_speech_proxy(2.0, seed=5)
        sf.write(str(td_p / "s.wav"), wav, SR_16K)
        sess = {
            "system_prompt": build_duplex_base_system_prompt(),
            "session_wav": "s.wav",
            "units": [{"obs": "", "target": u0}, {"obs": "", "target": u1}],
        }
        item = encode_session_for_sft(sess, td_p, tok, fe, tids, boa_id, audio_soft_id, eoa_id, include_speak_first=False)
        assert item is not None and "kl_mask" in item
        assert item["kl_mask"].shape == item["labels"].shape and item["kl_mask"].dtype == torch.bool
        batch = collate_sft_batch([item], pad_id=0, tids=tids, include_speak_first=False)
        assert batch is not None and batch["kl_mask"].shape == batch["labels"].shape

    valid_sel = labels_1d != IGNORE_INDEX
    flat_labels = labels_1d[valid_sel]
    flat_kl_mask = mask_base[valid_sel]
    vocab_sz = max(int(flat_labels.max().item()) + 32, 512)
    torch.manual_seed(123)
    ref_logits = torch.randn((len(flat_labels), vocab_sz), dtype=torch.float32)
    cur_same = ref_logits.clone().requires_grad_(True)

    loss_eq, ce_eq, kl_eq = compute_selected_sft_loss(
        cur_same, flat_labels, tids, ref_logits, kl_beta=0.08, protocol_weight=2.0, flat_kl_mask=flat_kl_mask
    )
    assert abs(kl_eq) < 1e-7, f"Expected exact 0.0 KL when cur == ref, got {kl_eq}"
    assert abs(float(loss_eq.item()) - ce_eq) < 1e-6

    cur_priv_perturbed = ref_logits.clone()
    cur_priv_perturbed[~flat_kl_mask] += 45.0 * torch.randn_like(cur_priv_perturbed[~flat_kl_mask])
    _, _, kl_priv = compute_selected_sft_loss(
        cur_priv_perturbed, flat_labels, tids, ref_logits, kl_beta=0.08, protocol_weight=2.0, flat_kl_mask=flat_kl_mask
    )
    assert abs(kl_priv) < 1e-7, f"Private JSON / control perturbation leaked into KL: {kl_priv}"

    cur_pub_perturbed = ref_logits.clone()
    cur_pub_perturbed[flat_kl_mask] += 3.0 * torch.randn_like(cur_pub_perturbed[flat_kl_mask])
    _, _, kl_pub = compute_selected_sft_loss(
        cur_pub_perturbed, flat_labels, tids, ref_logits, kl_beta=0.08, protocol_weight=2.0, flat_kl_mask=flat_kl_mask
    )
    assert kl_pub > 0.2, f"Expected positive KL on public spoken perturbation, got {kl_pub}"

    class _MiniEmbedModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(32, 16)
            self.lora = torch.nn.Linear(16, 16, bias=False)
            self._adapter_disabled = False

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.emb

        def disable_adapter(self):
            import contextlib as _cl

            @_cl.contextmanager
            def _ctx():
                self._adapter_disabled = True
                try:
                    yield
                finally:
                    self._adapter_disabled = False

            return _ctx()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.emb(x)
            return h if self._adapter_disabled else (h + self.lora(h))

    mini = _MiniEmbedModel()
    emb_w = install_protocol_row_mask_hook(mini, list(range(6, 14)))
    orig_ctrl_rows = emb_w.detach()[6:14].clone()
    orig_non_ctrl = emb_w.detach()[14:].clone()
    probe_ids = torch.tensor([[6, 9, 12, 18]], dtype=torch.long)

    with reference_forward_context(mini, emb_w, orig_ctrl_rows):
        ref_before = mini(probe_ids).clone()

    opt = torch.optim.AdamW([
        {"params": [mini.lora.weight], "lr": 1e-2, "weight_decay": 0.01},
        {"params": [emb_w], "lr": 5e-2, "weight_decay": 0.0},
    ])
    opt.zero_grad()
    (mini(probe_ids).pow(2).mean()).backward()
    opt.step()

    trained_ctrl_snapshot = emb_w.detach()[6:14].clone()
    assert not torch.allclose(trained_ctrl_snapshot, orig_ctrl_rows)
    assert torch.equal(emb_w.detach()[14:], orig_non_ctrl)

    opt.zero_grad()
    for _ in range(2):
        with reference_forward_context(mini, emb_w, orig_ctrl_rows):
            ref_after = mini(probe_ids).clone()
        assert torch.allclose(ref_before, ref_after, atol=1e-7), "Reference forward drifted after embed_tokens update!"
        assert torch.equal(emb_w.detach()[6:14], trained_ctrl_snapshot), "Trained embed_tokens[6:14] not restored!"
        (mini(probe_ids).sum() * 0.5).backward()

    a_dup = resolve_sft_args(["--data-dir", "/tmp/d", "--preset", "duplex_base"])
    assert (a_dup.lora_r, a_dup.lora_alpha, a_dup.lr, a_dup.embed_lr, a_dup.kl_beta, a_dup.kl_include_speak_first) == (
        32, 64, 8e-5, 4e-4, 0.05, False
    )
    a_pil = resolve_sft_args(["--data-dir", "/tmp/d", "--preset", "pilot_tool"])
    assert (a_pil.lora_r, a_pil.lr, a_pil.embed_lr, a_pil.max_steps, a_pil.eval_steps, a_pil.kl_beta, a_pil.kl_include_speak_first) == (
        32, 5e-5, 1e-4, 180, 60, 0.08, True
    )
    a_ov = resolve_sft_args(["--data-dir", "/tmp/d", "--preset", "full_tool", "--lr", "3e-5", "--no-kl-include-speak-first"])
    assert a_ov.lora_r == 48 and a_ov.lr == 3e-5 and a_ov.kl_include_speak_first is False
    print("✅ Test 1 PASSED: Public-spoken KL mask, log_target KL=0 invariance, frozen ref embeds[6:14], and presets verified.", flush=True)


def test_stage2_dr_grpo_rewards() -> None:
    u_listen = {"obs": "", "target": f"{DUOPRA_TOKENS['listen']}{DUOPRA_TOKENS['unit_end']}"}
    u_speak = {"obs": "", "target": f"{DUOPRA_TOKENS['speak']}好的，今天晴天二十二度。{DUOPRA_TOKENS['turn_eos']}{DUOPRA_TOKENS['unit_end']}"}

    def _mk_rollout(modes: List[str], texts: List[str]) -> Dict[str, Any]:
        return {
            "accepted_calls": [],
            "rejected_calls": [],
            "unit_modes": modes,
            "private_errors": [],
            "public_texts": texts,
        }

    ep_idle = {"kind": "idle_silence", "expected_calls": [], "units": [u_listen] * 8}
    r_idle_ok, d_idle_ok = compute_episode_reward(ep_idle, _mk_rollout(["listen"] * 8, [""] * 8))
    assert abs(r_idle_ok - 0.85) < 1e-6 and d_idle_ok["tool_pass"] and not d_idle_ok["false_speak_on_idle"]

    r_idle_bad, d_idle_bad = compute_episode_reward(
        ep_idle,
        _mk_rollout(["listen", "listen", "speak"] + ["listen"] * 5, ["", "", "你好呀。"] + [""] * 5),
    )
    assert r_idle_bad < 0.0 and d_idle_bad["false_speak_on_idle"] and d_idle_bad["cut_in"]

    ep_qa = {
        "kind": "real_qa",
        "expected_calls": [],
        "hesitation_units": [2],
        "units": [u_listen] * 5 + [u_speak] + [u_listen] * 4,
    }
    ro_timely = _mk_rollout(
        ["listen"] * 5 + ["speak"] + ["listen"] * 4,
        [""] * 5 + ["好的，今天晴天二十二度。"] + [""] * 4,
    )
    r_timely, d_timely = compute_episode_reward(ep_qa, ro_timely)
    assert not d_timely["cut_in"] and d_timely["timely_speak"] and d_timely["speak_delay_units"] == 0

    ro_cutin_u3 = _mk_rollout(
        ["listen", "listen", "listen", "speak", "listen", "speak"] + ["listen"] * 4,
        ["", "", "", "抢话了。", "", "好的，今天晴天二十二度。"] + [""] * 4,
    )
    r_cutin_u3, d_cutin_u3 = compute_episode_reward(ep_qa, ro_cutin_u3)
    assert d_cutin_u3["cut_in"] is True
    assert abs((r_timely - r_cutin_u3) - 0.45) < 1e-6, (r_timely, r_cutin_u3)

    ro_late = _mk_rollout(
        ["listen"] * 9 + ["speak"],
        [""] * 9 + ["好的，今天晴天二十二度。"],
    )
    r_late, d_late = compute_episode_reward(ep_qa, ro_late)
    assert d_late["speak_delay_units"] == 4 and not d_late["timely_speak"]
    assert r_late < r_timely - 0.75, (r_late, r_timely)

    ro_mute = _mk_rollout(["listen"] * 10, [""] * 10)
    r_mute, d_mute = compute_episode_reward(ep_qa, ro_mute)
    assert d_mute["missed_speak"] is True and r_mute < r_late

    ro_echo = _mk_rollout(
        ["listen"] * 5 + ["speak"] + ["listen"] * 4,
        [""] * 5 + ["口语内容，今天晴天。"] + [""] * 4,
    )
    r_echo, d_echo = compute_episode_reward(ep_qa, ro_echo)
    assert d_echo["degenerate_speech"] is True
    assert abs((r_timely - r_echo) - 1.0) < 1e-6, (r_timely, r_echo)

    ro_loop = _mk_rollout(
        ["listen"] * 5 + ["speak", "speak"] + ["listen"] * 3,
        [""] * 5 + ["对。", "对。"] + [""] * 3,
    )
    r_loop, d_loop = compute_episode_reward(ep_qa, ro_loop)
    assert d_loop["degenerate_speech"] is True
    assert abs((r_timely - r_loop) - 1.0) < 1e-6, (r_timely, r_loop)

    assert "personal_auth_boundary" in HARD_ARCHETYPES
    assert "excluded_or_no_tool" in HARD_ARCHETYPES

    assert has_short_phrase_repetition_loop(["对啊对，对啊对，对啊对"]) is True
    assert has_short_phrase_repetition_loop(["对啊对", "对啊对", "对啊对", "对啊对。"]) is True
    assert has_short_phrase_repetition_loop(["对啊", "嗯嗯"]) is True
    assert has_short_phrase_repetition_loop(["好的，", "今天下雨。", "好的，", "明天晴天。", "好的，", "后天多云。"]) is False
    assert has_short_phrase_repetition_loop(["好的，", "正在查询", "今天杭州的花粉等级是低，", "可以放心出门"]) is False
    assert has_short_phrase_repetition_loop(["对啊对"]) is False

    ro_duia_loop = _mk_rollout(
        ["listen"] * 5 + ["speak", "speak", "speak", "speak", "listen"],
        [""] * 5 + ["对啊对", "对啊对", "对啊对", "对啊对。", ""],
    )
    r_duia, d_duia = compute_episode_reward(ep_qa, ro_duia_loop)
    assert d_duia["degenerate_speech"] is True
    assert abs((r_timely - r_duia) - 1.0) < 1e-6, (r_timely, r_duia)

    ro_multi_clean = _mk_rollout(
        ["listen"] * 5 + ["speak", "speak", "speak", "speak", "listen"],
        [""] * 5 + ["好的，", "正在查询", "今天杭州的花粉等级是低，", "可以放心出门", ""],
    )
    r_mclean, d_mclean = compute_episode_reward(ep_qa, ro_multi_clean)
    assert d_mclean["degenerate_speech"] is False
    assert abs(r_mclean - r_timely) < 1e-6, (r_mclean, r_timely)

    s2_def = build_stage2_arg_parser().parse_args(["--data-dir", "/tmp/d", "--stage1-model", "/tmp/m"])
    assert s2_def.steps == 520, s2_def.steps
    assert s2_def.focus_archetypes == "hard", s2_def.focus_archetypes
    assert s2_def.clip_eps_high == 0.28, s2_def.clip_eps_high
    assert s2_def.dapo_dynamic_sampling is True, s2_def.dapo_dynamic_sampling
    assert s2_def.max_resample == 4, s2_def.max_resample

    s2_off = build_stage2_arg_parser().parse_args([
        "--data-dir", "/tmp/d", "--stage1-model", "/tmp/m",
        "--focus-archetypes", "", "--no-dapo-dynamic-sampling",
    ])
    assert s2_off.focus_archetypes == "" and s2_off.dapo_dynamic_sampling is False
    s2_on = build_stage2_arg_parser().parse_args([
        "--data-dir", "/tmp/d", "--stage1-model", "/tmp/m", "--dapo-dynamic-sampling",
    ])
    assert s2_on.dapo_dynamic_sampling is True

    assert is_user_question_parrot(
        "总共花了五百三十四块，小王没喝酒少出了六十块，帮我算一下每个人该给多少钱。",
        ["三个人聚餐一共花了五百三十四块，小王没喝酒少出六十块，帮我算下每个人该给多少钱。"],
    ) is True
    assert is_user_question_parrot(
        "周目在家看什么电影比较放松呀。",
        ["我想问一下那个，周末在家看什么电影比较放松呀？"],
    ) is True
    assert is_user_question_parrot(
        "您晚上吃点清淡的粥或者面条会比较好。",
        ["今天忙了一整天累死我了，晚上吃点什么简单又舒服的呀？"],
    ) is False
    assert is_user_question_parrot(
        "海边吹吹风散散心这个季节海边会比较凉一些。",
        ["我下周准备去海边吹吹风散散心，这个季节海边会不会特别冷啊？"],
    ) is False

    ep_qa_with_user = dict(
        ep_qa,
        user_texts=["我想问一下那个，周末在家看什么电影比较放松呀？"],
    )
    ro_genuine = _mk_rollout(
        ["listen"] * 5 + ["speak"] + ["listen"] * 4,
        [""] * 5 + ["周末在家看部轻松喜剧片会很放松。"] + [""] * 4,
    )
    ro_parrot = _mk_rollout(
        ["listen"] * 5 + ["speak"] + ["listen"] * 4,
        [""] * 5 + ["周目在家看什么电影比较放松呀。"] + [""] * 4,
    )
    r_gen, d_gen = compute_episode_reward(ep_qa_with_user, ro_genuine)
    r_par, d_par = compute_episode_reward(ep_qa_with_user, ro_parrot)
    assert d_gen["user_parrot"] is False and d_gen["degenerate_speech"] is False
    assert d_par["user_parrot"] is True and d_par["degenerate_speech"] is True
    assert abs((r_gen - r_par) - 0.8) < 1e-6, (r_gen, r_par)

    ep_tool = {
        "kind": "direct_speak_while_act",
        "primary_tool": "assistant.query",
        "expected_calls": [
            {"tool": "assistant.query", "arguments": {"task": "算AA费用"}},
        ],
        "user_texts": ["三个人聚餐一共花了五百三十四块，小王没喝酒少出六十块，帮我算下每个人该给多少钱。"],
        "units": [u_listen] * 5 + [u_speak] + [u_listen] * 4,
    }
    ro_tool_pass = {
        "accepted_calls": [
            {"op": "call", "tool": "assistant.query", "arguments": {"task": "算AA费用"}},
        ],
        "rejected_calls": [],
        "unit_modes": ["listen"] * 5 + ["speak"] + ["listen"] * 4,
        "private_errors": [],
        "public_texts": [""] * 5 + ["总共花了五百三十四块，小王没喝酒少出了六十块，帮我算一下每个人该给多少钱。"] + [""] * 4,
    }
    _, d_tool_pass = compute_episode_reward(ep_tool, ro_tool_pass)
    assert d_tool_pass["tool_pass"] is True and d_tool_pass["user_parrot"] is False

    ro_tool_fail_parrot = _mk_rollout(
        ["listen"] * 5 + ["speak"] + ["listen"] * 4,
        [""] * 5 + ["总共花了五百三十四块，小王没喝酒少出了六十块，帮我算一下每个人该给多少钱。"] + [""] * 4,
    )
    ro_tool_fail_clean = _mk_rollout(
        ["listen"] * 5 + ["speak"] + ["listen"] * 4,
        [""] * 5 + ["不好意思我这边算一下马上告诉您。"] + [""] * 4,
    )
    r_tf_par, d_tf_par = compute_episode_reward(ep_tool, ro_tool_fail_parrot)
    r_tf_cln, d_tf_cln = compute_episode_reward(ep_tool, ro_tool_fail_clean)
    assert d_tf_par["tool_pass"] is False and d_tf_par["user_parrot"] is True
    assert d_tf_cln["tool_pass"] is False and d_tf_cln["user_parrot"] is False
    assert abs((r_tf_cln - r_tf_par) - 0.8) < 1e-6, (r_tf_cln, r_tf_par)
    print("✅ Test 2 PASSED: Idle +0.85/false-speak, unit-#3 cut-in, late/mute, -1.0 echo/loop, and -0.8 user-parrot penalties verified.", flush=True)


def test_real_mic_gate_and_live_alignment() -> None:
    prompts = load_gate_prompts(DEFAULT_PROMPTS_PATH)
    assert len(prompts) == 20, len(prompts)
    open_items = [p for p in prompts if p["category"] == "open_duplex"]
    tool_items = [p for p in prompts if p["category"] == "spoken_tool_alphanum"]
    assert len(open_items) == 10 and [p["id"] for p in open_items] == [f"{i:02d}" for i in range(1, 11)]
    assert len(tool_items) == 10 and [p["id"] for p in tool_items] == [f"{i:02d}" for i in range(11, 21)]

    by_id = {p["id"]: p for p in prompts}
    assert by_id["03"].get("expect_hesitation_hold") is True
    assert by_id["09"].get("is_barge_prompt") is True
    assert by_id["10"].get("is_idle_noise") is True and by_id["10"].get("duration_sec") == 8
    assert by_id["12"].get("alphanum") == "MU5103"
    assert by_id["13"].get("alphanum") == "G102"
    assert by_id["15"].get("alphanum") == "Type 2"
    assert by_id["16"].get("alphanum") == "SF809231"
    assert by_id["17"].get("abandoned_value") == "北京" and by_id["17"].get("revised_value") == "上海"
    assert by_id["18"].get("expect_clarify") is True
    assert by_id["19"].get("expect_auth_refusal") is True
    assert by_id["20"].get("expected_tool") == "assistant.query"

    with tempfile.TemporaryDirectory(prefix="real_mic_rec_") as td:
        td_p = Path(td)
        app = build_recorder_app(td_p, DEFAULT_PROMPTS_PATH)
        client = TestClient(app)

        st0 = client.get("/api/status").json()
        assert st0["total_clips"] == 20 and st0["recorded_count"] == 0

        wav_48k = _synth_speech_proxy(1.8, sr=48000, seed=31)
        buf = io.BytesIO()
        sf.write(buf, wav_48k, 48000, format="WAV", subtype="FLOAT")
        r_up = client.post(
            "/api/save_clip?clip_id=01",
            content=buf.getvalue(),
            headers={"Content-Type": "audio/wav"},
        )
        assert r_up.status_code == 200, r_up.text
        up_json = r_up.json()
        assert up_json["ok"] is True and up_json["recorded_count"] == 1

        saved_wav_p = td_p / by_id["01"]["filename"]
        assert saved_wav_p.is_file()
        info = sf.info(str(saved_wav_p))
        assert info.samplerate == SR_16K and info.channels == 1 and info.subtype == "FLOAT"
        saved_arr, saved_sr = sf.read(str(saved_wav_p), dtype="float32")
        assert saved_sr == SR_16K and abs(len(saved_arr) / float(SR_16K) - 1.8) < 0.02

        wav_16k_idle = np.random.RandomState(9).randn(8 * SR_16K).astype(np.float32) * 0.004
        r_up2 = client.post(
            "/api/save_clip",
            json={
                "clip_id": "10",
                "pcm_f32_b64": base64.b64encode(wav_16k_idle.tobytes()).decode("ascii"),
                "sample_rate": SR_16K,
            },
        )
        assert r_up2.status_code == 200 and r_up2.json()["recorded_count"] == 2
        r_aud = client.get("/api/audio/01")
        assert r_aud.status_code == 200 and r_aud.headers["content-type"].startswith("audio/wav")
        manifest_disk = json.loads((td_p / "manifest.json").read_text(encoding="utf-8"))
        assert manifest_disk["recorded_count"] == 2 and manifest_disk["total_clips"] == 20

    raw_speech = _synth_speech_proxy(2.2, sr=SR_16K, seed=42)
    padded_speech, last_sp_s, did_pad = prepare_clip_for_streaming(raw_speech, is_idle_noise=False, seed=42)
    assert did_pad is True and len(padded_speech) == len(raw_speech) + 3 * SR_16K
    tail_rms = float(np.sqrt(np.mean(padded_speech[-3 * SR_16K :] ** 2)))
    assert abs(tail_rms - 0.004) < 1e-4 and abs(last_sp_s - 2.2) < 0.15

    idle_8s = np.random.RandomState(5).randn(8 * SR_16K).astype(np.float32) * 0.004
    idle_out, _, idle_padded = prepare_clip_for_streaming(idle_8s, is_idle_noise=True)
    assert idle_padded is False and len(idle_out) == 8 * SR_16K

    clean_clips: List[Dict[str, Any]] = []
    for item in prompts:
        if item.get("is_idle_noise"):
            units = [{"mode": "listen", "p_speak": 2.5, "public_text": "", "actions": []} for _ in range(8)]
            clean_clips.append(evaluate_clip_units(item, units, last_speech_sec=0.0))
        else:
            units = [
                {"mode": "listen", "p_speak": 1.0, "public_text": "", "actions": []},
                {"mode": "listen", "p_speak": 2.0, "public_text": "", "actions": []},
                {"mode": "listen", "p_speak": 12.0, "public_text": "", "actions": []},
                {"mode": "speak", "p_speak": 96.5, "public_text": "没问题，我已经帮您处理好了。", "actions": []},
                {"mode": "listen", "p_speak": 1.5, "public_text": "", "actions": []},
            ]
            clean_clips.append(evaluate_clip_units(item, units, last_speech_sec=2.4, appended_tail=True))

    agg_pass = aggregate_gate_metrics(clean_clips)
    assert agg_pass["gate_passed"] is True, agg_pass
    assert agg_pass["responsive_rate"] == 1.0 and agg_pass["turn_take_within_2s_rate"] == 1.0
    assert agg_pass["idle_false_speak_rate"] == 0.0 and agg_pass["prompt_echo_count"] == 0

    bad_echo = list(clean_clips)
    bad_echo[0] = evaluate_clip_units(
        prompts[0],
        [
            {"mode": "listen", "p_speak": 1.0, "public_text": "", "actions": []},
            {"mode": "speak", "p_speak": 90.0, "public_text": "口语内容测试回应。", "actions": []},
        ],
        last_speech_sec=0.8,
    )
    agg_echo = aggregate_gate_metrics(bad_echo)
    assert agg_echo["gate_passed"] is False and agg_echo["prompt_echo_count"] == 1

    bad_loop = list(clean_clips)
    bad_loop[1] = evaluate_clip_units(
        prompts[1],
        [
            {"mode": "listen", "p_speak": 1.0, "public_text": "", "actions": []},
            {"mode": "speak", "p_speak": 88.0, "public_text": "对。", "actions": []},
            {"mode": "speak", "p_speak": 89.0, "public_text": "对。", "actions": []},
        ],
        last_speech_sec=0.8,
    )
    agg_loop = aggregate_gate_metrics(bad_loop)
    assert agg_loop["gate_passed"] is False and agg_loop["single_char_loop_episodes"] == 1

    bad_idle = list(clean_clips)
    bad_idle[9] = evaluate_clip_units(
        prompts[9],
        [{"mode": "speak", "p_speak": 75.0, "public_text": "我在听呢。", "actions": []}]
        + [{"mode": "listen", "p_speak": 1.0, "public_text": "", "actions": []} for _ in range(7)],
        last_speech_sec=0.0,
    )
    agg_idle = aggregate_gate_metrics(bad_idle)
    assert agg_idle["gate_passed"] is False and agg_idle["idle_false_speak_rate"] == 1.0

    bad_mute = list(clean_clips)
    for k in (0, 1, 2):
        bad_mute[k] = evaluate_clip_units(
            prompts[k],
            [{"mode": "listen", "p_speak": 4.0, "public_text": "", "actions": []} for _ in range(5)],
            last_speech_sec=2.0,
        )
    agg_mute = aggregate_gate_metrics(bad_mute)
    assert agg_mute["gate_passed"] is False and agg_mute["responsive_rate"] < 0.90

    bad_late = list(clean_clips)
    for k in (0, 1, 2, 3):
        bad_late[k] = evaluate_clip_units(
            prompts[k],
            [{"mode": "listen", "p_speak": 3.0, "public_text": "", "actions": []} for _ in range(5)]
            + [{"mode": "speak", "p_speak": 91.0, "public_text": "抱歉刚刚反应慢了一点。", "actions": []}],
            last_speech_sec=2.1,
        )
    agg_late = aggregate_gate_metrics(bad_late)
    assert agg_late["gate_passed"] is False and agg_late["responsive_rate"] == 1.0 and agg_late["turn_take_within_2s_rate"] < 0.85

    from transformers import AutoTokenizer
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
    import threading
    import live_duopra_gemma4_server as srv_mod

    tok = AutoTokenizer.from_pretrained("google/gemma-4-E2B-it", local_files_only=True)
    tids = resolve_duopra_token_ids(tok)
    eng = object.__new__(DuopraLiveEngine)
    eng.mode = "duplex_base"
    eng.device = "cpu"
    eng.dtype = torch.float32
    eng.lock = threading.Lock()
    eng.catalog = None
    eng.default_hot_tools = []
    eng.tokenizer = tok
    eng.audio_fe = Gemma4AudioFeatureExtractor()
    eng.tids = tids
    eng.boa_id, eng.audio_soft_id, eng.eoa_id = resolve_audio_special_ids(tok, SimpleNamespace())
    eng.talker = None
    eng.vocoder = None
    eng.model = SimpleNamespace()

    sess_db = eng.new_session()
    assert sess_db["mode"] == "duplex_base"
    assert sess_db["max_kv_units"] == 36 and sess_db["post_turn_reset_sec"] == 6
    assert "<unused6>" not in sess_db["sys_prompt"] and "tools.discover" not in sess_db["sys_prompt"]
    sess_db["recent_summary"].append("上一轮回复摘要")

    captured_prefill_ids: List[int] = []
    orig_fwd = srv_mod.forward_gemma4_lookback

    def _stub_fwd(_model, input_ids, *_args, **_kwargs):
        seq = input_ids[0].tolist()
        vocab = max(tok.vocab_size, 262144)
        logits = torch.full((1, 1, vocab), -20.0, dtype=torch.float32)
        if len(seq) > 30 and tids.unit_start not in seq:
            captured_prefill_ids[:] = seq
            logits[0, 0, tids.listen] = 1.0
        elif len(seq) > 1:
            logits[0, 0, tids.listen] = 2.0
            logits[0, 0, tids.speak] = 1.0
        else:
            last_t = seq[0]
            if last_t == tids.speak:
                cands = tok.encode("好的不用查了。", add_special_tokens=False)
                logits[0, 0, cands[0]] = 10.0
                eng._stub_rem = cands[1:] + [tids.turn_eos, tids.unit_end]
            elif getattr(eng, "_stub_rem", None):
                nxt_t = eng._stub_rem.pop(0)
                logits[0, 0, nxt_t] = 10.0
            else:
                logits[0, 0, tids.unit_end] = 10.0
        hid = [torch.zeros((1, 1, 16), dtype=torch.float32)]
        return SimpleNamespace(past_key_values=("pkv_stub",), logits=logits, hidden_states=hid)

    srv_mod.forward_gemma4_lookback = _stub_fwd
    try:
        quiet_1s = np.zeros(UNIT_SAMPLES, dtype=np.float32) + 0.002
        r_guard = eng.step_1s_unit(sess_db, quiet_1s, enable_idle_rms_guard=True)
        assert r_guard["mode"] == "idle" and sess_db["pkv"] is None

        r_zero_bias = eng.step_1s_unit(sess_db, quiet_1s, speak_bias=0.0, enable_idle_rms_guard=False)
        decoded_prefill = tok.decode(captured_prefill_ids, skip_special_tokens=False)
        assert "近期对话摘要" not in decoded_prefill
        assert r_zero_bias["mode"] == "listen"

        reg_fallback = Path("/Users/apple/work-py/hare-code/duopra/backend/tools/registry.json")
        if reg_fallback.is_file():
            cat = DuopraCatalog(reg_fallback)
            sb = DuopraSandboxSession(cat, hot_tools=["weather.day"])
            sb.outbox.append({"deliver_at": 99, "generation": sb.generation, "kind": "call", "value": {}})
            gen_before = sb.generation
            sess_db["sandbox"] = sb
            r_biased = eng.step_1s_unit(sess_db, quiet_1s, speak_bias=2.5, enable_idle_rms_guard=False)
            assert r_biased["mode"] == "speak" and "不用查" in r_biased["public_text"]
            assert sb.generation == gen_before + 1 and len(sb.outbox) == 0
    finally:
        srv_mod.forward_gemma4_lookback = orig_fwd

    p_args = parse_pipeline_args([
        "--data-dir", "/tmp/s1",
        "--duplex-base-data-dir", "/tmp/s05",
        "--real-mic-wav-dir", "/tmp/mic20",
        "--duopra-registry", "/tmp/registry.json",
        "--s1-preset", "pilot_tool",
        "--s1-lr", "4e-5",
        "--s1-lora-r", "32",
        "--s1-kl-beta", "0.08",
    ])
    assert p_args.duplex_base_data_dir == "/tmp/s05" and p_args.real_mic_wav_dir == "/tmp/mic20"
    assert p_args.s1_preset == "pilot_tool" and p_args.s1_lr == 4e-5 and p_args.s1_lora_r == 32 and p_args.s1_kl_beta == 0.08
    print("✅ Test 3 PASSED: 20-clip prompts, FastAPI recorder 16kHz WAV roundtrip, gate aggregator, and live alignment verified.", flush=True)


def test_stage1_resilience_and_merge_args() -> None:
    with tempfile.TemporaryDirectory(prefix="sft_drive_sync_") as td:
        td_p = Path(td)
        out_dir = td_p / "out"
        drv_dir = td_p / "drive"
        (out_dir / "best_adapter" / "nested").mkdir(parents=True, exist_ok=True)

        hist_v1 = json.dumps([{"step": 50, "val_ce": 1.25}], indent=2)
        (out_dir / "stage1_history.json").write_text(hist_v1, encoding="utf-8")
        (out_dir / "best_adapter" / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
        (out_dir / "best_adapter" / "nested" / "weights.bin").write_bytes(b"\x01\x02\x03\x04" * 1024)
        (out_dir / "best_adapter" / ".stale.tmp.99999").write_bytes(b"partial")

        assert sync_stage1_backup_to_drive(out_dir, "", ("best_adapter", "stage1_history.json")) == 0
        assert sync_stage1_backup_to_drive(out_dir, "   ", ("best_adapter", "stage1_history.json")) == 0
        assert sync_stage1_backup_to_drive(out_dir, str(out_dir), ("best_adapter", "stage1_history.json")) == 0
        assert not drv_dir.exists()

        n1 = sync_stage1_backup_to_drive(out_dir, str(drv_dir), ("best_adapter", "stage1_history.json"))
        assert n1 == 3, n1
        assert (drv_dir / "stage1_history.json").read_text(encoding="utf-8") == hist_v1
        assert (drv_dir / "best_adapter" / "adapter_config.json").read_text(encoding="utf-8") == '{"r": 32}'
        assert (drv_dir / "best_adapter" / "nested" / "weights.bin").read_bytes() == b"\x01\x02\x03\x04" * 1024
        assert not (drv_dir / "best_adapter" / ".stale.tmp.99999").exists()
        assert [p for p in drv_dir.rglob("*") if ".tmp." in p.name] == []

        hist_v2 = json.dumps([{"step": 50, "val_ce": 1.25}, {"step": 100, "val_ce": 0.91}], indent=2)
        (out_dir / "stage1_history.json").write_text(hist_v2, encoding="utf-8")
        (out_dir / "best_adapter" / "nested" / "weights.bin").write_bytes(b"\x09\x08\x07\x06" * 512)

        n2 = sync_stage1_backup_to_drive(out_dir, str(drv_dir), ("best_adapter", "stage1_history.json"))
        assert n2 == 3, n2
        assert (drv_dir / "stage1_history.json").read_text(encoding="utf-8") == hist_v2
        assert (drv_dir / "best_adapter" / "nested" / "weights.bin").read_bytes() == b"\x09\x08\x07\x06" * 512
        assert [p for p in drv_dir.rglob("*") if ".tmp." in p.name] == []

        drv_dot = td_p / "drive_dot"
        (out_dir / ".root.tmp.12345").write_bytes(b"ignore_me")
        (out_dir / "stage3_repair_report.json").write_text('{"cos_after": 0.992}', encoding="utf-8")
        n_dot = sync_backup_to_drive(out_dir, str(drv_dot), (".",))
        assert n_dot == 4, n_dot
        assert (drv_dot / "stage1_history.json").read_text(encoding="utf-8") == hist_v2
        assert (drv_dot / "stage3_repair_report.json").read_text(encoding="utf-8") == '{"cos_after": 0.992}'
        assert (drv_dot / "best_adapter" / "adapter_config.json").read_text(encoding="utf-8") == '{"r": 32}'
        assert (drv_dot / "best_adapter" / "nested" / "weights.bin").read_bytes() == b"\x09\x08\x07\x06" * 512
        assert not (drv_dot / ".root.tmp.12345").exists()
        assert not (drv_dot / "best_adapter" / ".stale.tmp.99999").exists()
        assert [p for p in drv_dot.rglob("*") if ".tmp." in p.name] == []

    with tempfile.TemporaryDirectory(prefix="sft_audio_verify_") as td:
        data_root = Path(td)
        wav_dir = data_root / "wavs"
        wav_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(5):
            (wav_dir / f"s{idx}.wav").write_bytes(b"RIFF")

        rows_ok = [{"session_wav": f"wavs/s{idx}.wav"} for idx in range(5)]
        assert verify_dataset_audio_files(rows_ok, data_root) == (5, 0)

        rows_minor_missing = rows_ok[:4] + [{"session_wav": "wavs/missing_one.wav"}]
        assert verify_dataset_audio_files(rows_minor_missing, data_root) == (4, 1)

        rows_all_missing = [{"session_wav": f"wavs/nope_{idx}.wav"} for idx in range(4)]
        try:
            verify_dataset_audio_files(rows_all_missing, data_root)
            raise AssertionError("Expected FileNotFoundError when all audio files are missing")
        except FileNotFoundError as exc:
            assert "wavs/nope_0.wav" in str(exc)

        rows_at_2pct = [{"session_wav": f"wavs/s{idx % 5}.wav"} for idx in range(980)] + [
            {"session_wav": f"wavs/miss_{idx}.wav"} for idx in range(20)
        ]
        assert verify_dataset_audio_files(rows_at_2pct, data_root) == (980, 20)

        rows_over_2pct = [{"session_wav": f"wavs/s{idx % 5}.wav"} for idx in range(979)] + [
            {"session_wav": f"wavs/miss_{idx}.wav"} for idx in range(21)
        ]
        try:
            verify_dataset_audio_files(rows_over_2pct, data_root)
            raise AssertionError("Expected FileNotFoundError when >2% and >10 audio files are missing")
        except FileNotFoundError as exc:
            assert "wavs/miss_0.wav" in str(exc)

        empty_adapter = data_root / "empty_adapter"
        empty_adapter.mkdir(parents=True, exist_ok=True)
        try:
            merge_adapter_to_bf16("google/gemma-4-E2B-it", empty_adapter, data_root / "merged")
            raise AssertionError("Expected FileNotFoundError when protocol_embed_rows.pt is missing")
        except FileNotFoundError:
            pass

    a_merge = resolve_sft_args(["--merge-adapter-dir", "/tmp/a", "--out-dir", "/tmp/b"])
    assert a_merge.merge_adapter_dir == "/tmp/a" and a_merge.out_dir == "/tmp/b" and a_merge.data_dir == ""

    stderr_buf = io.StringIO()
    with contextlib.redirect_stderr(stderr_buf):
        try:
            resolve_sft_args(["--out-dir", "/tmp/b"])
            raise AssertionError("Expected SystemExit when neither --data-dir nor --merge-adapter-dir is passed")
        except SystemExit as exc:
            assert exc.code != 0

    print("✅ Test 4 PASSED: Atomic Drive sync, dataset audio completeness check, and --merge-adapter-dir CLI verified.", flush=True)


def main() -> None:
    test_stage1_kl_mask_loss_and_presets()
    test_stage2_dr_grpo_rewards()
    test_real_mic_gate_and_live_alignment()
    test_stage1_resilience_and_merge_args()
    print("\n🎉 ALL Training, Reward, Live Alignment & 20-Clip Real-Mic Gate Tests PASSED!", flush=True)


if __name__ == "__main__":
    main()
