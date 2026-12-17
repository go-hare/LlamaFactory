#!/usr/bin/env python3
"""Controlled CUDA/MPS experiment comparing Baseline (DiffusionGemma) vs Recirc-BD on Qwen3-0.6B.

Guarantees scientific rigor:
  1. Bit-identical per-row seeded validation CE (asserting identical ``mean_time`` across regimes).
  2. Multi-block KV-cached generation (``canvas_size=32, num_canvases=8``) with exact GSM8K accuracy & tok/s.
  3. Exact causal ablation (``recirc_mode="zero"``) on the same Recirc-BD checkpoint.
  4. Same-checkpoint fork support (``--init-from``) and separate LR multiplier for zero-init ``recirculator``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llamafactory.train.diffusion.adapter import get_diffusion_adapter
from llamafactory.train.diffusion.loss import (
    _get_conditioner,
    diffusion_all_blocks_step,
    prepare_conversion_training,
)
from llamafactory.train.diffusion.recirculation import (
    RecircConfig,
    get_recirculator,
    recirc_all_blocks_step,
    recirc_sample_response,
)
from llamafactory.train.diffusion.sampler import sample_response


_NUM_RE = re.compile(r"####\s*(-?\d[\d,]*(?:\.\d+)?)")
_LAST_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_gsm8k_answer(text: str) -> str | None:
    m = _NUM_RE.search(text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = _LAST_NUM_RE.findall(text)
    return nums[-1].replace(",", "").strip() if nums else None


def format_qwen3_chat(user_text: str, system_text: str = "Solve the problem concisely and end with #### <answer>.") -> str:
    return (
        f"<|im_start|>system\n{system_text}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def load_gsm8k_rows(args, tokenizer, eos_id: int) -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main")

    def _convert(split, limit: int) -> list[dict]:
        rows = []
        for ex in split:
            q_prompt = format_qwen3_chat(ex["question"])
            ans_text = ex["answer"].strip()
            p_ids = tokenizer.encode(q_prompt, add_special_tokens=False)[: args.max_prompt_len]
            r_ids = tokenizer.encode(ans_text, add_special_tokens=False)[: args.max_response_len - 1] + [eos_id]
            rows.append(
                {
                    "prompt_ids": p_ids,
                    "response_ids": r_ids,
                    "answer": extract_gsm8k_answer(ans_text),
                }
            )
            if limit > 0 and len(rows) >= limit:
                break
        return rows

    return _convert(ds["train"], args.max_train_rows), _convert(ds["test"], max(args.eval_samples, 64))


def cosine_lr(step: int, total_steps: int, peak_lr: float, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return peak_lr * (step / warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    progress = min(max((step - warmup_steps) / denom, 0.0), 1.0)
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def build_model(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    attn_impl: str,
    grad_ckpt: bool,
    init_from: Path | None = None,
):
    load_source = str(init_from) if init_from is not None else model_name
    model = AutoModelForCausalLM.from_pretrained(load_source, dtype=dtype).to(device)
    if attn_impl == "flex_attention" and device.type != "cuda":
        attn_impl = "sdpa"
    if attn_impl != "auto" and hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation(attn_impl)
    prepare_conversion_training(model)
    if init_from is not None:
        sc_path = init_from / "self_conditioner.safetensors"
        if sc_path.exists():
            from safetensors.torch import load_file

            _get_conditioner(model).load_state_dict(load_file(str(sc_path), device=str(device)))
            print(f"LOADED self_conditioner from {sc_path}", flush=True)
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def build_recirc_param_groups(model, *, base_lr: float, recirc_lr_mult: float) -> tuple[list[dict], list[torch.nn.Parameter]]:
    """Split trainable parameters into backbone (+self_conditioner) and recirculator LR groups."""
    base_params: list[torch.nn.Parameter] = []
    recirc_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("recirculator.") or ".recirculator." in name:
            recirc_params.append(p)
        else:
            base_params.append(p)
    groups = [{"params": base_params, "lr": base_lr, "lr_mult": 1.0}]
    if recirc_params:
        groups.append({"params": recirc_params, "lr": base_lr * float(recirc_lr_mult), "lr_mult": float(recirc_lr_mult)})
    return groups, base_params + recirc_params


@torch.no_grad()
def eval_paired_val_ce(
    model,
    eval_rows: list[dict],
    *,
    mode: str,
    canvas_size: int,
    num_canvases: int,
    max_train_blocks: int,
    pad_id: int,
    eos_id: int,
    device: torch.device,
    recirc_cfg: RecircConfig | None,
    num_eval_rows: int = 64,
) -> dict:
    """Evaluate validation CE with per-row reseeding so every regime sees bit-identical noise."""
    model.eval()
    subset = eval_rows[:num_eval_rows]

    def _run_regime(regime: str) -> dict:
        losses: list[float] = []
        hi_losses: list[float] = []
        times: list[float] = []
        delta_ratios: list[float] = []
        for idx, row in enumerate(subset):
            p = [torch.tensor(row["prompt_ids"], dtype=torch.long, device=device)]
            r = [torch.tensor(row["response_ids"], dtype=torch.long, device=device)]
            # Reset RNG per row BEFORE corruption so all regimes see bit-identical noise levels & tokens.
            torch.manual_seed(2026 + idx)
            if regime == "baseline":
                _, parts = diffusion_all_blocks_step(
                    model,
                    p,
                    r,
                    canvas_size=canvas_size,
                    num_canvases=num_canvases,
                    pad_id=pad_id,
                    eos_id=eos_id,
                    max_train_blocks=max_train_blocks,
                    encoder_loss_weight=0.0,
                    use_self_cond=True,
                    diagnostics=True,
                )
                row_t = float(parts["rows"][0]["time"])
            else:
                assert recirc_cfg is not None
                eval_rc = RecircConfig(**{**recirc_cfg.__dict__, "encoder_loss_weight": 0.0})
                _, parts = recirc_all_blocks_step(
                    model,
                    p,
                    r,
                    canvas_size=canvas_size,
                    num_canvases=num_canvases,
                    pad_id=pad_id,
                    eos_id=eos_id,
                    max_train_blocks=max_train_blocks,
                    cfg=eval_rc,
                    use_self_cond=True,
                    eval_recirc_mode=regime,
                )
                row_t = float(parts["mean_time"])
                delta_ratios.append(float(parts["recirc_delta_ratio"]))

            loss_val = float(parts["decoder_loss"])
            losses.append(loss_val)
            times.append(row_t)
            if row_t >= 0.5:
                hi_losses.append(loss_val)

        res = {
            "ce": round(sum(losses) / max(len(losses), 1), 4),
            "high_noise_ce": round(sum(hi_losses) / max(len(hi_losses), 1), 4),
            "mean_time": round(sum(times) / max(len(times), 1), 6),
        }
        if delta_ratios:
            res["delta_ratio"] = round(sum(delta_ratios) / len(delta_ratios), 5)
        return res

    if mode == "baseline":
        b = _run_regime("baseline")
        return {
            "val_decoder_ce": b["ce"],
            "val_high_noise_ce": b["high_noise_ce"],
            "val_mean_time": b["mean_time"],
        }

    r_on = _run_regime("on")
    r_zero = _run_regime("zero")
    if abs(r_on["mean_time"] - r_zero["mean_time"]) > 1e-5:
        raise RuntimeError(f"RNG pairing mismatch: on={r_on['mean_time']} vs zero={r_zero['mean_time']}")
    return {
        "val_decoder_ce": r_on["ce"],
        "val_high_noise_ce": r_on["high_noise_ce"],
        "val_zero_ce": r_zero["ce"],
        "val_zero_high_noise_ce": r_zero["high_noise_ce"],
        "val_recirc_gain_vs_zero": round(r_zero["ce"] - r_on["ce"], 4),
        "val_high_noise_gain_vs_zero": round(r_zero["high_noise_ce"] - r_on["high_noise_ce"], 4),
        "val_recirc_delta_ratio": r_on["delta_ratio"],
        "val_mean_time": r_on["mean_time"],
    }


@torch.no_grad()
def eval_generation(
    model,
    tokenizer,
    eval_rows: list[dict],
    *,
    eval_mode: str,
    step_budgets: tuple[int, ...],
    canvas_size: int,
    num_canvases: int,
    pad_id: int,
    stop_tokens: tuple[int, ...],
    device: torch.device,
    num_gen: int,
    recirc_ema: float = 0.5,
    temperature: float = 0.7,
) -> dict:
    model.eval()
    subset = eval_rows[:num_gen]
    results = {}
    for s in step_budgets:
        torch.manual_seed(777 + s)
        correct = 0
        total_toks = 0
        t0 = time.perf_counter()
        samples_preview = []
        for idx, row in enumerate(subset):
            p = torch.tensor(row["prompt_ids"], dtype=torch.long, device=device)
            if eval_mode == "baseline":
                tok_tensor = sample_response(
                    model,
                    p,
                    max_canvases=num_canvases,
                    steps=s,
                    canvas_size=canvas_size,
                    pad_id=pad_id,
                    stop_tokens=stop_tokens,
                    early_stop=False,
                    sampler="entropy",
                    temperature=temperature,
                    use_kv_cache=True,
                )
            else:
                tok_tensor = recirc_sample_response(
                    model,
                    p,
                    max_canvases=num_canvases,
                    steps=s,
                    canvas_size=canvas_size,
                    pad_id=pad_id,
                    stop_tokens=stop_tokens,
                    early_stop=False,
                    sampler="entropy",
                    temperature=temperature,
                    recirc_mode=eval_mode,
                    recirc_ema=recirc_ema,
                    use_kv_cache=True,
                )
            toks = tok_tensor.tolist()
            total_toks += len(toks)
            text = tokenizer.decode(toks, skip_special_tokens=True)
            pred = extract_gsm8k_answer(text)
            if row["answer"] is not None and pred == row["answer"]:
                correct += 1
            if idx < 2:
                samples_preview.append({"gold": row["answer"], "pred": pred, "text": text[:200]})
        dt = max(time.perf_counter() - t0, 1e-6)
        entry = {
            "gsm8k_acc_pct": round(100.0 * correct / max(len(subset), 1), 2),
            "correct": correct,
            "total": len(subset),
            "tok_per_sec": round(total_toks / dt, 1),
            "avg_gen_len": round(total_toks / max(len(subset), 1), 1),
            "eval_seconds": round(dt, 1),
            "preview": samples_preview,
        }
        print(f"EVAL mode={eval_mode} steps={s} acc={entry['gsm8k_acc_pct']}% ({correct}/{len(subset)}) tok/s={entry['tok_per_sec']} dt={entry['eval_seconds']}s", flush=True)
        results[f"steps_{s}"] = entry
    return results


def train_one(
    mode: str,
    args,
    train_rows: list[dict],
    eval_rows: list[dict],
    tokenizer,
    *,
    pad_id: int,
    eos_id: int,
    stop_tokens: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> dict:
    print(f"\n================ TRAINING {mode.upper()} ================", flush=True)
    model = build_model(args.model, device, dtype, args.attn_implementation, not args.no_grad_ckpt, init_from=args.init_from)
    recirc_cfg = None
    if mode == "recirc":
        recirc_cfg = RecircConfig(
            hidden_dim=args.recirc_hidden_dim if args.recirc_hidden_dim > 0 else None,
            recirc_ema=args.recirc_ema,
            recirc_drop_prob=args.recirc_drop_prob,
            recirc_noise_std=args.recirc_noise_std,
            unroll_passes=args.unroll_passes,
            encoder_loss_weight=args.encoder_loss_weight,
            ce_chunk_size=args.ce_chunk_size,
        )
        recirc_mod = get_recirculator(model, hidden_dim=recirc_cfg.hidden_dim)
        if args.init_from is not None and (args.init_from / "recirculator.safetensors").exists():
            from safetensors.torch import load_file

            recirc_mod.load_state_dict(load_file(str(args.init_from / "recirculator.safetensors"), device=str(device)))
            print(f"LOADED recirculator from {args.init_from / 'recirculator.safetensors'}", flush=True)

    param_groups, params = build_recirc_param_groups(model, base_lr=args.lr, recirc_lr_mult=args.recirc_lr_mult)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.95, 0.99), weight_decay=1e-4)
    rng = torch.Generator().manual_seed(42)
    t0 = time.perf_counter()
    warmup_steps = max(10, args.max_steps // 10)

    model.train()
    for step in range(1, args.max_steps + 1):
        lr = cosine_lr(step, args.max_steps, args.lr, warmup_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr * float(g.get("lr_mult", 1.0))
        optimizer.zero_grad(set_to_none=True)

        dec_loss_acc = 0.0
        last_parts: dict = {}
        for _ in range(args.grad_accum):
            idx = torch.randint(0, len(train_rows), (args.micro_batch,), generator=rng).tolist()
            prompts = [torch.tensor(train_rows[i]["prompt_ids"], dtype=torch.long, device=device) for i in idx]
            responses = [torch.tensor(train_rows[i]["response_ids"], dtype=torch.long, device=device) for i in idx]
            if mode == "baseline":
                loss, parts = diffusion_all_blocks_step(
                    model,
                    prompts,
                    responses,
                    canvas_size=args.canvas_size,
                    num_canvases=args.num_canvases,
                    pad_id=pad_id,
                    eos_id=eos_id,
                    max_train_blocks=args.max_train_blocks,
                    encoder_loss_weight=args.encoder_loss_weight,
                    ce_chunk_size=args.ce_chunk_size,
                )
            else:
                assert recirc_cfg is not None
                loss, parts = recirc_all_blocks_step(
                    model,
                    prompts,
                    responses,
                    canvas_size=args.canvas_size,
                    num_canvases=args.num_canvases,
                    pad_id=pad_id,
                    eos_id=eos_id,
                    max_train_blocks=args.max_train_blocks,
                    cfg=recirc_cfg,
                )
            (loss / args.grad_accum).backward()
            dec_loss_acc += float(parts["decoder_loss"]) / args.grad_accum
            last_parts = parts

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.max_steps:
            rec = {
                "mode": mode,
                "step": step,
                "lr": round(lr, 6),
                "recirc_lr": round(lr * args.recirc_lr_mult, 6) if mode == "recirc" else None,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                **last_parts,
                "decoder_loss": round(dec_loss_acc, 4),
            }
            print("TRAIN", json.dumps(rec), flush=True)

    step_budgets = tuple(int(x) for x in args.eval_steps.split(","))
    report: dict = {"train_seconds": round(time.perf_counter() - t0, 1)}
    report["val"] = eval_paired_val_ce(
        model,
        eval_rows,
        mode=mode,
        canvas_size=args.canvas_size,
        num_canvases=args.num_canvases,
        max_train_blocks=args.max_train_blocks,
        pad_id=pad_id,
        eos_id=eos_id,
        device=device,
        recirc_cfg=recirc_cfg,
        num_eval_rows=64,
    )
    print(f"VAL {mode}:", json.dumps(report["val"]), flush=True)

    if mode == "baseline":
        report["gen_baseline"] = eval_generation(
            model,
            tokenizer,
            eval_rows,
            eval_mode="baseline",
            step_budgets=step_budgets,
            canvas_size=args.canvas_size,
            num_canvases=args.num_canvases,
            pad_id=pad_id,
            stop_tokens=stop_tokens,
            device=device,
            num_gen=args.eval_samples,
            temperature=args.temperature,
        )
    else:
        for em in ("on", "zero"):
            report[f"gen_recirc_{em}"] = eval_generation(
                model,
                tokenizer,
                eval_rows,
                eval_mode=em,
                step_budgets=step_budgets,
                canvas_size=args.canvas_size,
                num_canvases=args.num_canvases,
                pad_id=pad_id,
                stop_tokens=stop_tokens,
                device=device,
                num_gen=args.eval_samples,
                recirc_ema=args.recirc_ema,
                temperature=args.temperature,
            )

    if args.out is not None:
        save_dir = args.out / mode
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        from safetensors.torch import save_file

        save_file(
            {k: v.detach().cpu().contiguous() for k, v in _get_conditioner(model).state_dict().items()},
            str(save_dir / "self_conditioner.safetensors"),
        )
        if mode == "recirc":
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in get_recirculator(model).state_dict().items()},
                str(save_dir / "recirculator.safetensors"),
            )

    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--init-from", type=Path, default=None, help="Optional converted diffusion checkpoint dir to fork from")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--modes", default="baseline,recirc", help="Comma-separated modes: baseline,recirc")
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--recirc-lr-mult", type=float, default=10.0)
    parser.add_argument("--canvas-size", type=int, default=32)
    parser.add_argument("--num-canvases", type=int, default=8)
    parser.add_argument("--max-train-blocks", type=int, default=8)
    parser.add_argument("--max-prompt-len", type=int, default=512)
    parser.add_argument("--max-response-len", type=int, default=256)
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--eval-steps", default="4,8,16")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--encoder-loss-weight", type=float, default=1.0)
    parser.add_argument("--recirc-hidden-dim", type=int, default=0)
    parser.add_argument("--recirc-ema", type=float, default=0.5)
    parser.add_argument("--recirc-drop-prob", type=float, default=0.15)
    parser.add_argument("--recirc-noise-std", type=float, default=0.05)
    parser.add_argument("--unroll-passes", type=int, default=1)
    parser.add_argument("--ce-chunk-size", type=int, default=256)
    parser.add_argument("--attn-implementation", default="sdpa", choices=["auto", "sdpa", "flex_attention", "eager"])
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--log-every", type=int, default=25)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    print(f"ENV: device={device} dtype={dtype} model={args.model} canvas={args.canvas_size}x{args.num_canvases}", flush=True)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), flush=True)

    tok_src = str(args.init_from) if (args.init_from is not None and (args.init_from / "tokenizer_config.json").exists()) else args.model
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    tmp_model = AutoModelForCausalLM.from_pretrained(str(args.init_from) if args.init_from is not None else args.model, dtype=dtype)
    pad_id, eos_id, stop_tokens = get_diffusion_adapter(tmp_model).resolve_special_ids(tokenizer)
    del tmp_model

    train_rows, eval_rows = load_gsm8k_rows(args, tokenizer, eos_id)
    print(f"DATA: train={len(train_rows)} eval={len(eval_rows)} pad={pad_id} eos={eos_id} stop={stop_tokens}", flush=True)

    summary = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "results": {}}
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        summary["results"][mode] = train_one(
            mode,
            args,
            train_rows,
            eval_rows,
            tokenizer,
            pad_id=pad_id,
            eos_id=eos_id,
            stop_tokens=stop_tokens,
            device=device,
            dtype=dtype,
        )

    print("\nFINAL_QWEN3_RECIRC_SUMMARY", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
