#!/usr/bin/env python3
"""Train the lightweight 4-class Neural Acoustic Duplex Head (`DuplexNeuralHead`).

Addresses full-duplex acoustic discrimination WITHOUT touching the frozen 35L Gemma-4
or 24L Talker backbones! Trains a fast `12 -> 32 -> 4` MLP in PyTorch on:
  Class 0: `silence_or_echo`        (ambient hum, pink noise, attenuated speakerphone echo + room reverb)
  Class 1: `transient_impulse`      (desk knocks, mouse clicks, cough bursts, mic pops)
  Class 2: `clean_human_speech`     (voiced + consonant speech frames across 0.02..0.22 RMS)
  Class 3: `active_barge_in_speech` (close-talk human speech mixed over ongoing AI speaker bleed)

Saves pure-NumPy weights (`~3 KB`) to `src/gemma4_omni_route2/assets/duplex_neural_head.npz`
which `DuplexTurnController` loads automatically for `0.02ms/frame` real-time inference!
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma4_omni_route2.harness.duplex_controller import (  # noqa: E402
    DEFAULT_NEURAL_HEAD_NPZ,
    extract_frame_acoustic_features,
)

SR = 16000
FRAME = 1280  # 80ms


def _synth_voice_frame(rng: np.random.RandomState, rms_target: float) -> np.ndarray:
    t = np.arange(FRAME, dtype=np.float32) / float(SR)
    f0 = rng.uniform(105.0, 290.0)
    f1 = rng.uniform(420.0, 950.0)
    f2 = rng.uniform(1300.0, 2650.0)
    f3 = rng.uniform(2700.0, 3800.0)
    sig = (
        0.55 * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 6.28))
        + 0.35 * np.sin(2 * np.pi * 2 * f0 * t + rng.uniform(0, 6.28))
        + 0.28 * np.sin(2 * np.pi * f1 * t + rng.uniform(0, 6.28))
        + 0.20 * np.sin(2 * np.pi * f2 * t + rng.uniform(0, 6.28))
        + 0.10 * np.sin(2 * np.pi * f3 * t + rng.uniform(0, 6.28))
        + 0.03 * rng.randn(FRAME).astype(np.float32)
    )
    # Add occasional fricative consonant onset
    if rng.rand() < 0.25:
        fric = rng.randn(320).astype(np.float32) * 0.25
        sig[:320] += fric
    cur = float(np.sqrt(np.mean(sig**2) + 1e-12))
    return (sig * (rms_target / cur)).astype(np.float32)


def _synth_echo_bleed_frame(rng: np.random.RandomState, echo_rms: float) -> np.ndarray:
    # Speakerphone echo has low-pass room muffling + smeared phase/comb filtering
    raw = _synth_voice_frame(rng, echo_rms)
    kernel = np.exp(-np.linspace(0, 4.0, 48)).astype(np.float32)
    kernel /= np.sum(kernel)
    smeared = np.convolve(raw, kernel, mode="same").astype(np.float32)
    cur = float(np.sqrt(np.mean(smeared**2) + 1e-12))
    return (smeared * (echo_rms / cur)).astype(np.float32)


def build_dataset(n_per_class: int = 1600, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    feats: List[np.ndarray] = []
    labels: List[int] = []

    for _ in range(n_per_class):
        noise_fl = rng.uniform(0.003, 0.015)

        # Class 0: Silence, hum, or speaker echo bleed (rms <= echo_ema * 1.6)
        if rng.rand() < 0.5:
            f0_wav = (rng.randn(FRAME).astype(np.float32)) * rng.uniform(0.001, 0.014)
            echo_ema = rng.uniform(0.012, 0.045)
        else:
            echo_ema = rng.uniform(0.018, 0.052)
            bleed_rms = echo_ema * rng.uniform(0.65, 1.35)
            f0_wav = _synth_echo_bleed_frame(rng, bleed_rms)
        r0 = float(np.sqrt(np.mean(f0_wav**2) + 1e-12))
        feats.append(extract_frame_acoustic_features(f0_wav, r0, noise_fl, echo_ema, SR))
        labels.append(0)

        # Class 1: Transient desk tap / mouse click / pop / cough burst
        f1_wav = (rng.randn(FRAME).astype(np.float32)) * noise_fl * 0.6
        pos = rng.randint(20, FRAME - 80)
        width = rng.randint(4, 45)
        peak = rng.uniform(0.25, 0.90)
        decay = np.exp(-np.linspace(0.0, 4.5, width)).astype(np.float32)
        f1_wav[pos : pos + width] += peak * decay * rng.choice([-1.0, 1.0], size=width).astype(np.float32)
        r1 = float(np.sqrt(np.mean(f1_wav**2) + 1e-12))
        feats.append(extract_frame_acoustic_features(f1_wav, r1, noise_fl, rng.uniform(0.012, 0.035), SR))
        labels.append(1)

        # Class 2: Clean human speech in quiet listening mode
        s_rms = rng.uniform(0.022, 0.18)
        f2_wav = _synth_voice_frame(rng, s_rms) + rng.randn(FRAME).astype(np.float32) * noise_fl * 0.4
        r2 = float(np.sqrt(np.mean(f2_wav**2) + 1e-12))
        feats.append(extract_frame_acoustic_features(f2_wav, r2, noise_fl, 0.012, SR))
        labels.append(2)

        # Class 3: Active human barge-in over background AI playback bleed
        echo_ema3 = rng.uniform(0.010, 0.032)
        barge_rms = max(0.030, echo_ema3 * rng.uniform(2.3, 4.8))
        f3_wav = np.clip(
            _synth_voice_frame(rng, barge_rms) + _synth_echo_bleed_frame(rng, echo_ema3 * 0.8),
            -0.98,
            0.98,
        )
        r3 = float(np.sqrt(np.mean(f3_wav**2) + 1e-12))
        feats.append(extract_frame_acoustic_features(f3_wav, r3, noise_fl, echo_ema3, SR))
        labels.append(3)

    X = np.stack(feats, axis=0).astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_NEURAL_HEAD_NPZ))
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--samples-per-class", type=int, default=2000)
    args = ap.parse_args()

    torch.manual_seed(42)
    X, y = build_dataset(n_per_class=args.samples_per_class, seed=42)
    n_val = len(y) // 5
    X_tr, y_tr = torch.from_numpy(X[n_val:]), torch.from_numpy(y[n_val:])
    X_va, y_va = torch.from_numpy(X[:n_val]), torch.from_numpy(y[:n_val])

    net = nn.Sequential(
        nn.Linear(12, 32),
        nn.ReLU(),
        nn.Linear(32, 4),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=8e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(1, args.epochs + 1):
        net.train()
        opt.zero_grad()
        logits = net(X_tr)
        loss = loss_fn(logits, y_tr)
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        val_logits = net(X_va)
        val_acc = float((val_logits.argmax(dim=-1) == y_va).float().mean().item())
        # Check echo false positive rate specifically (Class 0 predicted as 2 or 3)
        c0_mask = y_va == 0
        preds = val_logits.argmax(dim=-1)
        echo_fp = float(((preds[c0_mask] == 2) | (preds[c0_mask] == 3)).float().mean().item())

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    w1 = net[0].weight.detach().cpu().numpy().T.astype(np.float32)
    b1 = net[0].bias.detach().cpu().numpy().astype(np.float32)
    w2 = net[2].weight.detach().cpu().numpy().T.astype(np.float32)
    b2 = net[2].bias.detach().cpu().numpy().astype(np.float32)
    np.savez(str(out_p), w1=w1, b1=b1, w2=w2, b2=b2)
    print(
        f"✅ Trained DuplexNeuralHead saved to {out_p} | "
        f"val_acc={val_acc * 100:.2f}% | echo_false_positive={echo_fp * 100:.2f}%"
    )


if __name__ == "__main__":
    main()
