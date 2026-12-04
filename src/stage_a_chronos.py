"""Stage A1: Chronos-T5-Small TopK SAE Fitting, Feature Profiling, Causal Forecast Steering,
and Shortcut-Proof Evaluation Benchmark Construction.
"""
from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from transformers import AutoConfig, AutoModelForSeq2SeqLM
from transformers.modeling_outputs import BaseModelOutput

from chronos_utils import ChronosMeanScaleTokenizer, TopKSAE
from ts_data import (
    COMPOSITE_PAIRS,
    CONCEPT_DESCRIPTIONS,
    CONCEPT_LIST,
    compute_ts_stats,
    format_ts_raw,
    format_ts_structured,
    generate_synthetic_suite,
    load_ett_windows,
    load_timeseries_exam_ood,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def extract_chronos_activations(
    model: nn.Module,
    tokenizer: ChronosMeanScaleTokenizer,
    series: np.ndarray,
    layers: List[int],
    batch_size: int = 128,
    device: str = "cuda",
) -> Dict[int, torch.Tensor]:
    """Extract encoder hidden states at specified block indices (excluding EOS token).
    Returns dict[layer_idx] -> CPU float16 tensor of shape (N, L, d_model).
    """
    N, L = series.shape
    d_model = model.config.d_model
    out = {l: torch.empty((N, L, d_model), dtype=torch.float16) for l in layers}

    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for l in layers:
        def _make_hook(layer_id: int):
            def _hook(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                captured[layer_id] = h[:, :L, :].detach()
            return _hook
        hooks.append(model.encoder.block[l].register_forward_hook(_make_hook(l)))

    try:
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            ctx = torch.from_numpy(series[start:end]).to(device=device, dtype=torch.float32)
            input_ids, attn_mask, _ = tokenizer.encode(ctx)
            model.encoder(input_ids=input_ids, attention_mask=attn_mask)
            for l in layers:
                out[l][start:end] = captured[l].to(dtype=torch.float16, device="cpu")
    finally:
        for h in hooks:
            h.remove()
    return out


def train_topk_sae(
    acts_train: torch.Tensor,  # (N_train, L, d_model) on CPU float16
    acts_eval: torch.Tensor,   # (N_eval, L, d_model) on CPU float16
    d_sae: int = 4096,
    k: int = 32,
    epochs: int = 8,
    batch_tokens: int = 4096,
    lr: float = 3e-4,
    device: str = "cuda",
) -> Tuple[TopKSAE, Dict[str, float]]:
    """Train a TopK SAE with dead-feature auxiliary loss and unit-norm decoder columns."""
    d_model = acts_train.shape[-1]
    X_tr = acts_train.reshape(-1, d_model)
    X_ev = acts_eval.reshape(-1, d_model)
    n_tokens = X_tr.shape[0]
    print(f"  Training TopK SAE: d_model={d_model}, d_sae={d_sae}, k={k}, train_tokens={n_tokens:,}")

    sae = TopKSAE(d_model=d_model, d_sae=d_sae, k=k).to(device)
    # Initialize decoder bias with geometric/sample mean of activations
    with torch.no_grad():
        sample_idx = torch.randperm(n_tokens)[: min(50000, n_tokens)]
        sae.b_dec.copy_(X_tr[sample_idx].float().mean(dim=0).to(device))

    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    steps_since_active = torch.zeros(d_sae, device=device)
    dead_threshold = 200  # batches

    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(n_tokens)
        ep_loss = 0.0
        n_batches = 0
        for b0 in range(0, n_tokens - batch_tokens + 1, batch_tokens):
            idx = perm[b0 : b0 + batch_tokens]
            xb = X_tr[idx].to(device=device, dtype=torch.float32)
            dead_mask = steps_since_active > dead_threshold
            _, z, losses = sae(xb, dead_mask=dead_mask)
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            opt.step()
            sae.normalize_decoder_()

            active_now = (z > 0).any(dim=0)
            steps_since_active = torch.where(active_now, torch.zeros_like(steps_since_active), steps_since_active + 1)
            ep_loss += float(losses["recon_loss"].item())
            n_batches += 1
        print(f"    Epoch {ep+1}/{epochs}: recon_mse={ep_loss/max(1,n_batches):.5f}, dead={(steps_since_active>dead_threshold).sum().item()}/{d_sae}")

    # Evaluate on held-out eval tokens
    sae.eval()
    total_mse = 0.0
    total_var = 0.0
    mean_ev = X_ev.float().mean(dim=0, keepdim=True).to(device)
    fire_counts = torch.zeros(d_sae, device=device)
    n_ev = X_ev.shape[0]
    with torch.no_grad():
        for b0 in range(0, n_ev, batch_tokens):
            xb = X_ev[b0 : b0 + batch_tokens].to(device=device, dtype=torch.float32)
            x_hat, z, _ = sae(xb)
            total_mse += float(((xb - x_hat) ** 2).sum().item())
            total_var += float(((xb - mean_ev) ** 2).sum().item())
            fire_counts += (z > 0).float().sum(dim=0)

    r2 = 1.0 - total_mse / (total_var + 1e-8)
    mse = total_mse / (n_ev * d_model)
    dead_frac = float((fire_counts == 0).float().mean().item())
    alive_count = int((fire_counts > 0).sum().item())
    metrics = {
        "eval_r2": float(r2),
        "eval_mse": float(mse),
        "l0": float(k),
        "dead_frac": dead_frac,
        "alive_features": alive_count,
        "train_seconds": float(time.time() - t0),
    }
    print(f"  Eval metrics: R²={r2:.4f}, MSE={mse:.5f}, alive={alive_count}/{d_sae} (dead={dead_frac:.1%})")
    return sae, metrics


@torch.no_grad()
def evaluate_downstream_forecast_impact(
    model: nn.Module,
    tokenizer: ChronosMeanScaleTokenizer,
    sae: TopKSAE,
    layer_idx: int,
    series_eval: np.ndarray,
    horizon: int = 24,
    n_samples: int = 160,
    device: str = "cuda",
) -> Dict[str, float]:
    """Measure Chronos-T5 forecast MSE degradation when replacing layer activations with SAE reconstruction vs zero ablation."""
    ctx_len = series_eval.shape[1] - horizon
    ctx_np = series_eval[:n_samples, :ctx_len]
    tgt_np = series_eval[:n_samples, ctx_len:]
    ctx = torch.from_numpy(ctx_np).to(device=device, dtype=torch.float32)
    tgt = torch.from_numpy(tgt_np).to(device=device, dtype=torch.float32)
    input_ids, attn_mask, scale = tokenizer.encode(ctx)

    def _run_forecast(mode: str) -> torch.Tensor:
        hooks = []
        if mode != "clean":
            def _hook(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                h_ctx = h[:, :ctx_len, :]
                if mode == "sae_recon":
                    flat = h_ctx.reshape(-1, h_ctx.shape[-1]).float()
                    rec = sae.decode(sae.encode(flat)).reshape_as(h_ctx).to(h.dtype)
                    h_new = torch.cat([rec, h[:, ctx_len:, :]], dim=1)
                elif mode == "zero_ablate":
                    h_new = torch.cat([torch.zeros_like(h_ctx), h[:, ctx_len:, :]], dim=1)
                else:
                    h_new = h
                return (h_new,) + output[1:] if isinstance(output, tuple) else h_new
            hooks.append(model.encoder.block[layer_idx].register_forward_hook(_hook))
        try:
            preds = []
            bs = 64
            for i in range(0, n_samples, bs):
                enc_out = model.encoder(input_ids=input_ids[i:i+bs], attention_mask=attn_mask[i:i+bs])
                gen = model.generate(
                    encoder_outputs=BaseModelOutput(last_hidden_state=enc_out.last_hidden_state),
                    attention_mask=attn_mask[i:i+bs],
                    max_new_tokens=horizon + 1,
                    do_sample=False,
                )
                # T5 generate starts with decoder_start_token_id (0), then horizon tokens
                toks = gen[:, 1 : 1 + horizon]
                preds.append(tokenizer.decode(toks, scale[i:i+bs]))
            return torch.cat(preds, dim=0)
        finally:
            for h in hooks:
                h.remove()

    p_clean = _run_forecast("clean")
    p_sae = _run_forecast("sae_recon")
    p_zero = _run_forecast("zero_ablate")

    # Normalize errors per series std
    stds = ctx.std(dim=-1, keepdim=True).clamp(min=1e-4)
    mse_clean = float((((p_clean - tgt) / stds) ** 2).mean().item())
    mse_sae = float((((p_sae - tgt) / stds) ** 2).mean().item())
    mse_zero = float((((p_zero - tgt) / stds) ** 2).mean().item())
    fid = 1.0 - max(0.0, mse_sae - mse_clean) / max(1e-6, mse_zero - mse_clean)
    return {
        "clean_nmse": mse_clean,
        "sae_recon_nmse": mse_sae,
        "zero_ablate_nmse": mse_zero,
        "delta_nmse_sae": mse_sae - mse_clean,
        "delta_nmse_zero": mse_zero - mse_clean,
        "forecast_recovery_fidelity": float(np.clip(fid, 0.0, 1.0)),
    }


@torch.no_grad()
def compute_feature_activations(
    sae: TopKSAE,
    acts: torch.Tensor,  # (N, L, d_model) CPU fp16
    batch_size: int = 256,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-series max activation (N, d_sae) and mean activation (N, d_sae) in float32."""
    N, L, d_model = acts.shape
    d_sae = sae.d_sae
    max_acts = np.zeros((N, d_sae), dtype=np.float32)
    mean_acts = np.zeros((N, d_sae), dtype=np.float32)
    sae.eval()
    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        xb = acts[i:j].to(device=device, dtype=torch.float32)
        flat = xb.reshape(-1, d_model)
        z = sae.encode(flat).reshape(j - i, L, d_sae)
        max_acts[i:j] = z.max(dim=1).values.cpu().numpy()
        mean_acts[i:j] = z.mean(dim=1).cpu().numpy()
    return max_acts, mean_acts


@torch.no_grad()
def compute_causal_forecast_steering(
    model: nn.Module,
    tokenizer: ChronosMeanScaleTokenizer,
    sae: TopKSAE,
    layer_idx: int,
    feature_ids: List[int],
    ett_eval_series: np.ndarray,
    horizon: int = 32,
    alpha_mult: float = 2.0,
    device: str = "cuda",
) -> Dict[int, Dict[str, Any]]:
    """Steer Chronos-T5 encoder at `layer_idx` along +alpha * w_dec[f] across 8 probe contexts
    (4 neutral flat/low-noise + 4 real ETT windows) and quantify forecast shifts Δŷ.
    """
    rng = np.random.default_rng(777)
    L = 128
    # 4 neutral flat/mildly noisy probe contexts + 4 real ETT probe contexts
    neutral_ctxs = [
        (5.0 + rng.normal(0.0, 0.08, size=L)).astype(np.float32) for _ in range(4)
    ]
    ett_ctxs = [ett_eval_series[i] for i in np.linspace(0, len(ett_eval_series) - 1, 4).astype(int)]
    probe_np = np.stack(neutral_ctxs + ett_ctxs, axis=0)  # (8, 128)
    probe_ctx = torch.from_numpy(probe_np).to(device=device, dtype=torch.float32)
    input_ids, attn_mask, scale = tokenizer.encode(probe_ctx)
    n_probes = probe_np.shape[0]

    # Baseline clean forecast + measure mean residual norm at layer_idx
    layer_norm_holder = []
    def _norm_hook(_m, _i, output):
        h = output[0] if isinstance(output, tuple) else output
        layer_norm_holder.append(h[:, :L, :].float().norm(dim=-1).mean().item())
    hk = model.encoder.block[layer_idx].register_forward_hook(_norm_hook)
    enc_base = model.encoder(input_ids=input_ids, attention_mask=attn_mask)
    hk.remove()
    mean_norm = float(layer_norm_holder[0])
    gen_base = model.generate(
        encoder_outputs=BaseModelOutput(last_hidden_state=enc_base.last_hidden_state),
        attention_mask=attn_mask,
        max_new_tokens=horizon + 1,
        do_sample=False,
    )
    base_fc = tokenizer.decode(gen_base[:, 1 : 1 + horizon], scale).cpu().numpy()  # (8, H)
    # Normalization scale per probe context
    probe_scales = np.maximum(np.std(probe_np, axis=1, keepdims=True), 0.25)  # (8, 1)

    W_dec = F.normalize(sae.W_dec.detach().float(), dim=-1).to(device)  # (d_sae, d_model)
    t_grid = np.linspace(0.0, 1.0, horizon)
    freqs = np.fft.rfftfreq(horizon, d=1.0)
    low_m = (freqs > 0) & (freqs <= 1.0 / 10.0)
    high_m = freqs >= 1.0 / 6.0

    results: Dict[int, Dict[str, Any]] = {}
    # Process features in batches of 16 (16 * 8 = 128 sequences per forward)
    batch_f = 16
    for b0 in range(0, len(feature_ids), batch_f):
        f_batch = feature_ids[b0 : b0 + batch_f]
        B = len(f_batch)
        # Repeat probe contexts B times
        in_rep = input_ids.repeat(B, 1)
        am_rep = attn_mask.repeat(B, 1)
        sc_rep = scale.repeat(B, 1)
        # Build steering vectors (B * n_probes, 1, d_model)
        f_vecs = W_dec[f_batch]  # (B, d_model)
        steer_vecs = f_vecs.unsqueeze(1).repeat(1, n_probes, 1).reshape(B * n_probes, 1, -1)
        steer_delta = steer_vecs * (alpha_mult * mean_norm)

        def _steer_hook(_m, _i, output):
            h = output[0] if isinstance(output, tuple) else output
            h_new = h.clone()
            h_new[:, :L, :] = h_new[:, :L, :] + steer_delta.to(h.dtype)
            return (h_new,) + output[1:] if isinstance(output, tuple) else h_new

        hk = model.encoder.block[layer_idx].register_forward_hook(_steer_hook)
        try:
            enc_st = model.encoder(input_ids=in_rep, attention_mask=am_rep)
        finally:
            hk.remove()
        gen_st = model.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=enc_st.last_hidden_state),
            attention_mask=am_rep,
            max_new_tokens=horizon + 1,
            do_sample=False,
        )
        st_fc = tokenizer.decode(gen_st[:, 1 : 1 + horizon], sc_rep).cpu().numpy().reshape(B, n_probes, horizon)

        for idx_in_b, fid in enumerate(f_batch):
            diff = (st_fc[idx_in_b] - base_fc) / probe_scales  # (8, H)
            d_level = float(np.mean(diff))
            slopes = [float(np.polyfit(t_grid, diff[p], 1)[0]) for p in range(n_probes)]
            d_slope = float(np.mean(slopes))
            d_std = float(np.mean(np.std(st_fc[idx_in_b] / probe_scales, axis=1) - np.std(base_fc / probe_scales, axis=1)))
            # Spectral power change on detrended forecast diff
            low_pows, high_pows = [], []
            for p in range(n_probes):
                dd = diff[p] - np.polyval(np.polyfit(t_grid, diff[p], 1), t_grid)
                pw = np.abs(np.fft.rfft(dd)) ** 2 / horizon
                low_pows.append(float(np.sum(pw[low_m])))
                high_pows.append(float(np.sum(pw[high_m])))
            d_low_fft = float(np.mean(low_pows))
            d_high_fft = float(np.mean(high_pows))
            d_max_spike = float(np.mean(np.max(diff - np.median(diff, axis=1, keepdims=True), axis=1)))
            d_min_dip = float(np.mean(np.min(diff - np.median(diff, axis=1, keepdims=True), axis=1)))
            mag = float(np.mean(np.abs(diff)))
            # Consistency across the 8 probe contexts (cosine similarity of diff curves)
            norms = np.linalg.norm(diff, axis=1, keepdims=True) + 1e-6
            dn = diff / norms
            cos_mat = dn @ dn.T
            consistency = float((np.sum(cos_mat) - n_probes) / (n_probes * (n_probes - 1)))

            summary = (
                f"Causal forecast shift under +α steering (mean |Δŷ|={mag:.2f}σ, cross-context consistency={consistency:+.2f}): "
                f"Δlevel={d_level:+.2f}σ, Δslope={d_slope:+.2f}σ/horizon, Δvolatility(std)={d_std:+.2f}σ, "
                f"Δlow_freq_osc={d_low_fft:.2f}, Δhigh_freq_osc={d_high_fft:.2f}, "
                f"Δmax_upward_spike={d_max_spike:+.2f}σ, Δmin_downward_dip={d_min_dip:+.2f}σ."
            )
            results[int(fid)] = {
                "magnitude": mag,
                "consistency": consistency,
                "d_level": d_level,
                "d_slope": d_slope,
                "d_std": d_std,
                "d_low_fft": d_low_fft,
                "d_high_fft": d_high_fft,
                "d_max_spike": d_max_spike,
                "d_min_dip": d_min_dip,
                "summary": summary,
            }
    return results


def build_reference_description(
    concept_tag: str,
    stats_list: List[Dict[str, float]],
    is_real_ett: bool = False,
) -> str:
    """Build a concise, clean ground-truth reference description for a feature."""
    if concept_tag in CONCEPT_DESCRIPTIONS:
        base = CONCEPT_DESCRIPTIONS[concept_tag]
        mean_slope = float(np.mean([s["lin_slope_z"] for s in stats_list]))
        mean_per = float(np.mean([s["dom_period"] for s in stats_list]))
        return f"{base} (Mean activating slope {mean_slope:+.2f}σ, dominant period {mean_per:.1f})."
    if "+" in concept_tag:
        c1, c2 = concept_tag.split("+", 1)
        d1 = CONCEPT_DESCRIPTIONS.get(c1, c1)
        d2 = CONCEPT_DESCRIPTIONS.get(c2, c2)
        return f"Composite pattern combining {c1.replace('_', ' ')} and {c2.replace('_', ' ')}: {d1} Also exhibits: {d2}"
    # Real ETT or complex feature: empirical behavioral characterization from aggregated statistics
    ms = float(np.mean([s["lin_slope_z"] for s in stats_list]))
    mr2 = float(np.mean([s["lin_r2"] for s in stats_list]))
    mstep = float(np.mean([s["max_step_z"] for s in stats_list]))
    mper = float(np.mean([s["dom_period"] for s in stats_list]))
    mlow = float(np.mean([s["low_pow_frac"] for s in stats_list]))
    mhigh = float(np.mean([s["high_pow_frac"] for s in stats_list]))
    mvol = float(np.mean([s["vol_ratio"] for s in stats_list]))
    mspk = float(np.mean([s["pos_spike_z"] for s in stats_list]))
    mdip = float(np.mean([s["neg_dip_z"] for s in stats_list]))
    traits = []
    if abs(ms) > 1.2 and mr2 > 0.35:
        traits.append("upward trend" if ms > 0 else "downward trend")
    if abs(mstep) > 1.5:
        traits.append("abrupt upward level shift" if mstep > 0 else "abrupt downward level shift")
    if mlow > 0.45:
        traits.append(f"low-frequency periodic cycle (period ~{mper:.0f})")
    elif mhigh > 0.40:
        traits.append(f"high-frequency rapid oscillation (period ~{mper:.0f})")
    if mvol > 2.2:
        traits.append("localized high-volatility regime shift")
    if mspk > 3.5:
        traits.append("sharp positive spike impulse")
    if mdip < -3.5:
        traits.append("sharp negative dip anomaly")
    if not traits:
        traits.append("stationary fluctuating real-world load/temperature sensor pattern")
    prefix = "Real-world electricity sensor pattern featuring " if is_real_ett else "Temporal pattern featuring "
    return prefix + ", ".join(traits) + "."


def main() -> None:
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("results/chronos", exist_ok=True)
    print("=== Stage A1: Chronos-T5-Small TopK SAE & Feature Profiling ===")

    # 1. Build datasets
    print("[1] Generating synthetic diagnostic suite + loading ETT & TimeSeriesExam1...")
    syn_x, syn_meta = generate_synthetic_suite(n_per_concept=400, n_per_pair=200, length=128, seed=42)
    ett_x, ett_meta = load_ett_windows(ett_dir="datasets/ett", length=128, n_total=3900, seed=42)
    ood_x, ood_meta = load_timeseries_exam_ood(path="datasets/timeseries_exam", length=128)

    all_x = np.concatenate([syn_x, ett_x], axis=0)
    all_meta = syn_meta + ett_meta
    train_idx = [i for i, m in enumerate(all_meta) if m["split"] == "train"]
    eval_idx = [i for i, m in enumerate(all_meta) if m["split"] == "eval"]
    print(f"  Total series: {len(all_x)} (train={len(train_idx)}, eval={len(eval_idx)}), OOD TimeSeriesExam={len(ood_x)}")

    # 2. Load Chronos-T5-Small & extract encoder activations (Layers 3 and 5)
    print("[2] Loading amazon/chronos-t5-small and extracting Layer 3 & Layer 5 activations...")
    cfg = AutoConfig.from_pretrained("amazon/chronos-t5-small")
    cc = getattr(cfg, "chronos_config", {}) or {}
    tokenizer = ChronosMeanScaleTokenizer(
        n_tokens=int(cc.get("n_tokens", 4096)),
        n_special_tokens=int(cc.get("n_special_tokens", 2)),
        low_limit=float(cc.get("low_limit", -15.0)),
        high_limit=float(cc.get("high_limit", 15.0)),
        pad_token_id=int(cc.get("pad_token_id", 0)),
        eos_token_id=int(cc.get("eos_token_id", 1)),
    )
    model = AutoModelForSeq2SeqLM.from_pretrained("amazon/chronos-t5-small").to(device)
    model.eval()

    layers = [3, 5]
    acts_all = extract_chronos_activations(model, tokenizer, all_x, layers=layers, batch_size=128, device=device)

    # 3. Train (or reload) TopK SAEs on both Layer 3 and Layer 5
    sae_results = {}
    saes = {}
    for l in layers:
        ckpt_path = f"results/chronos/topk_sae_layer{l}.pt"
        if os.path.exists(ckpt_path):
            print(f"[3] Reloading trained TopK SAE from {ckpt_path} and verifying eval metrics...")
            sae = TopKSAE(d_model=acts_all[l].shape[-1], d_sae=4096, k=32).to(device)
            sae.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            sae.eval()
            X_ev = acts_all[l][eval_idx].reshape(-1, sae.d_model)
            mean_ev_t = X_ev.float().mean(dim=0, keepdim=True).to(device)
            tot_mse, tot_var = 0.0, 0.0
            fire_c = torch.zeros(sae.d_sae, device=device)
            with torch.no_grad():
                for b0 in range(0, X_ev.shape[0], 4096):
                    xb = X_ev[b0 : b0 + 4096].to(device=device, dtype=torch.float32)
                    xh, z, _ = sae(xb)
                    tot_mse += float(((xb - xh) ** 2).sum().item())
                    tot_var += float(((xb - mean_ev_t) ** 2).sum().item())
                    fire_c += (z > 0).float().sum(dim=0)
            metrics = {
                "eval_r2": float(1.0 - tot_mse / (tot_var + 1e-8)),
                "eval_mse": float(tot_mse / (X_ev.shape[0] * sae.d_model)),
                "l0": 32.0,
                "dead_frac": float((fire_c == 0).float().mean().item()),
                "alive_features": int((fire_c > 0).sum().item()),
            }
        else:
            print(f"[3] Fitting TopK SAE on Chronos Encoder Layer {l}...")
            sae, metrics = train_topk_sae(
                acts_all[l][train_idx],
                acts_all[l][eval_idx],
                d_sae=4096,
                k=32,
                epochs=8,
                batch_tokens=4096,
                lr=3e-4,
                device=device,
            )
            torch.save(sae.state_dict(), ckpt_path)
        fc_metrics = evaluate_downstream_forecast_impact(
            model, tokenizer, sae, layer_idx=l, series_eval=all_x[eval_idx], horizon=24, n_samples=160, device=device
        )
        metrics.update(fc_metrics)
        print(f"  Layer {l} metrics: R²={metrics['eval_r2']:.4f}, forecast_fidelity={fc_metrics['forecast_recovery_fidelity']:.4f}")
        sae_results[f"layer_{l}"] = metrics
        saes[l] = sae

    # Use Layer 5 (final encoder, highest taxonomy coverage per Dissecting Chronos) as primary testbed
    primary_layer = 5
    sae = saes[primary_layer]
    print(f"[4] Profiling features for Primary Layer {primary_layer}...")

    acts_tr = acts_all[primary_layer][train_idx]
    acts_ev = acts_all[primary_layer][eval_idx]
    x_tr = all_x[train_idx]
    x_ev = all_x[eval_idx]
    meta_tr = [all_meta[i] for i in train_idx]
    meta_ev = [all_meta[i] for i in eval_idx]

    max_tr, mean_tr = compute_feature_activations(sae, acts_tr, device=device)
    max_ev, mean_ev = compute_feature_activations(sae, acts_ev, device=device)

    # Compute OOD TimeSeriesExam activations too
    acts_ood = extract_chronos_activations(model, tokenizer, ood_x, layers=[primary_layer], batch_size=128, device=device)[primary_layer]
    max_ood, _ = compute_feature_activations(sae, acts_ood, device=device)

    # Filter active, informative features (fire on 1%..45% of train series & active on eval)
    fire_rate_tr = (max_tr > 0.1).mean(axis=0)
    fire_rate_ev = (max_ev > 0.1).mean(axis=0)
    p99_tr = np.percentile(max_tr, 99, axis=0)
    cand_fids = [
        int(f) for f in range(sae.d_sae)
        if 0.008 <= fire_rate_tr[f] <= 0.45 and fire_rate_ev[f] >= 0.005 and p99_tr[f] > 0.3
    ]
    print(f"  Candidate active features: {len(cand_fids)} / {sae.d_sae}")

    # Compute exact concept selectivity (AUROC) via fast vectorized Mann-Whitney rank formula
    from scipy.stats import rankdata
    all_tags = CONCEPT_LIST + [f"{a}+{b}" for a, b in COMPOSITE_PAIRS] + ["real_ett"]
    tag_masks = {tag: np.array([1 if m["primary_concept"] == tag else 0 for m in meta_tr], dtype=np.float64) for tag in all_tags}
    single_masks = {c: np.array([1 if c in m["concepts"] else 0 for m in meta_tr], dtype=np.float64) for c in CONCEPT_LIST}

    cand_scores = max_tr[:, cand_fids]  # (N_tr, C)
    ranks = np.apply_along_axis(rankdata, 0, cand_scores)  # (N_tr, C)

    def _vec_auc(y_bin: np.ndarray) -> np.ndarray:
        n1 = float(y_bin.sum())
        n0 = float(len(y_bin) - n1)
        if n1 == 0 or n0 == 0:
            return np.full(ranks.shape[1], 0.5)
        r1 = y_bin @ ranks
        return (r1 - n1 * (n1 + 1.0) / 2.0) / (n1 * n0)

    single_aucs = {c: _vec_auc(single_masks[c]) for c in CONCEPT_LIST}
    comp_aucs = {f"{a}+{b}": _vec_auc(tag_masks[f"{a}+{b}"]) for a, b in COMPOSITE_PAIRS}
    ett_aucs = _vec_auc(tag_masks["real_ett"])

    feat_meta_raw = {}
    for c_idx, f in enumerate(cand_fids):
        scores = max_tr[:, f]
        best_single = max(CONCEPT_LIST, key=lambda c: single_aucs[c][c_idx])
        best_single_auc = float(single_aucs[best_single][c_idx])
        best_comp = max([f"{a}+{b}" for a, b in COMPOSITE_PAIRS], key=lambda t: comp_aucs[t][c_idx])
        best_comp_auc = float(comp_aucs[best_comp][c_idx])
        ett_auc = float(ett_aucs[c_idx])
        top10_idx = np.argsort(scores)[-10:][::-1]
        ett_top10_frac = float(np.mean([1 if meta_tr[i]["primary_concept"] == "real_ett" else 0 for i in top10_idx]))

        if ett_top10_frac >= 0.6 and ett_auc >= 0.65:
            bucket = "real_ett"
            primary_tag = "real_ett"
            sel_auc = ett_auc
        elif best_comp_auc > best_single_auc + 0.04 and best_comp_auc >= 0.72:
            bucket = "composite"
            primary_tag = best_comp
            sel_auc = best_comp_auc
        elif best_single_auc >= 0.72:
            bucket = "single"
            primary_tag = best_single
            sel_auc = best_single_auc
        else:
            bucket = "general"
            primary_tag = "real_ett" if ett_top10_frac >= 0.5 else best_single
            sel_auc = max(best_single_auc, ett_auc)

        feat_meta_raw[f] = {
            "fid": f,
            "bucket": bucket,
            "primary_tag": primary_tag,
            "selectivity_auc": sel_auc,
            "best_single": best_single,
            "best_single_auc": best_single_auc,
            "ett_auc": ett_auc,
            "ett_top10_frac": ett_top10_frac,
            "fire_rate_tr": float(fire_rate_tr[f]),
            "fire_rate_ev": float(fire_rate_ev[f]),
        }

    # Select 80 stratified HELD-OUT TEST features + up to 480 TRAIN features (strictly disjoint)
    rng = np.random.default_rng(42)
    test_fids: List[int] = []

    # 48 single-concept test features (4 per concept where available)
    by_concept: Dict[str, List[int]] = {c: [] for c in CONCEPT_LIST}
    for f, info in feat_meta_raw.items():
        if info["bucket"] == "single":
            by_concept[info["primary_tag"]].append(f)
    for c in CONCEPT_LIST:
        by_concept[c].sort(key=lambda f: feat_meta_raw[f]["selectivity_auc"], reverse=True)
        # Take interleaved ranks so train and test both get high-selectivity features!
        c_list = by_concept[c]
        chosen = [c_list[i] for i in range(1, min(len(c_list), 9), 2)][:4]
        test_fids.extend(chosen)

    # Top up single if < 48
    if len(test_fids) < 48:
        rem = [f for f, info in feat_meta_raw.items() if info["bucket"] == "single" and f not in test_fids]
        rem.sort(key=lambda f: feat_meta_raw[f]["selectivity_auc"], reverse=True)
        test_fids.extend(rem[1::2][: 48 - len(test_fids)])

    # 16 composite features
    comp_list = [f for f, info in feat_meta_raw.items() if info["bucket"] == "composite" and f not in test_fids]
    comp_list.sort(key=lambda f: feat_meta_raw[f]["selectivity_auc"], reverse=True)
    test_fids.extend(comp_list[1::2][:16])

    # 16 real-ETT features
    ett_list = [f for f, info in feat_meta_raw.items() if info["bucket"] == "real_ett" and f not in test_fids]
    ett_list.sort(key=lambda f: feat_meta_raw[f]["selectivity_auc"], reverse=True)
    test_fids.extend(ett_list[1::2][:16])

    # If still < 80, top up from general high-selectivity features
    if len(test_fids) < 80:
        gen_list = [f for f in cand_fids if f not in test_fids]
        gen_list.sort(key=lambda f: feat_meta_raw[f]["selectivity_auc"], reverse=True)
        test_fids.extend(gen_list[1::2][: 80 - len(test_fids)])
    test_fids = test_fids[:80]
    test_set = set(test_fids)

    # Train features: up to 480 disjoint active features, prioritized by selectivity
    train_pool = [f for f in cand_fids if f not in test_set]
    train_pool.sort(key=lambda f: feat_meta_raw[f]["selectivity_auc"], reverse=True)
    train_fids = train_pool[:480]
    selected_fids = train_fids + test_fids
    print(f"  Selected train_fids={len(train_fids)}, test_fids={len(test_fids)}")
    test_buckets = {b: sum(1 for f in test_fids if feat_meta_raw[f]["bucket"] == b) for b in ["single", "composite", "real_ett", "general"]}
    print(f"  Test feature breakdown: {test_buckets}")

    # 5. Compute causal forecast steering for all selected features (train + test)
    print(f"[5] Running causal forecast steering on {len(selected_fids)} features...")
    ett_eval_series = np.stack([x_ev[i] for i, m in enumerate(meta_ev) if m["primary_concept"] == "real_ett"], axis=0)
    steering_map = compute_causal_forecast_steering(
        model, tokenizer, sae, layer_idx=primary_layer, feature_ids=selected_fids,
        ett_eval_series=ett_eval_series, horizon=32, alpha_mult=2.0, device=device,
    )

    # 6. Compute decoder vectors, mean activating residual states, nearest neighbors, and evaluation windows
    print("[6] Building feature profiles, nearest-neighbor pairs, and shortcut-proof random-offset eval windows...")
    W_dec = F.normalize(sae.W_dec.detach().float(), dim=-1).cpu()  # (4096, 512)
    cand_W = W_dec[cand_fids]  # (C, 512)
    cand_fid_arr = np.array(cand_fids)

    # Compute mean activating residual state h_bar for each selected feature
    h_bars: Dict[int, torch.Tensor] = {}
    sae.eval()
    with torch.no_grad():
        for f in selected_fids:
            top_idx = np.argsort(max_tr[:, f])[-16:].copy()
            h_sub = acts_tr[top_idx.tolist()].to(device=device, dtype=torch.float32)  # (16, L, d)
            z_sub = sae.encode(h_sub.reshape(-1, h_sub.shape[-1]))[:, f].reshape(16, -1)
            weights = z_sub.clamp(min=0.0)
            w_sum = weights.sum().clamp(min=1e-6)
            h_bar = (h_sub * weights.unsqueeze(-1)).sum(dim=(0, 1)) / w_sum
            h_bars[f] = F.normalize(h_bar, dim=-1).cpu()

    # Build full profiles + eval items
    profiles: Dict[str, Any] = {"train": [], "test": []}
    for split_name, fid_list in [("train", train_fids), ("test", test_fids)]:
        for f in fid_list:
            info = feat_meta_raw[f]
            scores_tr = max_tr[:, f]
            top5_tr = np.argsort(scores_tr)[-5:][::-1].copy()
            # Contrastive non-activating examples (score == 0, diverse concepts)
            zero_idx = np.where(scores_tr <= 1e-4)[0]
            neg3_tr = rng.choice(zero_idx, size=min(3, len(zero_idx)), replace=False) if len(zero_idx) >= 3 else np.argsort(scores_tr)[:3]

            # Extract token-level activation traces for top-5 profiling series
            with torch.no_grad():
                h_top5 = acts_tr[top5_tr.tolist()].to(device=device, dtype=torch.float32)
                z_top5 = sae.encode(h_top5.reshape(-1, h_top5.shape[-1]))[:, f].reshape(len(top5_tr), -1).detach().cpu().numpy()

            top5_struct = [format_ts_structured(x_tr[i], act_trace=z_top5[k]) for k, i in enumerate(top5_tr)]
            top5_raw = [format_ts_raw(x_tr[i]) for i in top5_tr]
            neg3_struct = [format_ts_structured(x_tr[i]) for i in neg3_tr]
            top5_stats = [compute_ts_stats(x_tr[i]) for i in top5_tr]

            gt_desc = build_reference_description(
                info["primary_tag"], top5_stats, is_real_ett=(info["bucket"] == "real_ett")
            )

            # Nearest active neighbor in decoder space (excluding self)
            cos_all = (W_dec[f : f + 1] @ cand_W.T).squeeze(0).numpy()
            order = np.argsort(cos_all)[::-1]
            nn_fid = int(cand_fid_arr[order[1]]) if int(cand_fid_arr[order[0]]) == f else int(cand_fid_arr[order[0]])
            nn_cos = float(cos_all[order[1]] if int(cand_fid_arr[order[0]]) == f else cos_all[order[0]])

            # Also compute max cosine similarity to TRAIN set (for hard generalization stratification)
            tr_W = W_dec[train_fids]
            tr_cos = (W_dec[f : f + 1] @ tr_W.T).squeeze(0).numpy()
            if f in train_fids:
                max_train_cos = float(np.sort(tr_cos)[-2])
            else:
                max_train_cos = float(np.max(tr_cos))

            # Build held-out evaluation windows ONLY for test features
            eval_detection_random = []
            eval_detection_naive_centered = []
            eval_discrimination_pair = None
            eval_ood_summary = None

            if split_name == "test":
                scores_ev = max_ev[:, f]
                top_ev = np.argsort(scores_ev)[-6:][::-1].copy()
                pos_ev = top_ev[:2].copy()  # 2 strongly activating held-out series
                zero_ev = np.where(scores_ev <= 1e-4)[0]
                neg_ev = rng.choice(zero_ev, size=min(2, len(zero_ev)), replace=False) if len(zero_ev) >= 2 else np.argsort(scores_ev)[:2]

                # Token-level activation traces on pos_ev for window construction
                with torch.no_grad():
                    h_pe = acts_ev[pos_ev.tolist()].to(device=device, dtype=torch.float32)
                    z_pe = sae.encode(h_pe.reshape(-1, h_pe.shape[-1]))[:, f].reshape(len(pos_ev), -1).detach().cpu().numpy()

                win_len = 64
                # 1) Shortcut-proof RANDOM-OFFSET natural windows (no peak centering, no highlighting!)
                for lbl, idx_arr in [(1, pos_ev), (0, neg_ev)]:
                    for k_i, s_idx in enumerate(idx_arr):
                        x_full = x_ev[int(s_idx)]
                        # Uniform random offset in [0, 128 - 64]
                        offset = int(rng.integers(0, len(x_full) - win_len + 1))
                        w_seg = x_full[offset : offset + win_len]
                        # For positive windows, ensure the feature actually fired somewhere inside the window
                        # by resampling random offset if zero activation inside (still uniform over valid offsets, NEVER centered!)
                        if lbl == 1:
                            valid_offsets = [o for o in range(0, len(x_full) - win_len + 1) if z_pe[k_i, o : o + win_len].max() > 0.05]
                            if valid_offsets:
                                offset = int(valid_offsets[int(rng.integers(0, len(valid_offsets)))])
                                w_seg = x_full[offset : offset + win_len]
                            peak_rel_in_win = float(np.argmax(z_pe[k_i, offset : offset + win_len]) / win_len)
                            act_frac = float((z_pe[k_i, offset : offset + win_len] > 0.05).mean())
                        else:
                            peak_rel_in_win = float(rng.uniform(0.0, 1.0))
                            act_frac = 0.0
                        eval_detection_random.append({
                            "label": lbl,
                            "offset": offset,
                            "peak_rel_in_win": peak_rel_in_win,
                            "act_frac": act_frac,
                            "window_std": float(np.std(w_seg)),
                            "summary": format_ts_structured(w_seg, act_trace=None),
                            "concept": meta_ev[int(s_idx)]["primary_concept"],
                        })

                # 2) Naive PEAK-CENTERED + HIGHLIGHTED windows (strictly for Chen 2026 shortcut audit!)
                for lbl, idx_arr in [(1, pos_ev), (0, neg_ev)]:
                    for k_i, s_idx in enumerate(idx_arr):
                        x_full = x_ev[int(s_idx)]
                        if lbl == 1:
                            pk = int(np.argmax(z_pe[k_i]))
                            offset = int(np.clip(pk - win_len // 2, 0, len(x_full) - win_len))
                            peak_rel = float((pk - offset) / win_len)  # centered near 0.50!
                            n_hi = int((z_pe[k_i, offset : offset + win_len] > 0.1).sum())
                        else:
                            offset = int(rng.integers(0, len(x_full) - win_len + 1))
                            peak_rel = float(rng.uniform(0.0, 1.0))
                            n_hi = 0
                        w_seg = x_full[offset : offset + win_len]
                        eval_detection_naive_centered.append({
                            "label": lbl,
                            "offset": offset,
                            "peak_rel_in_win": peak_rel,
                            "n_highlighted": n_hi,
                            "summary": format_ts_structured(w_seg, act_trace=None) + f" | Highlighted_peak_pos={peak_rel:.2f}, n_active={n_hi}",
                        })

                # 3) Nearest-Neighbor Discrimination pair (f vs nn_fid on held-out eval series)
                scores_nn = max_ev[:, nn_fid]
                # Pick a held-out series strongly activating f (not nn) and one strongly activating nn (not f)
                f_spec = scores_ev - 0.5 * scores_nn
                nn_spec = scores_nn - 0.5 * scores_ev
                ex_f_idx = int(np.argmax(f_spec))
                ex_nn_idx = int(np.argmax(nn_spec))
                eval_discrimination_pair = {
                    "nn_fid": nn_fid,
                    "nn_cos": nn_cos,
                    "nn_primary_tag": feat_meta_raw[nn_fid]["primary_tag"],
                    "target_summary": format_ts_structured(x_ev[ex_f_idx], act_trace=None),
                    "neighbor_summary": format_ts_structured(x_ev[ex_nn_idx], act_trace=None),
                    "target_concept": meta_ev[ex_f_idx]["primary_concept"],
                    "neighbor_concept": meta_ev[ex_nn_idx]["primary_concept"],
                }

                # 4) OOD TimeSeriesExam top-activating concepts
                top_ood = np.argsort(max_ood[:, f])[-3:][::-1]
                eval_ood_summary = {
                    "top_ood_max_act": float(max_ood[top_ood[0], f]),
                    "top_ood_concepts": [ood_meta[int(i)]["relevant_concepts"] for i in top_ood],
                    "top_ood_subcategories": [ood_meta[int(i)]["subcategory"] for i in top_ood],
                }

            profiles[split_name].append({
                "fid": f,
                "bucket": info["bucket"],
                "primary_tag": info["primary_tag"],
                "best_single": info["best_single"],
                "selectivity_auc": info["selectivity_auc"],
                "fire_rate_tr": info["fire_rate_tr"],
                "fire_rate_ev": info["fire_rate_ev"],
                "max_train_cos": max_train_cos,
                "nn_fid": nn_fid,
                "nn_cos": nn_cos,
                "gt_description": gt_desc,
                "top5_struct": top5_struct,
                "top5_raw": top5_raw,
                "neg3_struct": neg3_struct,
                "steering": steering_map[f],
                "eval_detection_random": eval_detection_random,
                "eval_detection_naive_centered": eval_detection_naive_centered,
                "eval_discrimination_pair": eval_discrimination_pair,
                "eval_ood_summary": eval_ood_summary,
            })

    # Save tensors for D2 cross-modal latent verbalizer & B3 k-NN baseline
    torch.save({
        "layer": primary_layer,
        "d_model": sae.d_model,
        "train_fids": train_fids,
        "test_fids": test_fids,
        "W_dec_train": torch.stack([W_dec[f] for f in train_fids]),
        "W_dec_test": torch.stack([W_dec[f] for f in test_fids]),
        "h_bar_train": torch.stack([h_bars[f] for f in train_fids]),
        "h_bar_test": torch.stack([h_bars[f] for f in test_fids]),
    }, "results/chronos/feature_vectors.pt")

    with open("results/chronos/feature_profiles.json", "w") as f_out:
        json.dump({
            "primary_layer": primary_layer,
            "sae_metrics": sae_results,
            "test_buckets": test_buckets,
            "profiles": profiles,
        }, f_out, indent=2)

    print("=== Stage A1 (Chronos-T5) COMPLETED successfully! ===")


if __name__ == "__main__":
    main()
