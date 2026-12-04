"""Time-series corpus construction (synthetic diagnostic concepts + ETT + TimeSeriesExam1)
and structured statistical/spectral domain descriptors (zero ground-truth label leakage).
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from datasets import load_from_disk


# 12 canonical controlled temporal concepts with clear natural-language reference descriptions
CONCEPT_DESCRIPTIONS: Dict[str, str] = {
    "upward_linear_trend": "Steady upward linear trend where the series increases consistently over time.",
    "downward_linear_trend": "Steady downward linear trend where the series decreases consistently over time.",
    "low_freq_seasonality": "Smooth low-frequency periodic seasonal oscillation with a long cycle period (20 to 36 steps).",
    "high_freq_oscillation": "Rapid high-frequency periodic oscillation with a short cycle period (4 to 9 steps).",
    "upward_level_shift": "Abrupt positive step-change (upward level shift) where the baseline jumps permanently higher.",
    "downward_level_shift": "Abrupt negative step-change (downward level shift) where the baseline drops permanently lower.",
    "positive_spike_anomaly": "Isolated sharp upward impulse spike anomaly briefly jumping far above the baseline before returning.",
    "negative_dip_anomaly": "Isolated sharp downward dip anomaly briefly plunging far below the baseline before recovering.",
    "high_volatility_burst": "Localized burst of high volatility where variance and fluctuation amplitude surge sharply in one segment.",
    "damped_oscillation": "Decaying damped oscillation whose periodic wave amplitude shrinks exponentially over time.",
    "accelerating_growth": "Nonlinear convex accelerating upward curve whose rate of increase grows steeper toward the end.",
    "white_noise_stationary": "Stationary flat random white noise with near-zero autocorrelation, no trend, and no dominant cycle.",
}

CONCEPT_LIST: List[str] = list(CONCEPT_DESCRIPTIONS.keys())

COMPOSITE_PAIRS: List[Tuple[str, str]] = [
    ("upward_linear_trend", "low_freq_seasonality"),
    ("downward_linear_trend", "low_freq_seasonality"),
    ("upward_linear_trend", "high_freq_oscillation"),
    ("low_freq_seasonality", "positive_spike_anomaly"),
    ("upward_level_shift", "high_volatility_burst"),
    ("downward_level_shift", "negative_dip_anomaly"),
]


def _gen_single_concept(concept: str, length: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, 1.0, length)
    noise = rng.normal(0.0, rng.uniform(0.08, 0.20), size=length)

    if concept == "upward_linear_trend":
        slope = rng.uniform(2.5, 5.0)
        x = slope * (t - 0.5) + noise
    elif concept == "downward_linear_trend":
        slope = rng.uniform(2.5, 5.0)
        x = -slope * (t - 0.5) + noise
    elif concept == "low_freq_seasonality":
        period = rng.uniform(22.0, 34.0)
        phase = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(1.2, 2.2)
        x = amp * np.sin(2 * np.pi * np.arange(length) / period + phase) + noise
    elif concept == "high_freq_oscillation":
        period = rng.uniform(4.5, 8.0)
        phase = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(1.2, 2.2)
        x = amp * np.sin(2 * np.pi * np.arange(length) / period + phase) + noise
    elif concept == "upward_level_shift":
        cp = int(rng.integers(int(0.25 * length), int(0.75 * length)))
        jump = rng.uniform(2.5, 4.5)
        x = np.zeros(length)
        x[cp:] = jump
        x = x - np.mean(x) + noise
    elif concept == "downward_level_shift":
        cp = int(rng.integers(int(0.25 * length), int(0.75 * length)))
        jump = rng.uniform(2.5, 4.5)
        x = np.zeros(length)
        x[cp:] = -jump
        x = x - np.mean(x) + noise
    elif concept == "positive_spike_anomaly":
        idx = int(rng.integers(int(0.15 * length), int(0.85 * length)))
        width = int(rng.integers(1, 3))
        height = rng.uniform(4.5, 7.5)
        x = noise.copy()
        x[idx : idx + width] += height
    elif concept == "negative_dip_anomaly":
        idx = int(rng.integers(int(0.15 * length), int(0.85 * length)))
        width = int(rng.integers(1, 3))
        height = rng.uniform(4.5, 7.5)
        x = noise.copy()
        x[idx : idx + width] -= height
    elif concept == "high_volatility_burst":
        start = int(rng.integers(int(0.2 * length), int(0.6 * length)))
        dur = int(rng.integers(int(0.2 * length), int(0.35 * length)))
        x = rng.normal(0.0, 0.15, size=length)
        x[start : start + dur] = rng.normal(0.0, rng.uniform(1.6, 2.6), size=min(dur, length - start))
    elif concept == "damped_oscillation":
        period = rng.uniform(10.0, 18.0)
        phase = rng.uniform(0, 2 * np.pi)
        decay = rng.uniform(2.5, 4.5)
        amp = rng.uniform(2.0, 3.2)
        x = amp * np.exp(-decay * t) * np.sin(2 * np.pi * np.arange(length) / period + phase) + noise * 0.6
    elif concept == "accelerating_growth":
        power = rng.uniform(2.5, 4.0)
        scale = rng.uniform(3.0, 5.5)
        x = scale * (t ** power)
        x = x - np.mean(x) + noise
    elif concept == "white_noise_stationary":
        x = rng.normal(0.0, rng.uniform(0.8, 1.5), size=length)
    else:
        raise ValueError(f"Unknown concept: {concept}")

    # Apply random affine baseline shift & scale so Chronos cannot rely on constant absolute offsets
    scale = rng.uniform(0.7, 2.5)
    offset = rng.uniform(-3.0, 10.0)
    return (x * scale + offset).astype(np.float32)


def generate_synthetic_suite(
    n_per_concept: int = 400,
    n_per_pair: int = 200,
    length: int = 128,
    seed: int = 42,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Generate deterministic controlled single-concept + pairwise composite time series."""
    rng = np.random.default_rng(seed)
    series_list: List[np.ndarray] = []
    meta_list: List[Dict[str, Any]] = []

    for concept in CONCEPT_LIST:
        for i in range(n_per_concept):
            x = _gen_single_concept(concept, length, rng)
            series_list.append(x)
            meta_list.append({
                "source": "synthetic_single",
                "concepts": [concept],
                "primary_concept": concept,
                "split": "train" if i < int(0.8 * n_per_concept) else "eval",
            })

    for c1, c2 in COMPOSITE_PAIRS:
        for i in range(n_per_pair):
            x1 = _gen_single_concept(c1, length, rng)
            x2 = _gen_single_concept(c2, length, rng)
            # Combine standardized components with balanced weights
            z1 = (x1 - x1.mean()) / (x1.std() + 1e-6)
            z2 = (x2 - x2.mean()) / (x2.std() + 1e-6)
            x = (z1 + z2) * rng.uniform(0.8, 2.0) + rng.uniform(-2.0, 8.0)
            series_list.append(x.astype(np.float32))
            meta_list.append({
                "source": "synthetic_composite",
                "concepts": [c1, c2],
                "primary_concept": f"{c1}+{c2}",
                "split": "train" if i < int(0.8 * n_per_pair) else "eval",
            })

    return np.stack(series_list, axis=0), meta_list


def load_ett_windows(
    ett_dir: str = "datasets/ett",
    length: int = 128,
    n_total: int = 4000,
    seed: int = 42,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Load non-overlapping/temporally split real-world sliding windows from ETT CSVs."""
    rng = np.random.default_rng(seed + 101)
    files = ["ETTh1.csv", "ETTh2.csv", "ETTm1.csv"]
    channels = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    per_file = n_total // len(files)

    series_list: List[np.ndarray] = []
    meta_list: List[Dict[str, Any]] = []
    for fname in files:
        df = pd.read_csv(os.path.join(ett_dir, fname))
        n_rows = len(df)
        # Strict temporal split: first 75% train, last 20% eval (5% gap to prevent overlap)
        train_end = int(0.75 * n_rows) - length
        eval_start = int(0.80 * n_rows)
        eval_end = n_rows - length

        n_tr = int(0.8 * per_file)
        n_ev = per_file - n_tr

        for split_name, lo, hi, count in [
            ("train", 0, train_end, n_tr),
            ("eval", eval_start, eval_end, n_ev),
        ]:
            for _ in range(count):
                ch = channels[int(rng.integers(0, len(channels)))]
                start = int(rng.integers(lo, hi))
                seg = df[ch].values[start : start + length].astype(np.float32)
                if np.std(seg) < 1e-6:
                    continue
                series_list.append(seg)
                meta_list.append({
                    "source": f"ett_{fname[:-4]}",
                    "channel": ch,
                    "concepts": ["real_ett"],
                    "primary_concept": "real_ett",
                    "split": split_name,
                })

    return np.stack(series_list, axis=0), meta_list


def load_timeseries_exam_ood(
    path: str = "datasets/timeseries_exam",
    length: int = 128,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Load single-series items from TimeSeriesExam1 downsampled cleanly to `length`."""
    ds = load_from_disk(path)["test"]
    series_list: List[np.ndarray] = []
    meta_list: List[Dict[str, Any]] = []
    for row in ds:
        ts = row.get("ts")
        if ts is None or len(ts) < length:
            continue
        arr = np.asarray(ts, dtype=np.float32)
        if not np.all(np.isfinite(arr)) or np.std(arr) < 1e-6:
            continue
        # Clean uniform stride downsampling from 1024 -> 128
        idx = np.linspace(0, len(arr) - 1, length).astype(int)
        seg = arr[idx]
        series_list.append(seg)
        meta_list.append({
            "source": "timeseries_exam",
            "category": row.get("category", ""),
            "subcategory": row.get("subcategory", ""),
            "relevant_concepts": row.get("relevant_concepts", []),
            "concepts": row.get("relevant_concepts", []),
            "primary_concept": row.get("subcategory", "unknown"),
            "split": "ood",
        })
    return np.stack(series_list, axis=0), meta_list


def compute_ts_stats(x: np.ndarray) -> Dict[str, float]:
    """Compute standardized statistical, temporal, changepoint, spike, and FFT features."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    mu = float(np.mean(x))
    sd = float(np.std(x)) + 1e-8
    z = (x - mu) / sd

    t = np.linspace(0.0, 1.0, n)
    # Linear fit
    slope, intercept = np.polyfit(t, z, 1)
    lin_pred = slope * t + intercept
    ss_res = float(np.sum((z - lin_pred) ** 2))
    ss_tot = float(np.sum((z - np.mean(z)) ** 2)) + 1e-8
    lin_r2 = max(0.0, 1.0 - ss_res / ss_tot)

    # Quadratic fit curvature (acceleration)
    q2, _, _ = np.polyfit(t, z, 2)

    # Quarter means & stds
    qs = np.array_split(z, 4)
    q_means = [float(np.mean(q)) for q in qs]
    q_stds = [float(np.std(q)) for q in qs]

    # Step / changepoint detector via sliding window mean difference
    w = max(8, n // 8)
    best_step = 0.0
    best_step_pos = 0.5
    for idx in range(w, n - w):
        diff = float(np.mean(z[idx : idx + w]) - np.mean(z[idx - w : idx]))
        if abs(diff) > abs(best_step):
            best_step = diff
            best_step_pos = idx / float(n)

    # Local spike / dip detector via rolling median residual (width=7)
    pad = 3
    zp = np.pad(z, pad, mode="edge")
    med = np.array([np.median(zp[i : i + 2 * pad + 1]) for i in range(n)])
    resid = z - med
    resid_scale = float(np.median(np.abs(resid)) * 1.4826) + 0.15
    pos_spike_idx = int(np.argmax(resid))
    neg_dip_idx = int(np.argmin(resid))
    pos_spike_z = float(resid[pos_spike_idx] / resid_scale)
    neg_dip_z = float(resid[neg_dip_idx] / resid_scale)

    # Volatility burst ratio
    vol_ratio = float((max(q_stds) + 1e-4) / (min(q_stds) + 0.15))
    peak_vol_q = int(np.argmax(q_stds)) + 1

    # FFT spectral features on linearly detrended standardized series
    detrend = z - lin_pred
    fft_vals = np.abs(np.fft.rfft(detrend)) ** 2
    fft_vals[0] = 0.0
    freqs = np.fft.rfftfreq(n, d=1.0)
    total_pow = float(np.sum(fft_vals)) + 1e-8
    dom_idx = int(np.argmax(fft_vals[1:])) + 1 if len(fft_vals) > 1 else 1
    dom_freq = float(freqs[dom_idx])
    dom_period = float(1.0 / dom_freq) if dom_freq > 1e-6 else float(n)
    dom_pow_frac = float(fft_vals[dom_idx] / total_pow)

    low_mask = (freqs > 0) & (freqs <= 1.0 / 16.0)
    high_mask = freqs >= 1.0 / 10.0
    low_pow_frac = float(np.sum(fft_vals[low_mask]) / total_pow)
    high_pow_frac = float(np.sum(fft_vals[high_mask]) / total_pow)

    # Amplitude decay ratio (second half std / first half std of detrended series)
    half = n // 2
    amp_decay = float((np.std(detrend[half:]) + 1e-4) / (np.std(detrend[:half]) + 1e-4))

    # Lag-1 autocorrelation
    if n > 2:
        ac1 = float(np.corrcoef(z[:-1], z[1:])[0, 1])
        if not np.isfinite(ac1):
            ac1 = 0.0
    else:
        ac1 = 0.0

    return {
        "len": float(n),
        "raw_mean": mu,
        "raw_std": sd,
        "lin_slope_z": float(slope),
        "lin_r2": float(lin_r2),
        "quad_curv": float(q2),
        "q1_mean": q_means[0],
        "q2_mean": q_means[1],
        "q3_mean": q_means[2],
        "q4_mean": q_means[3],
        "q1_std": q_stds[0],
        "q2_std": q_stds[1],
        "q3_std": q_stds[2],
        "q4_std": q_stds[3],
        "max_step_z": float(best_step),
        "max_step_pos": float(best_step_pos),
        "pos_spike_z": float(pos_spike_z),
        "pos_spike_pos": float(pos_spike_idx / n),
        "neg_dip_z": float(neg_dip_z),
        "neg_dip_pos": float(neg_dip_idx / n),
        "vol_ratio": float(vol_ratio),
        "peak_vol_q": float(peak_vol_q),
        "dom_period": float(dom_period),
        "dom_pow_frac": float(dom_pow_frac),
        "low_pow_frac": float(low_pow_frac),
        "high_pow_frac": float(high_pow_frac),
        "amp_decay_ratio": float(amp_decay),
        "lag1_autocorr": float(ac1),
    }


def format_ts_structured(x: np.ndarray, act_trace: Optional[np.ndarray] = None) -> str:
    """Format a time-series window into a concise structured statistical/spectral summary."""
    s = compute_ts_stats(x)
    parts = [
        f"Trend: slope={s['lin_slope_z']:+.2f}σ (R²={s['lin_r2']:.2f}), curvature={s['quad_curv']:+.2f}",
        f"Quarter means(σ): [{s['q1_mean']:+.2f}, {s['q2_mean']:+.2f}, {s['q3_mean']:+.2f}, {s['q4_mean']:+.2f}]",
        f"Quarter stds(σ): [{s['q1_std']:.2f}, {s['q2_std']:.2f}, {s['q3_std']:.2f}, {s['q4_std']:.2f}] (vol_ratio={s['vol_ratio']:.2f}, peak Q{int(s['peak_vol_q'])})",
        f"Step-change: max_jump={s['max_step_z']:+.2f}σ at pos={s['max_step_pos']:.2f}",
        f"Impulses: max_spike={s['pos_spike_z']:+.1f}σ@pos={s['pos_spike_pos']:.2f}, min_dip={s['neg_dip_z']:+.1f}σ@pos={s['neg_dip_pos']:.2f}",
        f"Spectrum(detrended): dom_period={s['dom_period']:.1f} (pow={s['dom_pow_frac']:.2f}), low_freq={s['low_pow_frac']:.2f}, high_freq={s['high_pow_frac']:.2f}, amp_decay={s['amp_decay_ratio']:.2f}, lag1_ac={s['lag1_autocorr']:+.2f}",
    ]
    if act_trace is not None and len(act_trace) == len(x):
        peak_i = int(np.argmax(act_trace))
        aq = [float(np.mean(q)) for q in np.array_split(act_trace, 4)]
        z = (x - np.mean(x)) / (np.std(x) + 1e-8)
        lo = max(0, peak_i - 3)
        hi = min(len(x), peak_i + 4)
        local_vals = np.round(z[lo:hi], 2).tolist()
        parts.append(
            f"Feature activation: peak={act_trace[peak_i]:.2f} at pos={peak_i/len(x):.2f}, "
            f"quarter_act=[{aq[0]:.2f},{aq[1]:.2f},{aq[2]:.2f},{aq[3]:.2f}], local_z={local_vals}"
        )
    return " | ".join(parts)


def format_ts_raw(x: np.ndarray, n_points: int = 32) -> str:
    """Raw numeric baseline representation: z-scored sequence downsampled to 32 points."""
    z = (x - np.mean(x)) / (np.std(x) + 1e-8)
    idx = np.linspace(0, len(z) - 1, n_points).astype(int)
    vals = [f"{v:.2f}" for v in z[idx]]
    return "[" + ", ".join(vals) + "]"
