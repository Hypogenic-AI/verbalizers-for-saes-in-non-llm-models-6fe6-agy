"""Stage D: Statistical Analysis, Stratified Ablations, Error Analysis, and Publication Figures."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


METHOD_ORDER = [
    "B0_Shuffled",
    "B2_Raw_ZeroShot",
    "B3_kNN_Decoder",
    "D1_Struct_ZeroShot",
    "D1_Struct_FewShot_ICL",
    "D2_Latent_DecoderOnly",
    "D2_Latent_DecoderPlusAct",
    "D3_Steering_Only",
    "D3_Hybrid_Steering_ICL",
]

METHOD_LABELS = {
    "B0_Shuffled": "B0: Shuffled Ctrl",
    "B2_Raw_ZeroShot": "B2: Raw 0-Shot",
    "B3_kNN_Decoder": "B3: k-NN Decoder",
    "D1_Struct_ZeroShot": "D1: Struct 0-Shot",
    "D1_Struct_FewShot_ICL": "D1: Struct Few-Shot ICL",
    "D2_Latent_DecoderOnly": "D2: Latent (w_dec)",
    "D2_Latent_DecoderPlusAct": "D2: Latent (w_dec+h̄)",
    "D3_Steering_Only": "D3: Steering Only",
    "D3_Hybrid_Steering_ICL": "D3: Hybrid Steer+ICL",
}

METHOD_COLORS = {
    "B0_Shuffled": "#999999",
    "B2_Raw_ZeroShot": "#b5b5b5",
    "B3_kNN_Decoder": "#8da0cb",
    "D1_Struct_ZeroShot": "#66c2a5",
    "D1_Struct_FewShot_ICL": "#1b9e77",
    "D2_Latent_DecoderOnly": "#fc8d62",
    "D2_Latent_DecoderPlusAct": "#d95f02",
    "D3_Steering_Only": "#e78ac3",
    "D3_Hybrid_Steering_ICL": "#7570b3",
}


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, dtype=np.float64)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return float(vals.mean()), lo, hi


def paired_stat_test(a: np.ndarray, b: np.ndarray, n_perm: int = 5000, seed: int = 42) -> Dict[str, float]:
    """Paired two-sided permutation test + Wilcoxon signed-rank + paired Cohen's d."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    mean_diff = float(diff.mean())
    sd_diff = float(diff.std(ddof=1)) + 1e-12
    cohen_d = float(mean_diff / sd_diff)

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    perm_diffs = (signs * diff[None, :]).mean(axis=1)
    p_perm = float((np.abs(perm_diffs) >= abs(mean_diff) - 1e-12).mean())

    try:
        nonzero = diff[np.abs(diff) > 1e-12]
        if len(nonzero) >= 5:
            _, p_wilc = stats.wilcoxon(nonzero)
            p_wilc = float(p_wilc)
        else:
            p_wilc = 1.0
    except Exception:
        p_wilc = p_perm

    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": mean_diff,
        "cohen_d": cohen_d,
        "p_perm": p_perm,
        "p_wilcoxon": p_wilc,
    }


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def compute_domain_analysis(domain: str) -> Dict[str, Any]:
    with open(f"results/{domain}/evaluation_results.json") as f:
        ev = json.load(f)
    with open(f"results/{domain}/feature_profiles.json") as f:
        profs = json.load(f)
    with open(f"results/{domain}/verbalizations_prompt.json") as f:
        vp = json.load(f)
    with open(f"results/{domain}/verbalizations_latent.json") as f:
        vl = json.load(f)

    recs = ev["per_feature_records"]
    summary = ev["summary_metrics"]

    # Bootstrap 95% CIs across the 80 held-out features for core metrics
    ci_table: Dict[str, Dict[str, Any]] = {}
    metrics_per_feat = ["gt_embed_cos", "gt_judge_agreement", "det_acc", "disc_prob", "causal_fidelity"]
    for m in METHOD_ORDER:
        rows = recs[m]
        ci_table[m] = {}
        for k in metrics_per_feat:
            arr = np.array([r[k] for r in rows], dtype=np.float64)
            mean, lo, hi = bootstrap_ci(arr)
            ci_table[m][k] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}
        # Also carry aggregate metrics
        for k_agg in [
            "det_bal_acc",
            "det_auroc",
            "disc_acc",
            "collision_rate_85",
            "collision_rate_90",
            "mean_max_nn_sim",
            "unique_exact_ratio",
            "collision_adj_det",
            "single_concept_acc",
        ]:
            if k_agg in summary[m]:
                ci_table[m][k_agg] = summary[m][k_agg]

    # Key hypothesis-driven paired statistical comparisons
    comparisons = [
        ("H1_StructICL_vs_Raw", "D1_Struct_FewShot_ICL", "B2_Raw_ZeroShot"),
        ("H1_FewShot_vs_ZeroShot", "D1_Struct_FewShot_ICL", "D1_Struct_ZeroShot"),
        ("H2_D2Dec_vs_Shuffled", "D2_Latent_DecoderOnly", "B0_Shuffled"),
        ("H2_D2Dec_vs_kNN", "D2_Latent_DecoderOnly", "B3_kNN_Decoder"),
        ("H2_D2Both_vs_D2Dec", "D2_Latent_DecoderPlusAct", "D2_Latent_DecoderOnly"),
        ("H3_Hybrid_vs_StructICL", "D3_Hybrid_Steering_ICL", "D1_Struct_FewShot_ICL"),
        ("H3_SteerOnly_vs_Shuffled", "D3_Steering_Only", "B0_Shuffled"),
        ("H3_Hybrid_vs_Raw", "D3_Hybrid_Steering_ICL", "B2_Raw_ZeroShot"),
    ]
    stat_tests: Dict[str, Dict[str, Any]] = {}
    for metric in ["gt_judge_agreement", "det_acc", "disc_prob", "causal_fidelity"]:
        raw_ps = []
        comp_results = {}
        for cname, ma, mb in comparisons:
            va = np.array([r[metric] for r in recs[ma]])
            vb = np.array([r[metric] for r in recs[mb]])
            res = paired_stat_test(va, vb)
            comp_results[cname] = res
            raw_ps.append(res["p_perm"])
        adj_ps = holm_bonferroni(raw_ps)
        for (cname, _, _), p_adj in zip(comparisons, adj_ps):
            comp_results[cname]["p_holm"] = float(p_adj)
        stat_tests[metric] = comp_results

    # Stratified Analysis 1: Hard OOD Decoder Cosine Generalization (for D2 vs kNN vs D1/D3)
    # Split test features at median max_train_cos
    cos_vals = np.array([r["max_train_cos"] for r in recs["D2_Latent_DecoderOnly"]])
    med_cos = float(np.median(cos_vals))
    hard_mask = cos_vals < med_cos
    easy_mask = ~hard_mask
    cos_strat = {"median_max_train_cos": med_cos, "hard_n": int(hard_mask.sum()), "near_n": int(easy_mask.sum()), "methods": {}}
    for m in ["B3_kNN_Decoder", "D2_Latent_DecoderOnly", "D2_Latent_DecoderPlusAct", "D1_Struct_FewShot_ICL", "D3_Hybrid_Steering_ICL"]:
        rows = recs[m]
        gt_arr = np.array([r["gt_judge_agreement"] for r in rows])
        det_arr = np.array([r["det_acc"] for r in rows])
        disc_arr = np.array([r["disc_prob"] for r in rows])
        cos_strat["methods"][m] = {
            "hard_gt_judge": float(gt_arr[hard_mask].mean()),
            "near_gt_judge": float(gt_arr[easy_mask].mean()),
            "hard_det_acc": float(det_arr[hard_mask].mean()),
            "near_det_acc": float(det_arr[easy_mask].mean()),
            "hard_disc_prob": float(disc_arr[hard_mask].mean()),
            "near_disc_prob": float(disc_arr[easy_mask].mean()),
        }

    # Stratified Analysis 2 (Chronos): Bucket breakdown (single vs composite vs real_ett)
    bucket_strat = {}
    if domain == "chronos":
        buckets = sorted(set(r["bucket"] for r in recs["D3_Hybrid_Steering_ICL"]))
        for b in buckets:
            b_idx = [i for i, r in enumerate(recs["D3_Hybrid_Steering_ICL"]) if r["bucket"] == b]
            bucket_strat[b] = {"n": len(b_idx), "methods": {}}
            for m in METHOD_ORDER:
                rows = [recs[m][i] for i in b_idx]
                bucket_strat[b]["methods"][m] = {
                    "gt_judge": float(np.mean([r["gt_judge_agreement"] for r in rows])),
                    "det_acc": float(np.mean([r["det_acc"] for r in rows])),
                    "disc_acc": float(np.mean([r["disc_correct"] for r in rows])),
                    "causal": float(np.mean([r["causal_fidelity"] for r in rows])),
                }

    # Latency comparison (seconds per 80 test features)
    timings = dict(vp["timings_sec"])
    timings["D2_Latent_DecoderOnly_infer"] = vl["D2_Latent_DecoderOnly"]["infer_seconds"]
    timings["D2_Latent_DecoderOnly_train"] = vl["D2_Latent_DecoderOnly"]["train_seconds"]
    timings["D2_Latent_DecoderPlusAct_infer"] = vl["D2_Latent_DecoderPlusAct"]["infer_seconds"]
    timings["D2_Latent_DecoderPlusAct_train"] = vl["D2_Latent_DecoderPlusAct"]["train_seconds"]

    # Optional Dual Read-Write Ablation & OOD TimeSeriesExam1 keyword consistency (Chronos)
    rw_ablation = None
    ood_consistency = {}
    if domain == "chronos":
        ab_path = "results/chronos/ablation_dual_readwrite.json"
        if os.path.exists(ab_path):
            with open(ab_path) as f_ab:
                rw_ablation = json.load(f_ab)
        # Check whether explanations match top external OOD TimeSeriesExam1 category keywords
        kw_map = {
            "Trend Recognition": ["trend", "upward", "downward", "increas", "decreas", "slope", "growth", "rising", "falling"],
            "Cycle Recognition": ["cycle", "season", "periodic", "oscillat", "sinusoid", "wave", "frequency", "damped"],
            "General Anomaly Detection": ["spike", "dip", "anomaly", "outlier", "impulse", "shift", "jump", "abrupt", "burst"],
            "White Noise Recognition": ["noise", "stationary", "random", "flat", "uncorrelated", "fluctuat"],
        }
        test_profs_all = profs["profiles"]["test"]
        for m in METHOD_ORDER:
            hits, total = 0, 0
            for idx_p, p in enumerate(test_profs_all):
                ood_subs = p.get("eval_ood_summary", {}).get("top_ood_subcategories", [])
                if not ood_subs:
                    continue
                top_sub = ood_subs[0]
                if top_sub not in kw_map:
                    continue
                total += 1
                exp_low = recs[m][idx_p]["explanation"].lower()
                if any(kw in exp_low for kw in kw_map[top_sub]):
                    hits += 1
            ood_consistency[m] = {"hits": hits, "total": total, "rate": float(hits / max(1, total))}

    # Qualitative examples: best successes and notable failure cases
    qual_examples = []
    test_profs = profs["profiles"]["test"]
    d3_recs = recs["D3_Hybrid_Steering_ICL"]
    order_by_gt = np.argsort([r["gt_judge_agreement"] for r in d3_recs])
    pick_indices = list(order_by_gt[-3:][::-1]) + list(order_by_gt[:3])  # top-3 and bottom-3
    for idx in pick_indices:
        p = test_profs[int(idx)]
        qual_examples.append({
            "fid": p["fid"],
            "bucket": p.get("bucket", "protein"),
            "primary_tag": p.get("primary_tag", f"coh={p.get('coherence', 0):.2f}"),
            "gt_description": p["gt_description"],
            "B2_Raw_ZeroShot": recs["B2_Raw_ZeroShot"][int(idx)]["explanation"],
            "D1_Struct_FewShot_ICL": recs["D1_Struct_FewShot_ICL"][int(idx)]["explanation"],
            "D2_Latent_DecoderOnly": recs["D2_Latent_DecoderOnly"][int(idx)]["explanation"],
            "D3_Steering_Only": recs["D3_Steering_Only"][int(idx)]["explanation"],
            "D3_Hybrid_Steering_ICL": recs["D3_Hybrid_Steering_ICL"][int(idx)]["explanation"],
            "d3_gt_judge": d3_recs[int(idx)]["gt_judge_agreement"],
            "d2_gt_judge": recs["D2_Latent_DecoderOnly"][int(idx)]["gt_judge_agreement"],
        })

    return {
        "domain": domain,
        "ci_table": ci_table,
        "stat_tests": stat_tests,
        "cos_strat": cos_strat,
        "bucket_strat": bucket_strat,
        "timings": timings,
        "shortcut_audit": ev["shortcut_audit"],
        "d2_interventions": ev.get("d2_interventions", {}),
        "rw_ablation": rw_ablation,
        "ood_consistency": ood_consistency,
        "qual_examples": qual_examples,
    }


def make_figures(chronos_an: Dict[str, Any], protein_an: Dict[str, Any]) -> None:
    os.makedirs("figures", exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # ---- FIGURE 1: 4-Axis Cross-Domain Main Comparison (2 rows x 4 cols) ----
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.8), sharey=True)
    axes_specs = [
        ("gt_judge_agreement", "Axis 1: GT Semantic\nAgreement (Qwen3-14B)", True),
        ("det_acc", "Axis 2: Random-Offset\nDetection Bal. Acc.", True),
        ("disc_prob", "Axis 3: Neighbor\nDiscrimination Prob.", True),
        ("causal_fidelity", "Axis 4: Causal\nSteering Fidelity", True),
    ]
    y_pos = np.arange(len(METHOD_ORDER))
    y_labels = [METHOD_LABELS[m] for m in METHOD_ORDER]

    for row_i, (dom_title, an) in enumerate([
        ("Time Series: Chronos-T5-Small\n(Fitted TopK SAE, Layer 5)", chronos_an),
        ("Proteins: ESM-2-8M\n(Public InterPLM SAE, Layer 4)", protein_an),
    ]):
        for col_i, (mkey, title, has_ci) in enumerate(axes_specs):
            ax = axes[row_i, col_i]
            means = [an["ci_table"][m][mkey]["mean"] for m in METHOD_ORDER]
            err_lo = [an["ci_table"][m][mkey]["mean"] - an["ci_table"][m][mkey]["ci_lo"] for m in METHOD_ORDER]
            err_hi = [an["ci_table"][m][mkey]["ci_hi"] - an["ci_table"][m][mkey]["mean"] for m in METHOD_ORDER]
            colors = [METHOD_COLORS[m] for m in METHOD_ORDER]

            ax.barh(y_pos, means, xerr=[err_lo, err_hi], color=colors, edgecolor="#333333", linewidth=0.6, capsize=2.5, height=0.72)
            ax.invert_yaxis()
            ax.set_xlim(0.0, 1.02)
            if col_i in (1, 2, 3):
                ax.axvline(0.5, color="#cc3333", linestyle="--", linewidth=1.0, alpha=0.75, label="Chance (0.50)")
            for idx_m, val in enumerate(means):
                ax.text(min(0.99, val + err_hi[idx_m] + 0.015), idx_m, f"{val:.2f}", va="center", fontsize=8.5, fontweight="bold")
            if row_i == 0:
                ax.set_title(title, fontsize=11, fontweight="bold")
            if col_i == 0:
                ax.set_yticks(y_pos)
                ax.set_yticklabels(y_labels, fontsize=9.5)
                ax.set_ylabel(dom_title, fontsize=10, fontweight="bold")
            ax.grid(axis="x", alpha=0.35)

    fig.suptitle("Non-LLM SAE Verbalizers: 4-Axis Shortcut-Proof Evaluation (Mean ± 95% Bootstrap CI, n=80 Held-Out Features/Domain)", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig("figures/fig1_main_4axis_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- FIGURE 2: Specificity (NN Discrimination) vs. Random-Offset Detection Trade-off ----
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6))
    # Carefully chosen non-overlapping label offsets per domain/method
    offsets_ts = {
        "B0_Shuffled": (8, -14),
        "B2_Raw_ZeroShot": (8, -6),
        "B3_kNN_Decoder": (-12, -20),
        "D1_Struct_ZeroShot": (8, 4),
        "D1_Struct_FewShot_ICL": (-110, 6),
        "D2_Latent_DecoderOnly": (-95, 10),
        "D2_Latent_DecoderPlusAct": (8, -14),
        "D3_Steering_Only": (8, -4),
        "D3_Hybrid_Steering_ICL": (-115, -18),
    }
    offsets_pr = {
        "B0_Shuffled": (8, -4),
        "B2_Raw_ZeroShot": (8, -14),
        "B3_kNN_Decoder": (-65, -20),
        "D1_Struct_ZeroShot": (-95, 6),
        "D1_Struct_FewShot_ICL": (8, -2),
        "D2_Latent_DecoderOnly": (-80, 10),
        "D2_Latent_DecoderPlusAct": (-10, -24),
        "D3_Steering_Only": (8, -12),
        "D3_Hybrid_Steering_ICL": (-115, 8),
    }
    for ax, (dom_title, an, off_map) in zip(axes, [
        ("Chronos-T5 (Time Series)", chronos_an, offsets_ts),
        ("ESM-2 InterPLM (Proteins)", protein_an, offsets_pr),
    ]):
        for m in METHOD_ORDER:
            x = an["ci_table"][m]["det_bal_acc"]
            y = an["ci_table"][m]["disc_acc"]
            uniq = an["ci_table"][m].get("unique_exact_ratio", 1.0)
            c90 = an["ci_table"][m].get("collision_rate_90", 0.9)
            size = 130 + 260 * (1.0 - 0.65 * c90) * (0.5 + 0.5 * uniq)
            ax.scatter(x, y, s=size, color=METHOD_COLORS[m], edgecolors="black", linewidth=1.0, zorder=4)
            dx, dy = off_map.get(m, (6, 4))
            ax.annotate(
                METHOD_LABELS[m],
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6, alpha=0.75) if abs(dx) > 20 or abs(dy) > 15 else None,
            )
        ax.axvline(0.5, color="#cc3333", linestyle="--", alpha=0.6, linewidth=1.0, label="Chance (0.50)")
        ax.axhline(0.5, color="#cc3333", linestyle="--", alpha=0.6, linewidth=1.0)
        ax.set_xlabel("Random-Offset Detection Balanced Accuracy (higher is better)", fontsize=10.5)
        ax.set_ylabel("Nearest-Neighbor Discrimination Accuracy (higher is better)", fontsize=10.5)
        ax.set_title(dom_title, fontsize=11.5, fontweight="bold")
        if "Chronos" in dom_title:
            ax.set_xlim(0.43, 0.82)
            ax.set_ylim(0.45, 0.81)
        else:
            ax.set_xlim(0.44, 0.67)
            ax.set_ylim(0.41, 0.69)
        ax.grid(True, alpha=0.35)
    fig.suptitle("Detection Fidelity vs. Nearest-Neighbor Specificity (McCann, 2026; Larger Markers = Lower Collision / Higher Uniqueness)", fontsize=12.3, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig("figures/fig2_collision_vs_detection.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- FIGURE 3: Chen (2026) Shortcut Audit + Chronos Feature Bucket Breakdown ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2))
    # Panel A: Shortcut audit
    cats = ["Random-Offset\nExplain-Free", "Peak-Centered\n(No Highlight)", "Peak-Centered\n+ Highlight", "B0 Shuffled\n(Rand-Offset)", "D3 Hybrid\n(Rand-Offset)"]
    ts_vals = [
        chronos_an["shortcut_audit"]["random_offset_explain_free"]["balanced_accuracy"],
        chronos_an["shortcut_audit"]["naive_peak_centered_only_explain_free"]["balanced_accuracy"],
        chronos_an["shortcut_audit"]["naive_peak_centered_plus_highlight_explain_free"]["balanced_accuracy"],
        chronos_an["ci_table"]["B0_Shuffled"]["det_bal_acc"],
        chronos_an["ci_table"]["D3_Hybrid_Steering_ICL"]["det_bal_acc"],
    ]
    pr_vals = [
        protein_an["shortcut_audit"]["random_offset_explain_free"]["balanced_accuracy"],
        protein_an["shortcut_audit"]["naive_peak_centered_only_explain_free"]["balanced_accuracy"],
        protein_an["shortcut_audit"]["naive_peak_centered_plus_highlight_explain_free"]["balanced_accuracy"],
        protein_an["ci_table"]["B0_Shuffled"]["det_bal_acc"],
        protein_an["ci_table"]["D3_Hybrid_Steering_ICL"]["det_bal_acc"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w / 2, ts_vals, w, label="Chronos-T5 (TS)", color="#4c72b0", edgecolor="black", linewidth=0.6)
    b2 = ax1.bar(x + w / 2, pr_vals, w, label="ESM-2 InterPLM (Protein)", color="#55a868", edgecolor="black", linewidth=0.6)
    ax1.axhline(0.5, color="#cc3333", linestyle="--", linewidth=1.0, label="Chance (0.50)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.5)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("Detection Balanced Accuracy", fontsize=10.5)
    ax1.set_title("A. Structural Shortcut Audit (Chen, 2026)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=9)

    # Panel B: Chronos feature bucket breakdown (Single vs Composite vs Real-ETT)
    b_keys = [k for k in ["single", "composite", "real_ett"] if k in chronos_an["bucket_strat"]]
    b_labels = {"single": "Synthetic Single\nConcept", "composite": "Synthetic\nComposite", "real_ett": "Real-World ETT\n(Unlabeled)"}
    show_m = ["B2_Raw_ZeroShot", "D1_Struct_FewShot_ICL", "D2_Latent_DecoderOnly", "D3_Steering_Only", "D3_Hybrid_Steering_ICL"]
    xb = np.arange(len(b_keys))
    wb = 0.15
    for idx_m, m in enumerate(show_m):
        vals = [chronos_an["bucket_strat"][bk]["methods"][m]["gt_judge"] for bk in b_keys]
        ax2.bar(xb + (idx_m - 2) * wb, vals, wb, label=METHOD_LABELS[m], color=METHOD_COLORS[m], edgecolor="black", linewidth=0.5)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"{b_labels[k]}\n(n={chronos_an['bucket_strat'][k]['n']})" for k in b_keys], fontsize=9.5)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("GT Semantic Agreement (Qwen3-14B)", fontsize=10.5)
    ax2.set_title("B. Chronos-T5 Performance by Feature Type", fontsize=11.5, fontweight="bold")
    ax2.legend(fontsize=8.0, loc="upper right")

    plt.tight_layout()
    fig.savefig("figures/fig3_shortcut_audit_and_buckets.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- FIGURE 4: Direction 2 Cross-Modal Latent Generalization & Algebraic Interventions ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0))
    # Panel A: Hard vs Near Decoder Cosine Generalization (Chronos + Protein)
    comp_m = ["B3_kNN_Decoder", "D2_Latent_DecoderOnly", "D2_Latent_DecoderPlusAct", "D3_Hybrid_Steering_ICL"]
    x4 = np.arange(len(comp_m))
    w4 = 0.2
    ax1.bar(x4 - 1.5 * w4, [chronos_an["cos_strat"]["methods"][m]["hard_gt_judge"] for m in comp_m], w4, label="Chronos Hard (low cos)", color="#d95f02", edgecolor="black", linewidth=0.5)
    ax1.bar(x4 - 0.5 * w4, [chronos_an["cos_strat"]["methods"][m]["near_gt_judge"] for m in comp_m], w4, label="Chronos Near (high cos)", color="#fc8d62", edgecolor="black", linewidth=0.5)
    ax1.bar(x4 + 0.5 * w4, [protein_an["cos_strat"]["methods"][m]["hard_gt_judge"] for m in comp_m], w4, label="Protein Hard (low cos)", color="#1b9e77", edgecolor="black", linewidth=0.5)
    ax1.bar(x4 + 1.5 * w4, [protein_an["cos_strat"]["methods"][m]["near_gt_judge"] for m in comp_m], w4, label="Protein Near (high cos)", color="#66c2a5", edgecolor="black", linewidth=0.5)
    ax1.set_xticks(x4)
    ax1.set_xticklabels([METHOD_LABELS[m].replace(": ", "\n") for m in comp_m], fontsize=9)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("GT Semantic Agreement (Qwen3-14B)", fontsize=10.5)
    ax1.set_title("A. Latent Generalization: Hard vs. Near Test Features", fontsize=11.5, fontweight="bold")
    ax1.legend(fontsize=8.2, ncol=2, loc="upper left")

    # Panel B: Algebraic Latent Interventions on D2_Latent_DecoderOnly (Chronos)
    int_d = chronos_an.get("d2_interventions", {})
    jc = int_d.get("joint_composition", {})
    sr = int_d.get("sign_reversal", {})
    bars_labels = [
        f"Joint (w_a+w_b)\nMentions Either\n(n={jc.get('n_pairs',0)})",
        f"Joint (w_a+w_b)\nMentions Both\n(n={jc.get('n_pairs',0)})",
        f"Sign Reversal (-w)\nFlips to Opposite\n(n={sr.get('n_features',0)})",
        f"Sign Reversal (-w)\nStays Original\n(n={sr.get('n_features',0)})",
    ]
    bars_vals = [
        jc.get("mention_either_rate", 0.0),
        jc.get("mention_both_rate", 0.0),
        sr.get("flipped_to_opposite_rate", 0.0),
        sr.get("stayed_original_rate", 0.0),
    ]
    bar_cols = ["#4c72b0", "#2ca02c", "#d95f02", "#999999"]
    bx = np.arange(len(bars_labels))
    bb = ax2.bar(bx, bars_vals, color=bar_cols, edgecolor="black", linewidth=0.7, width=0.58)
    for bar, v in zip(bb, bars_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(bars_labels, fontsize=8.8)
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Rate (Qwen3-14B Judged)", fontsize=10.5)
    ax2.set_title("B. D2 Latent Algebraic Interventions (Chronos-T5)", fontsize=11.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig("figures/fig4_latent_generalization_interventions.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- FIGURE 5: Dual-Domain Normalized Metric Heatmap (9 Methods x 6 Metrics) ----
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.8), sharey=True)
    hm_cols = [
        ("GT Cosine", lambda c: c["gt_embed_cos"]["mean"]),
        ("GT Judge", lambda c: c["gt_judge_agreement"]["mean"]),
        ("Det BalAcc", lambda c: c["det_bal_acc"]),
        ("Det AUROC", lambda c: c["det_auroc"]),
        ("NN DiscAcc", lambda c: c["disc_acc"]),
        ("Non-Coll.", lambda c: 1.0 - c["collision_rate_85"]),
        ("Causal Fid.", lambda c: c["causal_fidelity"]["mean"]),
    ]
    for ax, (dom_title, an) in zip(axes, [
        ("Time Series: Chronos-T5-Small (Fitted TopK SAE)", chronos_an),
        ("Proteins: ESM-2-8M (Public InterPLM SAE)", protein_an),
    ]):
        mat = np.array([[fn(an["ci_table"][m]) for _, fn in hm_cols] for m in METHOD_ORDER], dtype=np.float64)
        df_hm = pd.DataFrame(mat, index=[METHOD_LABELS[m] for m in METHOD_ORDER], columns=[k for k, _ in hm_cols])
        sns.heatmap(
            df_hm,
            annot=True,
            fmt=".2f",
            cmap="YlGnBu",
            vmin=0.25,
            vmax=0.95,
            linewidths=0.6,
            linecolor="white",
            cbar=(ax is axes[1]),
            ax=ax,
            annot_kws={"size": 9.5, "weight": "bold"},
        )
        ax.set_title(dom_title, fontsize=11.5, fontweight="bold")
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("Comprehensive Multi-Axis Scorecard Across Non-LLM SAE Verbalizers (Higher is Better for All Columns)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig("figures/fig5_dual_domain_scorecard_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- FIGURE 6: Read-vs-Write Dissociation & Dual Read-Write Ablation (Chronos-T5) ----
    rw = chronos_an.get("rw_ablation")
    if rw is not None:
        import re
        with open("results/chronos/feature_profiles.json") as f_cp:
            c_test = json.load(f_cp)["profiles"]["test"]
        in_slopes, emp_shifts, is_opp = [], [], []
        for p in c_test:
            slopes = []
            for s_txt in p["top5_struct"]:
                m_sl = re.search(r"slope=([+-]?\d+\.\d+)", s_txt)
                if m_sl:
                    slopes.append(float(m_sl.group(1)))
            mean_sl = float(np.mean(slopes)) if slopes else 0.0
            st = p["steering"]
            emp_d = float(st["d_level"] + 0.5 * st["d_slope"])
            in_slopes.append(mean_sl)
            emp_shifts.append(emp_d)
            tag = p["primary_tag"]
            in_dir = 1 if any(k in tag for k in ["upward", "positive", "accelerating"]) else (-1 if any(k in tag for k in ["downward", "negative"]) else 0)
            if in_dir != 0 and abs(emp_d) > 0.25:
                is_opp.append("Opposite (Mean-Reverting)" if (in_dir > 0) != (emp_d > 0) else "Aligned (Extrapolative)")
            else:
                is_opp.append("Non-Directional / Neutral")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.3))
        palette = {
            "Aligned (Extrapolative)": "#1b9e77",
            "Opposite (Mean-Reverting)": "#d95f02",
            "Non-Directional / Neutral": "#8da0cb",
        }
        for grp in ["Non-Directional / Neutral", "Aligned (Extrapolative)", "Opposite (Mean-Reverting)"]:
            xs = [in_slopes[i] for i in range(len(in_slopes)) if is_opp[i] == grp]
            ys = [emp_shifts[i] for i in range(len(emp_shifts)) if is_opp[i] == grp]
            ax1.scatter(xs, ys, label=f"{grp} (n={len(xs)})", color=palette[grp], s=68, edgecolors="black", linewidth=0.6, alpha=0.88, zorder=4)
        ax1.axhline(0, color="#444444", linestyle="--", linewidth=0.9)
        ax1.axvline(0, color="#444444", linestyle="--", linewidth=0.9)
        ax1.set_yscale("symlog", linthresh=1.0)
        ax1.set_xlabel("Input Trigger Mean Slope (σ, Top-5 Activating Windows)", fontsize=10.5)
        ax1.set_ylabel("Causal Forecast Shift: Δlevel + 0.5·Δslope (σ, symlog)", fontsize=10.5)
        ax1.set_title("A. Chronos-T5 Read-vs-Write Dissociation (37.1% Opposite-Sign)", fontsize=11.2, fontweight="bold")
        ax1.legend(fontsize=8.8, loc="upper left")
        ax1.grid(True, alpha=0.35)

        # Panel B: Ablation comparison across 4 metrics
        ab_methods = [
            ("D1: Struct\nFew-Shot ICL", chronos_an["ci_table"]["D1_Struct_FewShot_ICL"]["gt_judge_agreement"]["mean"], chronos_an["ci_table"]["D1_Struct_FewShot_ICL"]["det_auroc"], chronos_an["ci_table"]["D1_Struct_FewShot_ICL"]["disc_acc"], chronos_an["ci_table"]["D1_Struct_FewShot_ICL"]["causal_fidelity"]["mean"], "#1b9e77"),
            ("D3: Steering\nOnly", chronos_an["ci_table"]["D3_Steering_Only"]["gt_judge_agreement"]["mean"], chronos_an["ci_table"]["D3_Steering_Only"]["det_auroc"], chronos_an["ci_table"]["D3_Steering_Only"]["disc_acc"], chronos_an["ci_table"]["D3_Steering_Only"]["causal_fidelity"]["mean"], "#e78ac3"),
            ("D3: Standard\nHybrid (1-sent)", chronos_an["ci_table"]["D3_Hybrid_Steering_ICL"]["gt_judge_agreement"]["mean"], chronos_an["ci_table"]["D3_Hybrid_Steering_ICL"]["det_auroc"], chronos_an["ci_table"]["D3_Hybrid_Steering_ICL"]["disc_acc"], chronos_an["ci_table"]["D3_Hybrid_Steering_ICL"]["causal_fidelity"]["mean"], "#7570b3"),
            ("D3: Dual Read-\nWrite (2-sent)", rw["gt_judge_agreement"], rw["det_auroc"], rw["disc_acc"], rw["causal_fidelity_score"], "#e6ab02"),
        ]
        m_names = ["GT Judge", "Det AUROC", "NN Disc Acc", "Causal Fidelity"]
        x6 = np.arange(len(m_names))
        w6 = 0.19
        for idx_a, (lbl, v1, v2, v3, v4, col) in enumerate(ab_methods):
            vals = [v1, v2, v3, v4]
            bars = ax2.bar(x6 + (idx_a - 1.5) * w6, vals, w6, label=lbl.replace("\n", " "), color=col, edgecolor="black", linewidth=0.6)
            for bar, v in zip(bars, vals):
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax2.axhline(0.5, color="#cc3333", linestyle="--", linewidth=0.9, alpha=0.6)
        ax2.set_xticks(x6)
        ax2.set_xticklabels(m_names, fontsize=10)
        ax2.set_ylim(0.0, 1.02)
        ax2.set_ylabel("Score (Higher is Better)", fontsize=10.5)
        ax2.set_title("B. Resolving the Trade-Off via Explicit Dual Read-Write Verbalization", fontsize=11.2, fontweight="bold")
        ax2.legend(fontsize=8.3, loc="upper left", ncol=2)
        ax2.grid(axis="y", alpha=0.35)

        plt.tight_layout()
        fig.savefig("figures/fig6_readwrite_dissociation_ablation.png", dpi=220, bbox_inches="tight")
        plt.close(fig)
        print("Saved 6 publication figures to figures/")
    else:
        print("Saved 5 publication figures to figures/")


def main() -> None:
    chronos_an = compute_domain_analysis("chronos")
    protein_an = compute_domain_analysis("protein")

    with open("results/statistical_summary.json", "w") as f:
        json.dump({"chronos": chronos_an, "protein": protein_an}, f, indent=2)

    make_figures(chronos_an, protein_an)

    # Print crisp summary tables to stdout
    for dom, an in [("CHRONOS-T5 (TIME SERIES)", chronos_an), ("ESM-2 INTERPLM (PROTEINS)", protein_an)]:
        print(f"\n==================== {dom} ====================")
        header = f"{'Method':<26} | {'GT_Cos':>6} | {'GT_Jdg':>6} | {'Det_BA':>6} | {'DetAUC':>6} | {'DiscAc':>6} | {'Coll85':>6} | {'Causal':>6}"
        print(header)
        print("-" * len(header))
        for m in METHOD_ORDER:
            c = an["ci_table"][m]
            print(
                f"{m:<26} | {c['gt_embed_cos']['mean']:6.3f} | {c['gt_judge_agreement']['mean']:6.3f} | "
                f"{c['det_bal_acc']:6.3f} | {c['det_auroc']:6.3f} | {c['disc_acc']:6.3f} | "
                f"{c['collision_rate_85']:6.2f} | {c['causal_fidelity']['mean']:6.3f}"
            )
    print("\n=== Stage D (Analysis & Figures) COMPLETED! ===")


if __name__ == "__main__":
    main()
