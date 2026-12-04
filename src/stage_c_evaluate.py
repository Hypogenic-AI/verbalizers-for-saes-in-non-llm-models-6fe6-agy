"""Stage C: 4-Axis Shortcut-Proof & Collision-Aware Evaluation Suite
Independent Judge: Qwen/Qwen3-14B (enable_thinking=False, exact next-token logprob scoring)
Dense Embedder: sentence-transformers/all-MiniLM-L6-v2 (offline AutoModel mean-pooling)

Axes evaluated across all verbalizers & controls:
  Axis 1: Ground-Truth Alignment (Embedding Cosine, Qwen3-14B Semantic Agreement [0-1], Exact Single-Concept Match)
  Axis 2: Shortcut-Proof Random-Offset Detection (Balanced Accuracy, AUROC, Per-Feature Pairwise Margin)
          + Shortcut Vulnerability Audit (Chen 2026): Explanation-Free Rule on Random-Offset vs Naive Peak-Centered Windows
  Axis 3: Nearest-Neighbor Discrimination (McCann 2026; position-debiased A/B) + Descriptive Collision Rate (>0.85)
  Axis 4: Causal Steering Fidelity (Chronos forecast shift alignment; ESM-2 AA class logit alignment)
          + D2 Algebraic Interventions (Joint Compositional Injection & Sign Reversal)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from protein_utils import AA_CLASSES


class OfflineMiniLMEmbedder:
    """Fast, strictly offline mean-pooled sentence embedder using transformers AutoModel."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cuda"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=True, use_kernels=False).to(device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        embs = []
        for i in range(0, len(texts), batch_size):
            batch = [t if t.strip() else "empty" for t in texts[i : i + batch_size]]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
            out = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            pooled = F.normalize(pooled, p=2, dim=-1)
            embs.append(pooled.cpu().numpy())
        return np.concatenate(embs, axis=0)


class Qwen3LogprobJudge:
    """Independent Qwen3-14B evaluator using exact single-forward-pass next-token logprobs."""

    def __init__(self, model_name: str = "Qwen/Qwen3-14B", batch_size: int = 16):
        self.batch_size = batch_size
        print(f"Loading independent judge LLM: {model_name} (bf16, enable_thinking=False)...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left", local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map="auto",
            use_kernels=False,
            local_files_only=True,
        )
        self.model.eval()

    def _format_prompt(self, sys_msg: str, user_msg: str) -> str:
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )

    def _token_id(self, s: str) -> int:
        ids = self.tokenizer.encode(s, add_special_tokens=False)
        assert len(ids) >= 1, f"Empty tokenization for {s!r}"
        return ids[0]

    @torch.no_grad()
    def score_choices(
        self,
        sys_msg: str,
        user_msgs: List[str],
        choices: List[str],
    ) -> np.ndarray:
        """Compute exact normalized probabilities over `choices` at the first generated token.
        Aggregates capitalization variants (e.g. YES/Yes/yes) via logsumexp for robustness.
        Returns numpy array of shape (N, len(choices)).
        """
        prompts = [self._format_prompt(sys_msg, u) for u in user_msgs]
        choice_id_groups: List[List[int]] = []
        for c in choices:
            variants = {c, c.lower(), c.capitalize()} if c.isalpha() else {c}
            tids = sorted({self._token_id(v) for v in variants})
            choice_id_groups.append(tids)

        probs_all = []
        for i in range(0, len(prompts), self.batch_size):
            batch = prompts[i : i + self.batch_size]
            enc = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(self.model.device)
            logits = self.model(**enc).logits[:, -1, :].float()  # (B, V)
            group_logits = []
            for tids in choice_id_groups:
                if len(tids) == 1:
                    group_logits.append(logits[:, tids[0]])
                else:
                    group_logits.append(torch.logsumexp(logits[:, tids], dim=-1))
            sub_logits = torch.stack(group_logits, dim=-1)  # (B, C)
            probs = F.softmax(sub_logits, dim=-1).cpu().numpy()
            probs_all.append(probs)
        return np.concatenate(probs_all, axis=0)


def run_shortcut_audit(test_profs: List[Dict[str, Any]], domain: str) -> Dict[str, Any]:
    """Chen (2026) Shortcut Vulnerability Audit:
    Train an explanation-free logistic regression reading ONLY window structural metadata
    on (a) our random-offset natural windows vs (b) naive peak-centered highlighted windows.
    """
    # Random-offset metadata (offset, peak_rel_in_win, window_std if present)
    X_rand, y_rand = [], []
    X_naive, y_naive = [], []
    for p in test_profs:
        for w in p["eval_detection_random"]:
            feats = [float(w["offset"]), float(w["peak_rel_in_win"]), float(abs(w["peak_rel_in_win"] - 0.5))]
            if "window_std" in w:
                feats.append(float(w["window_std"]))
            X_rand.append(feats)
            y_rand.append(int(w["label"]))
        for w in p["eval_detection_naive_centered"]:
            feats = [
                float(w["offset"]),
                float(w["peak_rel_in_win"]),
                float(abs(w["peak_rel_in_win"] - 0.5)),
                float(w["n_highlighted"]),
            ]
            X_naive.append(feats)
            y_naive.append(int(w["label"]))

    X_rand = np.asarray(X_rand, dtype=np.float64)
    y_rand = np.asarray(y_rand, dtype=np.int64)
    X_naive = np.asarray(X_naive, dtype=np.float64)
    y_naive = np.asarray(y_naive, dtype=np.int64)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def _eval_lr(X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        Xn = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
        clf = LogisticRegression(max_iter=500, random_state=42)
        probs = cross_val_predict(clf, Xn, y, cv=cv, method="predict_proba")[:, 1]
        preds = (probs >= 0.5).astype(int)
        return {
            "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
            "auroc": float(roc_auc_score(y, probs)),
            "n_windows": int(len(y)),
        }

    # Also evaluate naive peak-centering ALONE (without n_highlighted, just peak_rel_in_win & |peak_rel - 0.5|)
    res_rand = _eval_lr(X_rand, y_rand)
    res_naive_center_only = _eval_lr(X_naive[:, :3], y_naive)
    res_naive_full = _eval_lr(X_naive, y_naive)

    return {
        "domain": domain,
        "random_offset_explain_free": res_rand,
        "naive_peak_centered_only_explain_free": res_naive_center_only,
        "naive_peak_centered_plus_highlight_explain_free": res_naive_full,
    }


def evaluate_domain(
    domain: str,
    embedder: OfflineMiniLMEmbedder,
    judge: Qwen3LogprobJudge,
) -> Dict[str, Any]:
    print(f"\n================ Evaluating Domain: {domain} ================")
    with open(f"results/{domain}/feature_profiles.json") as f:
        prof_data = json.load(f)
    with open(f"results/{domain}/verbalizations_prompt.json") as f:
        prompt_v = json.load(f)
    with open(f"results/{domain}/verbalizations_latent.json") as f:
        latent_v = json.load(f)

    test_profs = prof_data["profiles"]["test"]
    fids = [str(p["fid"]) for p in test_profs]
    gt_descs = [p["gt_description"] for p in test_profs]

    # Collect all 9 methods cleanly
    methods: Dict[str, List[str]] = {}
    for m_name in [
        "B0_Shuffled",
        "B2_Raw_ZeroShot",
        "B3_kNN_Decoder",
        "D1_Struct_ZeroShot",
        "D1_Struct_FewShot_ICL",
        "D3_Steering_Only",
        "D3_Hybrid_Steering_ICL",
    ]:
        methods[m_name] = [prompt_v["explanations"][m_name][fid] for fid in fids]
    for m_name in ["D2_Latent_DecoderOnly", "D2_Latent_DecoderPlusAct"]:
        methods[m_name] = [latent_v[m_name]["explanations"][fid] for fid in fids]

    # 0. Chen (2026) Shortcut Audit
    shortcut_audit = run_shortcut_audit(test_profs, domain)
    print(f"  Shortcut Audit ({domain}):")
    print(f"    Random-offset explain-free bal_acc = {shortcut_audit['random_offset_explain_free']['balanced_accuracy']:.3f} "
          f"(AUROC={shortcut_audit['random_offset_explain_free']['auroc']:.3f})")
    print(f"    Naive peak-centered only bal_acc   = {shortcut_audit['naive_peak_centered_only_explain_free']['balanced_accuracy']:.3f} "
          f"(AUROC={shortcut_audit['naive_peak_centered_only_explain_free']['auroc']:.3f})")
    print(f"    Naive centered+highlight bal_acc   = {shortcut_audit['naive_peak_centered_plus_highlight_explain_free']['balanced_accuracy']:.3f}")

    # Pre-embed ground-truth descriptions
    gt_embs = embedder.encode(gt_descs)

    per_method_metrics: Dict[str, Any] = {}
    per_feature_records: Dict[str, List[Dict[str, Any]]] = {}

    for m_name, exps in methods.items():
        t0 = time.time()
        print(f"\n  Evaluating {m_name} ({len(exps)} features)...")

        # ---- AXIS 1a: Embedding Cosine Similarity to GT ----
        exp_embs = embedder.encode(exps)
        gt_cos = np.sum(exp_embs * gt_embs, axis=-1)  # (N,)

        # ---- AXIS 3b: Descriptive Collision Rate (McCann, 2026) ----
        sim_mat = exp_embs @ exp_embs.T
        np.fill_diagonal(sim_mat, -1.0)
        max_other_sim = sim_mat.max(axis=1)
        collision_85 = float((max_other_sim > 0.85).mean())
        collision_90 = float((max_other_sim > 0.90).mean())
        mean_max_nn_sim = float(max_other_sim.mean())
        unique_exact_ratio = float(len(set(e.strip().lower() for e in exps)) / len(exps))

        # ---- AXIS 1b: Qwen3-14B Semantic Agreement [0-1] ----
        sys_gt = (
            "You are a strict scientific evaluator judging whether a candidate Sparse Autoencoder (SAE) "
            "feature explanation accurately matches the reference ground-truth concept. "
            "Rate agreement on a 1-5 scale: 1=unrelated or contradictory, 2=vague/weak overlap, "
            "3=partially correct, 4=mostly accurate with minor omission, 5=highly accurate and specific. "
            "Respond with ONLY a single digit: 1, 2, 3, 4, or 5."
        )
        gt_msgs = [
            f"Reference ground-truth feature concept:\n{gt}\n\nCandidate verbalizer explanation:\n{ex}\n\nRating (1-5):"
            for gt, ex in zip(gt_descs, exps)
        ]
        p_15 = judge.score_choices(sys_gt, gt_msgs, ["1", "2", "3", "4", "5"])
        exp_rating = (p_15 * np.array([1.0, 2.0, 3.0, 4.0, 5.0])).sum(axis=-1)
        gt_judge_norm = (exp_rating - 1.0) / 4.0  # [0, 1]

        # ---- AXIS 1c (Chronos single-concept exact match) ----
        single_match_scores = []
        single_indices = [i for i, p in enumerate(test_profs) if p.get("bucket") == "single"]
        if domain == "chronos" and single_indices:
            sys_sc = (
                "You are checking whether a time-series feature explanation correctly identifies the target concept "
                "(including direction/frequency/type). Respond strictly YES or NO."
            )
            sc_msgs = [
                f"Target concept: {test_profs[i]['primary_tag'].replace('_', ' ')}\n"
                f"Candidate explanation: {exps[i]}\n"
                "Does the candidate explanation correctly identify this target concept (YES or NO)?"
                for i in single_indices
            ]
            p_sc = judge.score_choices(sys_sc, sc_msgs, ["YES", "NO"])[:, 0]
            single_match_scores = p_sc.tolist()

        # ---- AXIS 2: Shortcut-Proof Random-Offset Natural-Window Detection ----
        sys_det = (
            f"You are evaluating a Sparse Autoencoder feature explanation for a {'time-series' if domain=='chronos' else 'protein sequence'} model. "
            "Given ONLY the feature explanation and an unlabeled held-out window summary, judge whether the window "
            "clearly exhibits the pattern described by the explanation. Respond strictly YES or NO."
        )
        det_msgs = []
        det_labels = []
        det_feat_idx = []
        for i, p in enumerate(test_profs):
            for w in p["eval_detection_random"]:
                det_msgs.append(
                    f"Feature explanation:\n{exps[i]}\n\nHeld-out random-offset window:\n{w['summary']}\n\n"
                    "Does this window exhibit the described feature pattern? Answer YES or NO:"
                )
                det_labels.append(int(w["label"]))
                det_feat_idx.append(i)
        p_det = judge.score_choices(sys_det, det_msgs, ["YES", "NO"])[:, 0]
        det_labels_arr = np.asarray(det_labels)
        det_bal_acc = float(balanced_accuracy_score(det_labels_arr, (p_det >= 0.5).astype(int)))
        det_auroc = float(roc_auc_score(det_labels_arr, p_det))

        # Per-feature detection AUC / pairwise margin (active mean p - inactive mean p)
        per_feat_det_margin = []
        per_feat_det_acc = []
        for i in range(len(test_profs)):
            m = np.array(det_feat_idx) == i
            pi = p_det[m]
            yi = det_labels_arr[m]
            pos_mean = float(pi[yi == 1].mean())
            neg_mean = float(pi[yi == 0].mean())
            per_feat_det_margin.append(pos_mean - neg_mean)
            per_feat_det_acc.append(float(balanced_accuracy_score(yi, (pi >= 0.5).astype(int))))

        # ---- AXIS 3a: Nearest-Neighbor Discrimination (McCann, 2026; position-debiased A/B) ----
        sys_disc = (
            f"You are comparing two held-out {'time-series' if domain=='chronos' else 'protein segment'} examples "
            "(Option A and Option B) against a feature explanation. Choose which option better matches the specific "
            "pattern described in the feature explanation. Respond strictly A or B."
        )
        disc_msgs_ab, disc_msgs_ba = [], []
        for i, p in enumerate(test_profs):
            pair = p["eval_discrimination_pair"]
            disc_msgs_ab.append(
                f"Feature explanation:\n{exps[i]}\n\n"
                f"Option A: {pair['target_summary']}\n\n"
                f"Option B: {pair['neighbor_summary']}\n\n"
                "Which option better matches the explanation (A or B)?"
            )
            disc_msgs_ba.append(
                f"Feature explanation:\n{exps[i]}\n\n"
                f"Option A: {pair['neighbor_summary']}\n\n"
                f"Option B: {pair['target_summary']}\n\n"
                "Which option better matches the explanation (A or B)?"
            )
        p_ab = judge.score_choices(sys_disc, disc_msgs_ab, ["A", "B"])[:, 0]  # P(A | target=A)
        p_ba = judge.score_choices(sys_disc, disc_msgs_ba, ["A", "B"])[:, 1]  # P(B | target=B)
        disc_prob = 0.5 * (p_ab + p_ba)  # position-debiased P(correct)
        disc_acc = float((disc_prob > 0.5).mean())
        disc_mean_prob = float(disc_prob.mean())

        # ---- AXIS 4: Causal Steering Fidelity ----
        if domain == "chronos":
            # Probe 1: Directional polarity implied by explanation (U=upward/positive, D=downward/negative, N=neutral/oscillatory)
            sys_pol = (
                "Given a time-series feature explanation, classify its primary net directional shift on values/trend: "
                "U = upward / positive increase / upward shift / positive spike, "
                "D = downward / negative decrease / downward shift / negative dip, "
                "N = neutral / symmetric oscillation / volatility / noise without clear net upward or downward direction. "
                "Respond strictly with a single letter: U, D, or N."
            )
            pol_msgs = [f"Feature explanation:\n{ex}\n\nDirectional polarity (U, D, or N):" for ex in exps]
            p_pol = judge.score_choices(sys_pol, pol_msgs, ["U", "D", "N"])
            implied_dir = p_pol[:, 0] - p_pol[:, 1]  # in [-1, +1]

            # Empirical causal shift composite: d_level + 0.5 * d_slope
            emp_dir = np.array([
                p["steering"]["d_level"] + 0.5 * p["steering"]["d_slope"] for p in test_profs
            ])
            # Directional match accuracy on features with clear empirical directional shift (|emp_dir| > 0.25)
            sig_mask = np.abs(emp_dir) > 0.25
            if sig_mask.sum() > 0:
                dir_match = ((implied_dir[sig_mask] > 0) == (emp_dir[sig_mask] > 0)).astype(float)
                causal_dir_acc = float(dir_match.mean())
            else:
                causal_dir_acc = 0.5
            # Signed Pearson correlation between implied direction and actual Chronos forecast shift
            if np.std(implied_dir) > 1e-6 and np.std(emp_dir) > 1e-6:
                causal_corr = float(np.corrcoef(implied_dir, emp_dir)[0, 1])
            else:
                causal_corr = 0.0

            # Also probe volatility/oscillation activation implied by explanation vs empirical d_std + d_high_fft + d_low_fft
            sys_vol = (
                "Does this time-series feature explanation describe oscillation, seasonality, cycles, or high volatility/variance? "
                "Respond strictly YES or NO."
            )
            p_vol = judge.score_choices(sys_vol, [f"Feature explanation:\n{ex}\n\nAnswer YES or NO:" for ex in exps], ["YES", "NO"])[:, 0]
            emp_vol = np.array([p["steering"]["d_std"] + p["steering"]["d_low_fft"] + p["steering"]["d_high_fft"] for p in test_profs])
            vol_corr = float(np.corrcoef(p_vol, emp_vol)[0, 1]) if np.std(p_vol) > 1e-6 else 0.0

            # Per-feature continuous causal alignment score in [0, 1]
            per_feat_causal = []
            for i in range(len(test_profs)):
                if abs(emp_dir[i]) > 0.25:
                    # Alignment of sign: +1 if matching sign, 0 if opposite
                    s = 0.5 + 0.5 * np.sign(emp_dir[i]) * implied_dir[i]
                else:
                    # For non-directional features, neutral polarity probability P(N) rewards fidelity
                    s = float(p_pol[i, 2])
                per_feat_causal.append(float(s))

            causal_summary = {
                "causal_directional_acc": causal_dir_acc,
                "causal_dir_n_sig": int(sig_mask.sum()),
                "causal_dir_corr": causal_corr,
                "causal_vol_osc_corr": vol_corr,
                "causal_fidelity_score": float(np.mean(per_feat_causal)),
            }
        else:
            # Protein: probe 7 physicochemical classes via YES/NO logprobs and align with ESM-2 Layer-4 causal steering class shifts
            class_names = list(AA_CLASSES.keys())
            class_prompts = {
                "hydrophobic": "hydrophobic or aliphatic/nonpolar residues (A, I, L, M, F, V, W, Y) or transmembrane/hydrophobic core",
                "positively_charged": "positively charged / basic residues (K, R, H) or basic nuclear/DNA-binding motifs",
                "negatively_charged": "negatively charged / acidic residues (D, E)",
                "polar_uncharged": "polar uncharged residues (S, T, N, Q) or glycosylation/phosphorylation sites",
                "aromatic": "aromatic residues (F, W, Y)",
                "cysteine": "cysteine (C) residues, disulfide bonds, or zinc-finger/metal-binding sites",
                "proline_glycine": "proline (P) or glycine (G) rich loops, turns, or structural kinks",
            }
            sys_pc = (
                "Does this protein SAE feature explanation mention or strongly imply enrichment of the specified "
                "amino-acid physicochemical class? Respond strictly YES or NO."
            )
            implied_mat = np.zeros((len(exps), len(class_names)), dtype=np.float64)
            for c_idx, cname in enumerate(class_names):
                msgs = [
                    f"Feature explanation:\n{ex}\n\nTarget physicochemical class: {class_prompts[cname]}\nAnswer YES or NO:"
                    for ex in exps
                ]
                implied_mat[:, c_idx] = judge.score_choices(sys_pc, msgs, ["YES", "NO"])[:, 0]

            emp_mat = np.array([
                [p["steering"]["class_shifts"][c] for c in class_names] for p in test_profs
            ], dtype=np.float64)

            # Per-feature centered cosine similarity between implied class profile and empirical ESM-2 steering class shift
            per_feat_causal = []
            top1_hits = []
            for i in range(len(test_profs)):
                q = implied_mat[i] - implied_mat[i].mean()
                e = emp_mat[i] - emp_mat[i].mean()
                denom = (np.linalg.norm(q) * np.linalg.norm(e))
                cos = float(np.dot(q, e) / denom) if denom > 1e-6 else 0.0
                per_feat_causal.append(0.5 + 0.5 * cos)  # map [-1, 1] -> [0, 1]
                # Top-2 overlap check: is the top empirically boosted class in top-2 implied classes?
                top_emp = int(np.argmax(emp_mat[i]))
                top2_imp = set(np.argsort(implied_mat[i])[-2:].tolist())
                top1_hits.append(1.0 if top_emp in top2_imp else 0.0)

            causal_summary = {
                "causal_class_cos_raw": float(np.mean([(x - 0.5) * 2.0 for x in per_feat_causal])),
                "causal_top2_class_hit": float(np.mean(top1_hits)),
                "causal_fidelity_score": float(np.mean(per_feat_causal)),
            }

        # Collision-adjusted detection (McCann, 2026 inspired: penalize detection by non-collision uniqueness factor)
        collision_adj_det = float(det_bal_acc * (1.0 - 0.5 * collision_85))

        per_method_metrics[m_name] = {
            "gt_embed_cos": float(gt_cos.mean()),
            "gt_judge_agreement": float(gt_judge_norm.mean()),
            "single_concept_acc": float(np.mean([1.0 if s >= 0.5 else 0.0 for s in single_match_scores])) if single_match_scores else None,
            "single_concept_prob": float(np.mean(single_match_scores)) if single_match_scores else None,
            "det_bal_acc": det_bal_acc,
            "det_auroc": det_auroc,
            "det_margin": float(np.mean(per_feat_det_margin)),
            "disc_acc": disc_acc,
            "disc_mean_prob": disc_mean_prob,
            "collision_rate_85": collision_85,
            "collision_rate_90": collision_90,
            "mean_max_nn_sim": mean_max_nn_sim,
            "unique_exact_ratio": unique_exact_ratio,
            "collision_adj_det": collision_adj_det,
            **causal_summary,
            "eval_seconds": float(time.time() - t0),
        }

        per_feature_records[m_name] = [
            {
                "fid": int(test_profs[i]["fid"]),
                "bucket": test_profs[i].get("bucket", "protein"),
                "max_train_cos": float(test_profs[i]["max_train_cos"]),
                "gt_embed_cos": float(gt_cos[i]),
                "gt_judge_agreement": float(gt_judge_norm[i]),
                "det_acc": float(per_feat_det_acc[i]),
                "det_margin": float(per_feat_det_margin[i]),
                "disc_prob": float(disc_prob[i]),
                "disc_correct": int(disc_prob[i] > 0.5),
                "max_other_sim": float(max_other_sim[i]),
                "causal_fidelity": float(per_feat_causal[i]),
                "explanation": exps[i],
            }
            for i in range(len(test_profs))
        ]

        print(
            f"    GT_cos={gt_cos.mean():.3f} | GT_judge={gt_judge_norm.mean():.3f} | "
            f"Det_BalAcc={det_bal_acc:.3f} (AUC={det_auroc:.3f}) | "
            f"Disc_Acc={disc_acc:.3f} | Coll@0.85={collision_85:.2%} | "
            f"Causal={causal_summary['causal_fidelity_score']:.3f} ({time.time()-t0:.1f}s)"
        )

    # ---- AXIS 4b: Evaluate D2 Algebraic Interventions (Chronos only) ----
    intervention_eval = {}
    if domain == "chronos" and latent_v.get("intervention_meta"):
        print("\n  Evaluating D2_Latent_DecoderOnly Algebraic Interventions (Joint Composition & Sign Reversal)...")
        d2_int = latent_v["D2_Latent_DecoderOnly"].get("interventions", {})
        int_meta = latent_v["intervention_meta"]

        if "joint_composition" in d2_int:
            preds = d2_int["joint_composition"]
            metas = int_meta["joint_composition"]
            sys_j = "Check whether a time-series feature description mentions or describes the specified concept. Respond strictly YES or NO."
            msgs_a = [
                f"Feature description: {pr}\nConcept to check: {m['concept_a'].replace('_', ' ')}\nDoes the description capture this concept (YES or NO)?"
                for pr, m in zip(preds, metas)
            ]
            msgs_b = [
                f"Feature description: {pr}\nConcept to check: {m['concept_b'].replace('_', ' ')}\nDoes the description capture this concept (YES or NO)?"
                for pr, m in zip(preds, metas)
            ]
            pa = judge.score_choices(sys_j, msgs_a, ["YES", "NO"])[:, 0]
            pb = judge.score_choices(sys_j, msgs_b, ["YES", "NO"])[:, 0]
            ha = (pa >= 0.5).astype(int)
            hb = (pb >= 0.5).astype(int)
            intervention_eval["joint_composition"] = {
                "n_pairs": len(preds),
                "mention_a_rate": float(ha.mean()),
                "mention_b_rate": float(hb.mean()),
                "mention_either_rate": float(((ha + hb) >= 1).mean()),
                "mention_both_rate": float(((ha + hb) == 2).mean()),
                "examples": [
                    {"pair": f"{m['concept_a']} + {m['concept_b']}", "pred": pr, "p_a": float(a), "p_b": float(b)}
                    for m, pr, a, b in zip(metas[:10], preds[:10], pa[:10], pb[:10])
                ],
            }
            print(f"    Joint Composition ({len(preds)} pairs): either={intervention_eval['joint_composition']['mention_either_rate']:.1%}, "
                  f"both={intervention_eval['joint_composition']['mention_both_rate']:.1%}")

        if "sign_reversal" in d2_int:
            preds = d2_int["sign_reversal"]
            metas = int_meta["sign_reversal"]
            sys_r = "Check whether a time-series feature description matches the specified concept and direction. Respond strictly YES or NO."
            msgs_orig = [
                f"Feature description: {pr}\nConcept: {m['original_concept'].replace('_', ' ')}\nMatches this exact concept & direction (YES or NO)?"
                for pr, m in zip(preds, metas)
            ]
            msgs_opp = [
                f"Feature description: {pr}\nConcept: {m['expected_opposite'].replace('_', ' ')}\nMatches this exact concept & direction (YES or NO)?"
                for pr, m in zip(preds, metas)
            ]
            p_orig = judge.score_choices(sys_r, msgs_orig, ["YES", "NO"])[:, 0]
            p_opp = judge.score_choices(sys_r, msgs_opp, ["YES", "NO"])[:, 0]
            intervention_eval["sign_reversal"] = {
                "n_features": len(preds),
                "flipped_to_opposite_rate": float((p_opp >= 0.5).mean()),
                "stayed_original_rate": float((p_orig >= 0.5).mean()),
                "mean_p_opposite": float(p_opp.mean()),
                "mean_p_original": float(p_orig.mean()),
                "examples": [
                    {"orig": m["original_concept"], "expected_opp": m["expected_opposite"], "pred": pr, "p_opp": float(po), "p_orig": float(pr_o)}
                    for m, pr, po, pr_o in zip(metas[:10], preds[:10], p_opp[:10], p_orig[:10])
                ],
            }
            print(f"    Sign Reversal ({len(preds)} feats): flipped_to_opposite={intervention_eval['sign_reversal']['flipped_to_opposite_rate']:.1%}, "
                  f"stayed_original={intervention_eval['sign_reversal']['stayed_original_rate']:.1%}")

    out_bundle = {
        "domain": domain,
        "judge_model": "Qwen/Qwen3-14B",
        "embedder_model": "sentence-transformers/all-MiniLM-L6-v2",
        "n_test_features": len(test_profs),
        "shortcut_audit": shortcut_audit,
        "summary_metrics": per_method_metrics,
        "per_feature_records": per_feature_records,
        "d2_interventions": intervention_eval,
    }
    out_path = f"results/{domain}/evaluation_results.json"
    with open(out_path, "w") as f_out:
        json.dump(out_bundle, f_out, indent=2)
    print(f"Saved evaluation results to {out_path}")
    return out_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["chronos", "protein"])
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    embedder = OfflineMiniLMEmbedder(device="cuda")
    judge = Qwen3LogprobJudge(model_name="Qwen/Qwen3-14B", batch_size=args.batch_size)

    for dom in args.domains:
        evaluate_domain(dom, embedder, judge)
    print("\n=== Stage C (4-Axis Shortcut-Proof Evaluation) COMPLETED! ===")


if __name__ == "__main__":
    main()
