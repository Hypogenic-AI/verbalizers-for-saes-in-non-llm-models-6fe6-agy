"""Targeted Mechanistic Follow-Up Experiment (Chronos-T5):
Tests whether explicitly separating Read (input trigger) and Write (causal forecast steering)
in a structured Dual Read-Write Hybrid Verbalizer (`D3_Dual_ReadWrite`) resolves the
Read-vs-Write dissociation discovered between D1_Struct_FewShot_ICL and D3_Steering_Only.
"""
from __future__ import annotations

import json
import time
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from stage_b_prompt_verbalizers import batched_generate, format_struct_block, select_fewshot_exemplars
from stage_c_evaluate import OfflineMiniLMEmbedder, Qwen3LogprobJudge


def build_dual_target(prof: dict) -> str:
    st = prof["steering"]
    eff_dir = st["d_level"] + 0.5 * st["d_slope"]
    if eff_dir > 0.25:
        c_dir = f"steers forecast UPWARD (Δlevel={st['d_level']:+.2f}σ, Δslope={st['d_slope']:+.2f}σ)"
    elif eff_dir < -0.25:
        c_dir = f"steers forecast DOWNWARD (Δlevel={st['d_level']:+.2f}σ, Δslope={st['d_slope']:+.2f}σ)"
    else:
        c_dir = f"causes neutral net shift (Δlevel={st['d_level']:+.2f}σ, Δvol={st['d_std']:+.2f}σ)"
    return f"Input trigger: {prof['gt_description']} Causal forecast effect: {c_dir}."


def main() -> None:
    with open("results/chronos/feature_profiles.json") as f:
        profs = json.load(f)["profiles"]
    train_profs = profs["train"]
    test_profs = profs["test"]

    # 1. Generate Dual Read-Write explanations with Qwen2.5-7B-Instruct
    print("[1] Generating D3_Dual_ReadWrite explanations on Chronos-T5 (Qwen2.5-7B-Instruct)...")
    v_name = "Qwen/Qwen2.5-7B-Instruct"
    v_tok = AutoTokenizer.from_pretrained(v_name, padding_side="left", local_files_only=True)
    if v_tok.pad_token is None:
        v_tok.pad_token = v_tok.eos_token
    v_mod = AutoModelForCausalLM.from_pretrained(
        v_name, dtype=torch.bfloat16, device_map="auto", use_kernels=False, local_files_only=True
    )
    v_mod.eval()

    sys_p = (
        "You are a mechanistic interpretability researcher explaining Chronos-T5 time-series SAE features. "
        "Because a feature's input trigger and causal forecast effect can differ (e.g., mean-reversion or damping), "
        "always output EXACTLY two concise sentences in the format:\n"
        "Input trigger: <exact temporal pattern activating the feature>. "
        "Causal forecast effect: <exact direction and nature of how +α steering shifts the forecast>."
    )
    fs_ex = select_fewshot_exemplars(train_profs, "chronos", k=4)
    fs_msgs = []
    for p in fs_ex:
        u = format_struct_block(p, "chronos", include_neg=True, include_steer=True, max_pos=3, max_neg=2)
        fs_msgs.append({"role": "user", "content": u + "\nWrite the two-sentence Read-Write explanation:"})
        fs_msgs.append({"role": "assistant", "content": build_dual_target(p)})

    prompts = []
    for p in test_profs:
        u = format_struct_block(p, "chronos", include_neg=True, include_steer=True, max_pos=5, max_neg=3)
        msgs = [{"role": "system", "content": sys_p}] + fs_msgs + [
            {"role": "user", "content": u + "\nWrite the two-sentence Read-Write explanation:"}
        ]
        prompts.append(v_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    exps, gen_sec = batched_generate(v_mod, v_tok, prompts, batch_size=4, max_new_tokens=110)
    print(f"  Generated 80 Dual Read-Write explanations in {gen_sec:.1f}s. Sample[0]: {exps[0]}")
    del v_mod
    torch.cuda.empty_cache()

    # 2. Evaluate on exact same 4-axis protocol with Qwen3-14B + MiniLM
    print("[2] Evaluating D3_Dual_ReadWrite on all 4 axes with Qwen3-14B...")
    embedder = OfflineMiniLMEmbedder(device="cuda")
    judge = Qwen3LogprobJudge(model_name="Qwen/Qwen3-14B", batch_size=16)

    gt_descs = [p["gt_description"] for p in test_profs]
    gt_embs = embedder.encode(gt_descs)
    exp_embs = embedder.encode(exps)
    gt_cos = np.sum(exp_embs * gt_embs, axis=-1)

    sim_mat = exp_embs @ exp_embs.T
    np.fill_diagonal(sim_mat, -1.0)
    coll85 = float((sim_mat.max(axis=1) > 0.85).mean())

    # Axis 1: GT semantic agreement
    sys_gt = (
        "You are a strict scientific evaluator judging whether a candidate Sparse Autoencoder (SAE) "
        "feature explanation accurately matches the reference ground-truth concept. "
        "Rate agreement on a 1-5 scale: 1=unrelated or contradictory, 2=vague/weak overlap, "
        "3=partially correct, 4=mostly accurate with minor omission, 5=highly accurate and specific. "
        "Respond with ONLY a single digit: 1, 2, 3, 4, or 5."
    )
    gt_msgs = [f"Reference ground-truth feature concept:\n{gt}\n\nCandidate verbalizer explanation:\n{ex}\n\nRating (1-5):" for gt, ex in zip(gt_descs, exps)]
    p15 = judge.score_choices(sys_gt, gt_msgs, ["1", "2", "3", "4", "5"])
    gt_judge = ((p15 * np.array([1.0, 2.0, 3.0, 4.0, 5.0])).sum(axis=-1) - 1.0) / 4.0

    # Axis 2: Random-offset detection
    sys_det = (
        "You are evaluating a Sparse Autoencoder feature explanation for a time-series model. "
        "Given ONLY the feature explanation and an unlabeled held-out window summary, judge whether the window "
        "clearly exhibits the input trigger pattern described by the explanation. Respond strictly YES or NO."
    )
    det_msgs, det_labels = [], []
    for i, p in enumerate(test_profs):
        for w in p["eval_detection_random"]:
            det_msgs.append(
                f"Feature explanation:\n{exps[i]}\n\nHeld-out random-offset window:\n{w['summary']}\n\n"
                "Does this window exhibit the described feature pattern? Answer YES or NO:"
            )
            det_labels.append(int(w["label"]))
    p_det = judge.score_choices(sys_det, det_msgs, ["YES", "NO"])[:, 0]
    det_ba = float(balanced_accuracy_score(det_labels, (p_det >= 0.5).astype(int)))
    det_auc = float(roc_auc_score(det_labels, p_det))

    # Axis 3: Nearest-neighbor discrimination
    sys_disc = (
        "You are comparing two held-out time-series examples (Option A and Option B) against a feature explanation. "
        "Choose which option better matches the specific pattern described in the feature explanation. Respond strictly A or B."
    )
    m_ab, m_ba = [], []
    for i, p in enumerate(test_profs):
        pair = p["eval_discrimination_pair"]
        m_ab.append(f"Feature explanation:\n{exps[i]}\n\nOption A: {pair['target_summary']}\n\nOption B: {pair['neighbor_summary']}\n\nWhich option better matches the explanation (A or B)?")
        m_ba.append(f"Feature explanation:\n{exps[i]}\n\nOption A: {pair['neighbor_summary']}\n\nOption B: {pair['target_summary']}\n\nWhich option better matches the explanation (A or B)?")
    disc_prob = 0.5 * (judge.score_choices(sys_disc, m_ab, ["A", "B"])[:, 0] + judge.score_choices(sys_disc, m_ba, ["A", "B"])[:, 1])
    disc_acc = float((disc_prob > 0.5).mean())

    # Axis 4: Causal steering fidelity (probing the causal forecast shift implied by the explanation!)
    sys_pol = (
        "Given a time-series feature explanation, classify its stated CAUSAL FORECAST EFFECT direction when steered: "
        "U = upward / positive increase, D = downward / negative decrease, N = neutral / no clear net direction. "
        "Respond strictly with a single letter: U, D, or N."
    )
    p_pol = judge.score_choices(sys_pol, [f"Feature explanation:\n{ex}\n\nCausal forecast direction (U, D, or N):" for ex in exps], ["U", "D", "N"])
    implied_dir = p_pol[:, 0] - p_pol[:, 1]
    emp_dir = np.array([p["steering"]["d_level"] + 0.5 * p["steering"]["d_slope"] for p in test_profs])
    sig = np.abs(emp_dir) > 0.25
    dir_acc = float(((implied_dir[sig] > 0) == (emp_dir[sig] > 0)).mean())
    dir_corr = float(np.corrcoef(implied_dir, emp_dir)[0, 1])
    per_c = [
        float(0.5 + 0.5 * np.sign(emp_dir[i]) * implied_dir[i]) if abs(emp_dir[i]) > 0.25 else float(p_pol[i, 2])
        for i in range(len(test_profs))
    ]

    res = {
        "method": "D3_Dual_ReadWrite_Ablation",
        "gen_seconds": gen_sec,
        "gt_embed_cos": float(gt_cos.mean()),
        "gt_judge_agreement": float(gt_judge.mean()),
        "det_bal_acc": det_ba,
        "det_auroc": det_auc,
        "disc_acc": disc_acc,
        "disc_mean_prob": float(disc_prob.mean()),
        "collision_rate_85": coll85,
        "causal_directional_acc": dir_acc,
        "causal_dir_corr": dir_corr,
        "causal_fidelity_score": float(np.mean(per_c)),
        "sample_explanations": [
            {"fid": test_profs[i]["fid"], "tag": test_profs[i]["primary_tag"], "emp_dir": float(emp_dir[i]), "explanation": exps[i]}
            for i in range(10)
        ],
    }
    with open("results/chronos/ablation_dual_readwrite.json", "w") as f:
        json.dump(res, f, indent=2)
    print("\n=== D3_Dual_ReadWrite Ablation Results ===")
    print(json.dumps({k: v for k, v in res.items() if k != "sample_explanations"}, indent=2))


if __name__ == "__main__":
    main()
