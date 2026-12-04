"""Stage B1: Behavioral ICL (D1), Causal Steering-Informed (D3), Raw Zero-Shot (B2),
k-NN Decoder Retrieval (B3), and Shuffled Control (B0) Verbalizers using Qwen2.5-7B-Instruct.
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
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_system_prompt(domain: str) -> str:
    if domain == "chronos":
        return (
            "You are a mechanistic interpretability researcher explaining Sparse Autoencoder (SAE) features "
            "from a time-series foundation model (Chronos-T5). Given feature evidence, output ONLY a concise, "
            "specific 1-2 sentence natural-language explanation naming the exact temporal pattern(s) "
            "(e.g., upward/downward linear trend, low-frequency seasonality, high-frequency oscillation, "
            "upward/downward level shift, positive spike, negative dip, high-volatility burst, damped oscillation, "
            "accelerating growth, stationary white noise, composite combination, or specific real-world sensor pattern) "
            "and key quantitative characteristics. Be precise and distinctive; avoid generic boilerplate."
        )
    return (
        "You are a mechanistic interpretability researcher explaining Sparse Autoencoder (SAE) features "
        "from a protein language model (ESM-2). Given feature evidence from activating protein segments "
        "(without database labels), output ONLY a concise, specific 1-2 sentence natural-language explanation "
        "describing the exact sequence motif, amino-acid physicochemical signature, sequence position bias, "
        "and likely structural or biological role this feature detects. Be precise and distinctive; avoid generic boilerplate."
    )


def format_struct_block(
    prof: Dict[str, Any],
    domain: str,
    include_neg: bool = False,
    include_steer: bool = False,
    max_pos: int = 5,
    max_neg: int = 3,
) -> str:
    pos_list = prof["top5_struct"][:max_pos]
    lines = [f"Top-{len(pos_list)} Activating Examples:"]
    for i, s in enumerate(pos_list, 1):
        lines.append(f"  {i}. {s}")
    if domain == "protein" and prof.get("shared_kmers"):
        lines.append(f"Shared 3-mer motifs across top activating segments: {', '.join(prof['shared_kmers'])}")
    if include_neg:
        neg_list = prof["neg3_struct"][:max_neg]
        lines.append("Contrastive Non-Activating Examples (feature activation = 0):")
        for i, s in enumerate(neg_list, 1):
            lines.append(f"  N{i}. {s}")
    if include_steer:
        lines.append(prof["steering"]["summary"])
    return "\n".join(lines)


def format_raw_block(prof: Dict[str, Any], domain: str) -> str:
    if domain == "chronos":
        lines = ["Top-5 Activating Standardized Time Series (32 uniform samples each):"]
    else:
        lines = ["Top-5 Activating Protein Amino-Acid Segments (31 residues centered on peak activation):"]
    for i, s in enumerate(prof["top5_raw"], 1):
        lines.append(f"  {i}. {s}")
    return "\n".join(lines)


def select_fewshot_exemplars(train_profiles: List[Dict[str, Any]], domain: str, k: int = 5) -> List[Dict[str, Any]]:
    """Select k diverse, high-signal few-shot exemplars strictly from the train split."""
    if domain == "chronos":
        wanted = [
            "upward_linear_trend",
            "low_freq_seasonality",
            "downward_level_shift",
            "positive_spike_anomaly",
            "high_volatility_burst",
        ]
        chosen = []
        used = set()
        for tag in wanted:
            cands = [p for p in train_profiles if p["primary_tag"] == tag and p["fid"] not in used]
            if cands:
                cands.sort(key=lambda p: p["selectivity_auc"], reverse=True)
                chosen.append(cands[0])
                used.add(cands[0]["fid"])
        for p in train_profiles:
            if len(chosen) >= k:
                break
            if p["fid"] not in used:
                chosen.append(p)
                used.add(p["fid"])
        return chosen[:k]
    else:
        # Spread across distinct high-coherence protein features
        sorted_tr = sorted(train_profiles, key=lambda p: p["coherence"], reverse=True)
        chosen = []
        seen_anchors = set()
        for p in sorted_tr:
            key = p["gt_description"][:50]
            if key in seen_anchors:
                continue
            chosen.append(p)
            seen_anchors.add(key)
            if len(chosen) >= k:
                break
        return chosen


def build_chat_prompt(
    tokenizer: Any,
    sys_prompt: str,
    user_msg: str,
    few_shot_pairs: List[tuple[str, str]] | None = None,
) -> str:
    msgs = [{"role": "system", "content": sys_prompt}]
    if few_shot_pairs:
        for u, a in few_shot_pairs:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": user_msg})
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def batched_generate(
    model: Any,
    tokenizer: Any,
    prompts: List[str],
    batch_size: int = 8,
    max_new_tokens: int = 90,
) -> Tuple[List[str], float]:
    outputs: List[str] = []
    t0 = time.time()
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=12288,
        ).to(model.device)
        assert enc["input_ids"].shape[1] < 12000, f"Prompt unexpectedly hit max_length={enc['input_ids'].shape[1]}"
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        for row in gen:
            txt = tokenizer.decode(row[in_len:], skip_special_tokens=True).strip()
            # Clean whitespace to single concise paragraph
            txt = " ".join(txt.split())
            outputs.append(txt)
    return outputs, float(time.time() - t0)


def run_domain(domain: str, model: Any, tokenizer: Any, batch_size: int = 8) -> None:
    print(f"\n=== Running Prompt & k-NN Verbalizers on Domain: {domain} ===")
    prof_path = f"results/{domain}/feature_profiles.json"
    vec_path = f"results/{domain}/feature_vectors.pt"
    with open(prof_path) as f:
        data = json.load(f)
    vecs = torch.load(vec_path, map_location="cpu", weights_only=False)

    train_profs = data["profiles"]["train"]
    test_profs = data["profiles"]["test"]
    sys_prompt = build_system_prompt(domain)

    # Few-shot exemplars strictly from train_profs (4 diverse exemplars with compact top-3 pos + 2 neg)
    fs_ex = select_fewshot_exemplars(train_profs, domain, k=4)
    fs_ids = [p["fid"] for p in fs_ex]
    print(f"  Selected 4-shot train exemplar fids: {fs_ids}")

    d1_fs_pairs = [
        (
            format_struct_block(p, domain, include_neg=True, include_steer=False, max_pos=3, max_neg=2)
            + "\nExplain what this SAE feature detects in 1-2 concise sentences:",
            p["gt_description"],
        )
        for p in fs_ex
    ]
    d3_steer_pairs = [
        (
            p["steering"]["summary"]
            + "\nBased solely on this causal steering effect, explain what this SAE feature represents in 1-2 concise sentences:",
            p["gt_description"],
        )
        for p in fs_ex[:3]
    ]
    d3_hybrid_pairs = [
        (
            format_struct_block(p, domain, include_neg=True, include_steer=True, max_pos=3, max_neg=2)
            + "\nSynthesize both the activating behavioral patterns and causal steering effect to explain this SAE feature in 1-2 concise sentences:",
            p["gt_description"],
        )
        for p in fs_ex
    ]

    conditions: Dict[str, List[str]] = {
        "B2_Raw_ZeroShot": [
            build_chat_prompt(
                tokenizer,
                sys_prompt,
                format_raw_block(p, domain) + "\nExplain what this SAE feature detects in 1-2 concise sentences:",
            )
            for p in test_profs
        ],
        "D1_Struct_ZeroShot": [
            build_chat_prompt(
                tokenizer,
                sys_prompt,
                format_struct_block(p, domain, include_neg=False, include_steer=False)
                + "\nExplain what this SAE feature detects in 1-2 concise sentences:",
            )
            for p in test_profs
        ],
        "D1_Struct_FewShot_ICL": [
            build_chat_prompt(
                tokenizer,
                sys_prompt,
                format_struct_block(p, domain, include_neg=True, include_steer=False)
                + "\nExplain what this SAE feature detects in 1-2 concise sentences:",
                few_shot_pairs=d1_fs_pairs,
            )
            for p in test_profs
        ],
        "D3_Steering_Only": [
            build_chat_prompt(
                tokenizer,
                sys_prompt,
                p["steering"]["summary"]
                + "\nBased solely on this causal steering effect, explain what this SAE feature represents in 1-2 concise sentences:",
                few_shot_pairs=d3_steer_pairs,
            )
            for p in test_profs
        ],
        "D3_Hybrid_Steering_ICL": [
            build_chat_prompt(
                tokenizer,
                sys_prompt,
                format_struct_block(p, domain, include_neg=True, include_steer=True)
                + "\nSynthesize both the activating behavioral patterns and causal steering effect to explain this SAE feature in 1-2 concise sentences:",
                few_shot_pairs=d3_hybrid_pairs,
            )
            for p in test_profs
        ],
    }

    results: Dict[str, Dict[int, str]] = {}
    timings: Dict[str, float] = {}
    sample_prompts: Dict[str, str] = {}

    for cname, prompts in conditions.items():
        print(f"  Generating {cname} ({len(prompts)} features)...")
        # Use smaller batch size for long few-shot prompts to stay super fast and memory-safe
        bs = batch_size if "ZeroShot" in cname or "Steering_Only" in cname else max(4, batch_size // 2)
        exps, sec = batched_generate(model, tokenizer, prompts, batch_size=bs, max_new_tokens=90)
        results[cname] = {int(p["fid"]): exp for p, exp in zip(test_profs, exps)}
        timings[cname] = sec
        sample_prompts[cname] = prompts[0][:2500]
        print(f"    Done in {sec:.1f}s. Sample[0]: {exps[0][:140]}")

    # B3_kNN_Decoder: pure cosine nearest neighbor in SAE decoder vector space
    W_tr = F.normalize(vecs["W_dec_train"].float(), dim=-1)
    W_te = F.normalize(vecs["W_dec_test"].float(), dim=-1)
    sim = W_te @ W_tr.T  # (N_test, N_train)
    nn_idx = sim.argmax(dim=-1).numpy()
    results["B3_kNN_Decoder"] = {
        int(test_profs[i]["fid"]): train_profs[int(nn_idx[i])]["gt_description"]
        for i in range(len(test_profs))
    }
    timings["B3_kNN_Decoder"] = 0.01

    # B0_Shuffled: deterministic cyclic derangement of D3_Hybrid_Steering_ICL
    fids = [int(p["fid"]) for p in test_profs]
    d3_list = [results["D3_Hybrid_Steering_ICL"][f] for f in fids]
    shift = 37 % len(fids)
    results["B0_Shuffled"] = {fids[i]: d3_list[(i + shift) % len(fids)] for i in range(len(fids))}
    timings["B0_Shuffled"] = 0.0

    out_path = f"results/{domain}/verbalizations_prompt.json"
    with open(out_path, "w") as f_out:
        json.dump(
            {
                "domain": domain,
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "few_shot_train_fids": fs_ids,
                "timings_sec": timings,
                "explanations": {k: {str(fid): v for fid, v in d.items()} for k, d in results.items()},
                "sample_prompts": sample_prompts,
            },
            f_out,
            indent=2,
        )
    print(f"  Saved prompt verbalizations to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["chronos", "protein"])
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    model_name = "Qwen/Qwen2.5-7B-Instruct"
    print(f"Loading verbalizer LLM backbone: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        use_kernels=False,
        local_files_only=True,
    )
    model.eval()

    for dom in args.domains:
        run_domain(dom, model, tokenizer, batch_size=args.batch_size)
    print("\n=== Stage B1 (Prompt & k-NN Verbalizers) COMPLETED! ===")


if __name__ == "__main__":
    main()
