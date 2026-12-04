"""Stage B2: Cross-Modal Representation-Space SAE Verbalizer (Direction 2)
Extends SAEVerbalizer (Meng et al., 2026) & DAO (Yamamoto et al., 2026) to non-LLM SAEs:
- Trainable MLP cross-modal projector P_phi: R^{d_in} -> R^{K x d_LLM}
- Norm-matched additive injection at layer L_inj=1 over K=4 `?` placeholder tokens
- Downstream LoRA fine-tuning (layers > L_inj) on Qwen2.5-7B-Instruct
- Evaluates:
    (1) D2_Latent_DecoderOnly (w_dec only; zero behavioral retrieval at inference)
    (2) D2_Latent_DecoderPlusAct ([w_dec, h_bar])
    (3) Compositional Joint Injection: normalize(w_a + w_b)
    (4) Direction Sign Reversal: -w_a
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CrossModalProjector(nn.Module):
    """Lightweight 2-layer MLP projecting a non-LLM SAE vector into K LLM soft tokens."""

    def __init__(self, d_in: int, d_llm: int, n_tokens: int = 4, hidden: int = 1024):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_llm = d_llm
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, n_tokens * d_llm),
        )

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        out = self.net(v)
        return out.view(v.shape[0], self.n_tokens, self.d_llm)


def build_injection_prompt(tokenizer: Any, domain: str, n_tokens: int = 4) -> Tuple[List[int], List[int]]:
    """Construct fixed chat prompt with K distinct '?' placeholder tokens and return
    (prompt_input_ids, placeholder_positions).
    """
    # Use a clean unique repeated marker token sequence we can locate unambiguously
    # Each '?' separated by spaces tokenizes predictably; we verify exact positions!
    marker = " ? " * n_tokens
    if domain == "chronos":
        sys_msg = "You are a cross-modal activation verbalizer explaining Chronos-T5 time-series SAE features."
        user_msg = (
            f"Non-LLM Chronos-T5 Layer-5 SAE feature latent vector:{marker}\n"
            "Explain the exact temporal pattern this feature detects in 1-2 concise sentences:"
        )
    else:
        sys_msg = "You are a cross-modal activation verbalizer explaining ESM-2 protein SAE features."
        user_msg = (
            f"Non-LLM ESM-2 Layer-4 SAE feature latent vector:{marker}\n"
            "Explain the exact protein sequence motif, physicochemical properties, and biological function "
            "this feature detects in 1-2 concise sentences:"
        )

    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]
    prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.encode(prompt_str, add_special_tokens=False)

    # Find positions of '?' tokens (matching '?' or ' ?')
    q_positions = [i for i, tid in enumerate(ids) if "?" in tokenizer.decode([tid])]
    assert len(q_positions) >= n_tokens, f"Found only {len(q_positions)} '?' tokens in prompt: {prompt_str}"
    q_positions = q_positions[:n_tokens]
    return ids, q_positions


def get_llm_layers(model: nn.Module) -> nn.ModuleList:
    """Safely retrieve transformer block list from PEFT-wrapped or raw Qwen2 model."""
    base = model
    if hasattr(base, "base_model"):
        base = base.base_model
    if hasattr(base, "model"):
        base = base.model
    if hasattr(base, "model") and hasattr(base.model, "layers"):
        return base.model.layers
    if hasattr(base, "layers"):
        return base.layers
    raise AttributeError(f"Could not locate transformer layers on {type(model)}")


class NormMatchedInjector:
    """Forward hook applying norm-matched additive injection at layer L_inj over K placeholder slots."""

    def __init__(self, target_layer: nn.Module, positions: List[int], alpha: float = 1.0):
        self.target_layer = target_layer
        self.positions = positions
        self.alpha = alpha
        self.current_proj: torch.Tensor | None = None  # (B, K, d_llm)
        self.handle = None

    def _hook(self, _module: nn.Module, _inp: Any, output: Any) -> Any:
        if self.current_proj is None:
            return output
        h = output[0] if isinstance(output, tuple) else output
        # Only inject during prefill (seq_len > max(positions)), NOT during 1-token KV-cached decode steps!
        if h.shape[1] <= max(self.positions):
            return output
        proj = self.current_proj.to(device=h.device, dtype=h.dtype)  # (B, K, D)
        B = h.shape[0]
        assert proj.shape[0] == B, f"Batch mismatch: h={h.shape}, proj={proj.shape}"

        h_new = h.clone()
        pos_t = torch.tensor(self.positions, device=h.device, dtype=torch.long)  # (K,)
        orig = h_new[:, pos_t, :]  # (B, K, D)
        orig_norm = orig.norm(dim=-1, keepdim=True).detach().clamp(min=1e-4)
        proj_unit = F.normalize(proj.float(), dim=-1).to(h.dtype)
        h_new[:, pos_t, :] = orig + self.alpha * orig_norm * proj_unit

        if isinstance(output, tuple):
            return (h_new,) + output[1:]
        return h_new

    def register(self) -> None:
        self.handle = self.target_layer.register_forward_hook(self._hook)

    def remove(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def train_and_eval_variant(
    domain: str,
    variant_name: str,
    V_train: torch.Tensor,  # (N_tr, d_in)
    V_test: torch.Tensor,   # (N_te, d_in)
    train_targets: List[str],
    test_fids: List[int],
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    n_tokens: int = 4,
    l_inj: int = 1,
    epochs: int = 10,
    batch_size: int = 16,
    lr_proj: float = 1e-3,
    lr_lora: float = 2e-4,
    intervention_vectors: Dict[str, torch.Tensor] | None = None,
) -> Dict[str, Any]:
    set_seed(42)
    device = "cuda"
    print(f"\n--- Training {variant_name} on {domain} (d_in={V_train.shape[1]}, N_tr={len(V_train)}, N_te={len(V_test)}) ---")
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        use_kernels=False,
        local_files_only=True,
    )
    n_layers = base_model.config.num_hidden_layers
    d_llm = base_model.config.hidden_size

    # Apply LoRA strictly to downstream layers (l > l_inj), matching SAEVerbalizer partial downstream tuning!
    downstream_layers = list(range(l_inj + 1, n_layers))
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        layers_to_transform=downstream_layers,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    prompt_ids, q_positions = build_injection_prompt(tokenizer, domain, n_tokens=n_tokens)
    print(f"  Prompt len={len(prompt_ids)}, injection layer={l_inj}, placeholder positions={q_positions}")

    # Pre-tokenize training examples (prompt + target + eos)
    train_seqs = []
    for txt in train_targets:
        tgt_ids = tokenizer.encode(txt.strip(), add_special_tokens=False)[:96] + [tokenizer.eos_token_id]
        inp = prompt_ids + tgt_ids
        lbl = [-100] * len(prompt_ids) + tgt_ids
        train_seqs.append((inp, lbl))

    projector = CrossModalProjector(d_in=V_train.shape[1], d_llm=d_llm, n_tokens=n_tokens, hidden=1024).to(device=device, dtype=torch.float32)
    layers = get_llm_layers(model)
    injector = NormMatchedInjector(layers[l_inj], q_positions, alpha=1.0)
    injector.register()

    opt = torch.optim.AdamW(
        [
            {"params": projector.parameters(), "lr": lr_proj, "weight_decay": 1e-2},
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": lr_lora, "weight_decay": 1e-2},
        ]
    )
    total_steps = epochs * math.ceil(len(train_seqs) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=1e-5)

    V_train_dev = V_train.to(device=device, dtype=torch.float32)
    loss_history = []
    try:
        for ep in range(epochs):
            order = list(range(len(train_seqs)))
            random.shuffle(order)
            ep_loss = 0.0
            n_b = 0
            for b0 in range(0, len(order), batch_size):
                b_idx = order[b0 : b0 + batch_size]
                max_len = max(len(train_seqs[i][0]) for i in b_idx)
                inp_t = torch.full((len(b_idx), max_len), tokenizer.pad_token_id, dtype=torch.long, device=device)
                att_t = torch.zeros((len(b_idx), max_len), dtype=torch.long, device=device)
                lbl_t = torch.full((len(b_idx), max_len), -100, dtype=torch.long, device=device)
                for r, i in enumerate(b_idx):
                    seq, lbl = train_seqs[i]
                    inp_t[r, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                    att_t[r, : len(seq)] = 1
                    lbl_t[r, : len(lbl)] = torch.tensor(lbl, dtype=torch.long, device=device)

                vb = V_train_dev[b_idx]
                # Small directional noise augmentation on the hypersphere for smoother OOD generalization
                vb_aug = F.normalize(vb + 0.04 * torch.randn_like(vb), dim=-1)
                injector.current_proj = projector(vb_aug)

                out = model(input_ids=inp_t, attention_mask=att_t, labels=lbl_t)
                loss = out.loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(projector.parameters()) + [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.item())
                n_b += 1
            avg_l = ep_loss / max(1, n_b)
            loss_history.append(avg_l)
            if (ep + 1) in {1, 3, 5, 8, epochs}:
                print(f"    Epoch {ep+1}/{epochs}: loss={avg_l:.4f}")

        # Evaluation on strictly held-out test features (ZERO behavioral retrieval!)
        model.eval()
        projector.eval()
        train_sec = float(time.time() - t0)

        @torch.no_grad()
        def _generate_from_vectors(V_mat: torch.Tensor) -> Tuple[List[str], float]:
            t_gen = time.time()
            preds: List[str] = []
            prompt_t = torch.tensor(prompt_ids, dtype=torch.long, device=device)
            bs_eval = 16
            for b0 in range(0, len(V_mat), bs_eval):
                vb = V_mat[b0 : b0 + bs_eval].to(device=device, dtype=torch.float32)
                B = vb.shape[0]
                injector.current_proj = projector(vb)
                in_ids = prompt_t.unsqueeze(0).repeat(B, 1)
                am = torch.ones_like(in_ids)
                gen = model.generate(
                    input_ids=in_ids,
                    attention_mask=am,
                    max_new_tokens=90,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                for row in gen:
                    txt = tokenizer.decode(row[len(prompt_ids) :], skip_special_tokens=True).strip()
                    preds.append(" ".join(txt.split()))
            return preds, float(time.time() - t_gen)

        test_preds, infer_sec = _generate_from_vectors(V_test)
        print(f"  Trained in {train_sec:.1f}s, inferred {len(test_preds)} held-out features in {infer_sec:.2f}s!")
        print(f"  Sample test prediction[0]: {test_preds[0][:150]}")

        interventions_out = {}
        if intervention_vectors:
            for k_name, v_int in intervention_vectors.items():
                int_preds, _ = _generate_from_vectors(v_int)
                interventions_out[k_name] = int_preds
                print(f"  Intervention '{k_name}' ({len(int_preds)} items) sample[0]: {int_preds[0][:140]}")

    finally:
        injector.remove()
        del model, base_model, projector
        torch.cuda.empty_cache()

    return {
        "variant": variant_name,
        "train_seconds": train_sec,
        "infer_seconds": infer_sec,
        "loss_history": loss_history,
        "explanations": {str(fid): pred for fid, pred in zip(test_fids, test_preds)},
        "interventions": interventions_out,
    }


def build_chronos_interventions(
    test_profs: List[Dict[str, Any]],
    W_test: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Build Joint Compositional Injection (w_a + w_b) and Sign Reversal (-w_a) test suites."""
    by_concept: Dict[str, List[int]] = {}
    for i, p in enumerate(test_profs):
        if p["bucket"] == "single":
            by_concept.setdefault(p["primary_tag"], []).append(i)

    # 1) Joint compositional pairs (30 diverse pairs across distinct concepts)
    pair_specs = [
        ("upward_linear_trend", "low_freq_seasonality"),
        ("downward_linear_trend", "low_freq_seasonality"),
        ("upward_linear_trend", "high_freq_oscillation"),
        ("downward_linear_trend", "high_freq_oscillation"),
        ("upward_linear_trend", "positive_spike_anomaly"),
        ("downward_linear_trend", "negative_dip_anomaly"),
        ("low_freq_seasonality", "positive_spike_anomaly"),
        ("low_freq_seasonality", "high_volatility_burst"),
        ("upward_level_shift", "high_volatility_burst"),
        ("downward_level_shift", "negative_dip_anomaly"),
        ("upward_level_shift", "low_freq_seasonality"),
        ("downward_level_shift", "high_freq_oscillation"),
        ("high_freq_oscillation", "positive_spike_anomaly"),
        ("damped_oscillation", "upward_linear_trend"),
        ("accelerating_growth", "low_freq_seasonality"),
    ]
    joint_vecs = []
    joint_meta = []
    for c1, c2 in pair_specs:
        l1 = by_concept.get(c1, [])
        l2 = by_concept.get(c2, [])
        for k in range(min(2, len(l1), len(l2))):
            i1, i2 = l1[k], l2[k]
            v_joint = F.normalize(W_test[i1] + W_test[i2], dim=-1)
            joint_vecs.append(v_joint)
            joint_meta.append({
                "fid_a": test_profs[i1]["fid"],
                "fid_b": test_profs[i2]["fid"],
                "concept_a": c1,
                "concept_b": c2,
            })

    # 2) Direction Sign Reversal (-w_a) on all directional single-concept test features
    opposite_map = {
        "upward_linear_trend": "downward_linear_trend",
        "downward_linear_trend": "upward_linear_trend",
        "upward_level_shift": "downward_level_shift",
        "downward_level_shift": "upward_level_shift",
        "positive_spike_anomaly": "negative_dip_anomaly",
        "negative_dip_anomaly": "positive_spike_anomaly",
    }
    rev_vecs = []
    rev_meta = []
    for i, p in enumerate(test_profs):
        if p["bucket"] == "single" and p["primary_tag"] in opposite_map:
            rev_vecs.append(-W_test[i])
            rev_meta.append({
                "fid": p["fid"],
                "original_concept": p["primary_tag"],
                "expected_opposite": opposite_map[p["primary_tag"]],
            })

    tensors = {}
    meta = {}
    if joint_vecs:
        tensors["joint_composition"] = torch.stack(joint_vecs)
        meta["joint_composition"] = joint_meta
    if rev_vecs:
        tensors["sign_reversal"] = torch.stack(rev_vecs)
        meta["sign_reversal"] = rev_meta
    return tensors, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=["chronos", "protein"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    domain = args.domain
    with open(f"results/{domain}/feature_profiles.json") as f:
        data = json.load(f)
    vecs = torch.load(f"results/{domain}/feature_vectors.pt", map_location="cpu", weights_only=False)

    train_profs = data["profiles"]["train"]
    test_profs = data["profiles"]["test"]
    train_targets = [p["gt_description"] for p in train_profs]
    test_fids = [int(p["fid"]) for p in test_profs]

    W_tr = F.normalize(vecs["W_dec_train"].float(), dim=-1)
    W_te = F.normalize(vecs["W_dec_test"].float(), dim=-1)
    H_tr = F.normalize(vecs["h_bar_train"].float(), dim=-1)
    H_te = F.normalize(vecs["h_bar_test"].float(), dim=-1)

    WH_tr = F.normalize(torch.cat([W_tr, H_tr], dim=-1), dim=-1)
    WH_te = F.normalize(torch.cat([W_te, H_te], dim=-1), dim=-1)

    int_tensors, int_meta = (
        build_chronos_interventions(test_profs, W_te) if domain == "chronos" else (None, {})
    )

    res_dec = train_and_eval_variant(
        domain=domain,
        variant_name="D2_Latent_DecoderOnly",
        V_train=W_tr,
        V_test=W_te,
        train_targets=train_targets,
        test_fids=test_fids,
        epochs=args.epochs,
        intervention_vectors=int_tensors,
    )

    res_both = train_and_eval_variant(
        domain=domain,
        variant_name="D2_Latent_DecoderPlusAct",
        V_train=WH_tr,
        V_test=WH_te,
        train_targets=train_targets,
        test_fids=test_fids,
        epochs=args.epochs,
        intervention_vectors=None,
    )

    out_path = f"results/{domain}/verbalizations_latent.json"
    with open(out_path, "w") as f_out:
        json.dump(
            {
                "domain": domain,
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "D2_Latent_DecoderOnly": res_dec,
                "D2_Latent_DecoderPlusAct": res_both,
                "intervention_meta": int_meta,
            },
            f_out,
            indent=2,
        )
    print(f"\n=== Stage B2 ({domain}) saved to {out_path} ===")


if __name__ == "__main__":
    main()
