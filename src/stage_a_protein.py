"""Stage A2: ESM-2-8M + Public InterPLM Layer 4 SAE Feature Profiling,
Causal Amino-Acid Logit Steering, and Shortcut-Proof Evaluation Benchmark Construction.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_from_disk
from transformers import AutoModelForMaskedLM, AutoTokenizer

from protein_utils import (
    AA_ALPHABET,
    AA_CLASSES,
    InterPLMLoadedSAE,
    compute_seq_properties,
    extract_top_kmers,
    format_protein_raw,
    format_protein_structured,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_stratified_swissprot(
    path: str = "datasets/swissprot_clap",
    n_total: int = 5000,
    min_len: int = 64,
    max_len: int = 320,
    max_per_desc: int = 8,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Sample diverse Swiss-Prot proteins capping duplicate functional descriptions."""
    ds = load_from_disk(path)["train"]
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(ds))

    desc_counts: Counter = Counter()
    rows: List[Dict[str, str]] = []
    for idx in indices:
        row = ds[int(idx)]
        seq = row["Protein Sequence"].strip().upper()
        desc = row["Functional Description"].strip()
        if not (min_len <= len(seq) <= max_len):
            continue
        if not desc or len(desc) < 25:
            continue
        if any(c not in AA_ALPHABET for c in seq):
            continue
        desc_key = desc[:120]
        if desc_counts[desc_key] >= max_per_desc:
            continue
        desc_counts[desc_key] += 1
        rows.append({
            "uniprot_id": row["UniProt ID"],
            "sequence": seq,
            "description": desc,
        })
        if len(rows) >= n_total:
            break

    n_train = int(0.76 * len(rows))
    return rows[:n_train], rows[n_train:]


def aggregate_swissprot_reference(descriptions: List[str], top_seqs: List[str]) -> Tuple[str, float]:
    """Build a concise biological ground-truth reference description from top-activating proteins'
    Swiss-Prot annotations, plus a lexical coherence score in [0, 1].
    """
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "into", "which", "are", "may",
        "also", "can", "has", "have", "its", "their", "role", "plays", "involved", "protein",
        "proteins", "belongs", "family", "subfamily", "such", "other", "during", "through",
        "between", "within", "required", "essential", "part", "complex", "activity", "function",
    }
    tok_sets = []
    all_toks: Counter = Counter()
    for d in descriptions:
        ws = [w for w in re.findall(r"[a-zA-Z0-9\-]{3,}", d.lower()) if w not in stop]
        tok_sets.append(set(ws))
        for w in set(ws):
            all_toks[w] += 1

    # Mean pairwise Jaccard similarity across the top-5 descriptions
    jacc = []
    for i in range(len(tok_sets)):
        for j in range(i + 1, len(tok_sets)):
            u = len(tok_sets[i] | tok_sets[j])
            if u > 0:
                jacc.append(len(tok_sets[i] & tok_sets[j]) / u)
    coherence = float(np.mean(jacc)) if jacc else 0.0

    shared_terms = [w for w, c in all_toks.most_common(12) if c >= 2][:8]
    # Pick the description with highest overlap with shared terms as concise anchor
    best_d = max(descriptions, key=lambda d: sum(1 for w in shared_terms if w in d.lower()))
    # Truncate anchor cleanly to first 2 sentences (~220 chars)
    sents = re.split(r"(?<=[.!?])\s+", best_d.strip())
    anchor = " ".join(sents[:2])[:260]
    p_avg = compute_seq_properties("".join(top_seqs))
    if shared_terms:
        ref = (
            f"Shared Swiss-Prot biological terms: {', '.join(shared_terms)}. "
            f"Representative function: {anchor} "
            f"(Mean window hydropathy={p_avg['mean_hydropathy']:+.2f}, top residues: {p_avg['top_aa_str']})."
        )
    else:
        ref = (
            f"Sequence motif feature (hydropathy={p_avg['mean_hydropathy']:+.2f}, "
            f"top residues: {p_avg['top_aa_str']}). Representative protein: {anchor}"
        )
    return ref, coherence


@torch.no_grad()
def extract_esm_sae_stats(
    esm_model: nn.Module,
    esm_tok: Any,
    sae: InterPLMLoadedSAE,
    proteins: List[Dict[str, str]],
    layer_idx: int = 4,
    batch_size: int = 32,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run ESM-2 + InterPLM Layer 4 SAE over proteins.
    Returns:
      max_acts: (N, d_sae) float32
      peak_pos: (N, d_sae) int16 (0-indexed residue position of max activation)
      mean_acts: (N, d_sae) float32
    """
    N = len(proteins)
    d_sae = sae.d_sae
    max_acts = np.zeros((N, d_sae), dtype=np.float32)
    peak_pos = np.zeros((N, d_sae), dtype=np.int16)
    mean_acts = np.zeros((N, d_sae), dtype=np.float32)

    for b0 in range(0, N, batch_size):
        b1 = min(N, b0 + batch_size)
        seqs = [p["sequence"] for p in proteins[b0:b1]]
        enc = esm_tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=322).to(device)
        out = esm_model.esm(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            output_hidden_states=True,
        )
        # hidden_states[0] is embeddings; hidden_states[4] is output of layer 4 (1-indexed, matching InterPLM layer_4)
        h = out.hidden_states[layer_idx]  # (B, L_pad, 320)
        for i_in_b, seq in enumerate(seqs):
            L = len(seq)
            h_res = h[i_in_b, 1 : 1 + L, :]  # exclude BOS/EOS
            z = sae.encode(h_res, normalize_features=True)  # (L, d_sae)
            mx, idx = z.max(dim=0)
            max_acts[b0 + i_in_b] = mx.cpu().numpy()
            peak_pos[b0 + i_in_b] = idx.cpu().numpy().astype(np.int16)
            mean_acts[b0 + i_in_b] = z.mean(dim=0).cpu().numpy()
    return max_acts, peak_pos, mean_acts


@torch.no_grad()
def compute_esm_causal_logit_steering(
    esm_model: nn.Module,
    esm_tok: Any,
    sae: InterPLMLoadedSAE,
    feature_ids: List[int],
    probe_proteins: List[Dict[str, str]],
    layer_idx: int = 4,
    alpha_mult: float = 2.0,
    device: str = "cuda",
) -> Dict[int, Dict[str, Any]]:
    """Inject +alpha * w_dec[f] at ESM-2 Layer 4 across 8 diverse protein contexts and measure
    amino-acid output logit shifts (Δlogit per canonical AA and per physicochemical class).
    """
    probe_seqs = [p["sequence"][:80] for p in probe_proteins[:8]]
    enc = esm_tok(probe_seqs, return_tensors="pt", padding=True, truncation=True, max_length=82).to(device)
    n_probes = len(probe_seqs)
    aa_ids = [esm_tok.convert_tokens_to_ids(aa) for aa in AA_ALPHABET]
    aa_id_tensor = torch.tensor(aa_ids, device=device, dtype=torch.long)

    # Layer 4 output is esm.encoder.layer[3] (0-indexed!)
    target_block = esm_model.esm.encoder.layer[layer_idx - 1]
    norm_holder = []

    def _norm_hk(_m, _i, output):
        h = output[0] if isinstance(output, tuple) else output
        norm_holder.append(h[:, 1:-1, :].float().norm(dim=-1).mean().item())

    hk = target_block.register_forward_hook(_norm_hk)
    base_out = esm_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
    hk.remove()
    mean_norm = float(norm_holder[0])
    # Mask of valid residue positions (exclude BOS=0, EOS, PAD)
    valid_mask = enc["attention_mask"].clone().bool()
    valid_mask[:, 0] = False
    for i, s in enumerate(probe_seqs):
        valid_mask[i, 1 + len(s) :] = False

    base_logits = base_out.logits[:, :, aa_id_tensor].float()  # (8, L, 20)
    W_dec = sae.decoder_directions().to(device)  # (d_sae, 320)

    results: Dict[int, Dict[str, Any]] = {}
    batch_f = 32
    for b0 in range(0, len(feature_ids), batch_f):
        f_batch = feature_ids[b0 : b0 + batch_f]
        B = len(f_batch)
        in_rep = enc["input_ids"].repeat(B, 1)
        am_rep = enc["attention_mask"].repeat(B, 1)
        vm_rep = valid_mask.repeat(B, 1)
        f_vecs = W_dec[f_batch]  # (B, 320)
        steer_delta = f_vecs.unsqueeze(1).repeat(1, n_probes, 1).reshape(B * n_probes, 1, -1) * (alpha_mult * mean_norm)

        def _steer_hk(_m, _i, output):
            h = output[0] if isinstance(output, tuple) else output
            h_new = h + steer_delta.to(h.dtype)
            return (h_new,) + output[1:] if isinstance(output, tuple) else h_new

        hk = target_block.register_forward_hook(_steer_hk)
        try:
            st_out = esm_model(input_ids=in_rep, attention_mask=am_rep)
        finally:
            hk.remove()

        st_logits = st_out.logits[:, :, aa_id_tensor].float().reshape(B, n_probes, -1, 20)
        for idx_b, fid in enumerate(f_batch):
            diff = st_logits[idx_b] - base_logits  # (8, L, 20)
            # Average over valid residue positions
            diff_valid = diff[valid_mask]  # (N_res, 20)
            aa_delta = diff_valid.mean(dim=0).cpu().numpy()  # (20,)
            # Center per-feature mean offset to inspect relative amino acid preferences
            aa_rel = aa_delta - float(np.mean(aa_delta))
            order = np.argsort(aa_rel)[::-1]
            top_boosted = [(AA_ALPHABET[i], float(aa_rel[i])) for i in order[:5]]
            top_suppressed = [(AA_ALPHABET[i], float(aa_rel[i])) for i in order[-4:][::-1]]

            class_shifts = {}
            for cname, aa_set in AA_CLASSES.items():
                idxs = [AA_ALPHABET.index(a) for a in aa_set]
                class_shifts[cname] = float(np.mean(aa_rel[idxs]))
            top_classes = sorted(class_shifts.items(), key=lambda kv: kv[1], reverse=True)
            mag = float(np.mean(np.abs(aa_rel)))

            boost_str = ", ".join([f"{a}({v:+.2f})" for a, v in top_boosted])
            supp_str = ", ".join([f"{a}({v:+.2f})" for a, v in top_suppressed])
            cls_str = ", ".join([f"{c}({v:+.2f})" for c, v in top_classes[:3]])
            summary = (
                f"Causal ESM-2 Layer-4 logit shift under +α steering (mean |Δlogit|={mag:.2f}): "
                f"Most boosted amino acids: {boost_str}; Most suppressed: {supp_str}; "
                f"Top boosted physicochemical classes: {cls_str}."
            )
            results[int(fid)] = {
                "magnitude": mag,
                "aa_deltas": {AA_ALPHABET[i]: float(aa_rel[i]) for i in range(20)},
                "class_shifts": class_shifts,
                "top_boosted": [a for a, _ in top_boosted],
                "top_classes": [c for c, _ in top_classes[:3]],
                "summary": summary,
            }
    return results


@torch.no_grad()
def compute_mean_activating_states(
    esm_model: nn.Module,
    esm_tok: Any,
    sae: InterPLMLoadedSAE,
    proteins: List[Dict[str, str]],
    max_acts: np.ndarray,
    feature_ids: List[int],
    layer_idx: int = 4,
    device: str = "cuda",
) -> Dict[int, torch.Tensor]:
    """Compute activation-weighted mean ESM-2 Layer 4 hidden state h_bar for each selected feature."""
    # Gather union of top-12 protein indices across selected features to minimize forward passes
    prot_needed = set()
    feat_top_prots: Dict[int, np.ndarray] = {}
    for f in feature_ids:
        top_p = np.argsort(max_acts[:, f])[-12:]
        feat_top_prots[f] = top_p
        prot_needed.update(int(i) for i in top_p)
    prot_list = sorted(prot_needed)
    prot_to_local = {p: idx for idx, p in enumerate(prot_list)}

    # Extract Layer 4 residue hidden states for needed proteins on CPU fp16
    cached_h: List[torch.Tensor] = [None] * len(prot_list)
    for b0 in range(0, len(prot_list), 32):
        b1 = min(len(prot_list), b0 + 32)
        seqs = [proteins[prot_list[i]]["sequence"] for i in range(b0, b1)]
        enc = esm_tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=322).to(device)
        out = esm_model.esm(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            output_hidden_states=True,
        )
        h = out.hidden_states[layer_idx]
        for j, seq in enumerate(seqs):
            cached_h[b0 + j] = h[j, 1 : 1 + len(seq), :].to(dtype=torch.float16, device="cpu")

    h_bars: Dict[int, torch.Tensor] = {}
    for f in feature_ids:
        w_vec = sae.W_enc[f].to(device)
        b_val = sae.b_enc[f].to(device)
        b_dec = sae.b_dec.to(device)
        num = torch.zeros(sae.d_model, device=device)
        den = 0.0
        for p_idx in feat_top_prots[f]:
            h_res = cached_h[prot_to_local[int(p_idx)]].to(device=device, dtype=torch.float32)
            h_in = h_res
            if sae.normalize_to_sqrt_d:
                h_in = F.normalize(h_in, p=2, dim=-1) * (sae.d_model ** 0.5)
            z_f = F.relu((h_in - b_dec) @ w_vec + b_val)
            w_sum = float(z_f.sum().item())
            if w_sum > 1e-6:
                num += (h_res * z_f.unsqueeze(-1)).sum(dim=0)
                den += w_sum
        if den > 1e-6:
            h_bars[f] = F.normalize(num / den, dim=-1).cpu()
        else:
            h_bars[f] = sae.decoder_directions()[f].cpu()
    return h_bars


def main() -> None:
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("results/protein", exist_ok=True)
    print("=== Stage A2: ESM-2-8M + Public InterPLM Layer 4 SAE Profiling ===")

    # 1. Load stratified SwissProtCLAP subset
    print("[1] Sampling 5,000 diverse Swiss-Prot proteins...")
    train_prots, eval_prots = load_stratified_swissprot(n_total=5000, seed=42)
    print(f"  Proteins: train={len(train_prots)}, eval={len(eval_prots)}")

    # 2. Load ESM-2-8M and public InterPLM Layer 4 SAE
    print("[2] Loading facebook/esm2_t6_8M_UR50D and InterPLM Layer 4 SAE...")
    esm_tok = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
    esm_model = AutoModelForMaskedLM.from_pretrained("facebook/esm2_t6_8M_UR50D").to(device)
    esm_model.eval()

    ckpt = torch.load("datasets/interplm_esm2_8m_sae/layer_4/ae_normalized.pt", map_location="cpu", weights_only=False)
    sae = InterPLMLoadedSAE(ckpt).to(device)
    sae.eval()
    print(f"  Loaded InterPLM SAE: d_model={sae.d_model}, d_sae={sae.d_sae}, normalize_to_sqrt_d={sae.normalize_to_sqrt_d}")

    # 3. Extract activations on profiling & held-out eval proteins
    print("[3] Extracting InterPLM Layer 4 activations...")
    max_tr, peak_tr, mean_tr = extract_esm_sae_stats(esm_model, esm_tok, sae, train_prots, layer_idx=4, device=device)
    max_ev, peak_ev, mean_ev = extract_esm_sae_stats(esm_model, esm_tok, sae, eval_prots, layer_idx=4, device=device)

    # Filter active, selective features (fire on 8..450 train proteins and >=3 eval proteins)
    n_active_tr = (max_tr > 0.35).sum(axis=0)
    n_active_ev = (max_ev > 0.35).sum(axis=0)
    cand_fids = [
        int(f) for f in range(sae.d_sae)
        if 8 <= n_active_tr[f] <= 450 and n_active_ev[f] >= 3
    ]
    print(f"  Candidate active features: {len(cand_fids)} / {sae.d_sae}")

    # Compute Swiss-Prot biological coherence & reference descriptions for all candidates
    feat_info = {}
    for f in cand_fids:
        top5 = np.argsort(max_tr[:, f])[-5:][::-1]
        descs = [train_prots[int(i)]["description"] for i in top5]
        wins = []
        for i in top5:
            seq = train_prots[int(i)]["sequence"]
            pk = int(peak_tr[int(i), f])
            lo = max(0, pk - 15)
            hi = min(len(seq), pk + 16)
            wins.append(seq[lo:hi])
        ref, coh = aggregate_swissprot_reference(descs, wins)
        feat_info[f] = {
            "fid": f,
            "coherence": coh,
            "n_active_tr": int(n_active_tr[f]),
            "n_active_ev": int(n_active_ev[f]),
            "gt_description": ref,
        }

    # Sort candidates by biological coherence; take top 560 diverse features and split interleaved 480 train / 80 test
    # (Ensure mix of high-coherence functional features + moderate-coherence structural/motif features!)
    ranked = sorted(cand_fids, key=lambda f: feat_info[f]["coherence"], reverse=True)
    # Pool: top 420 highest-coherence + 140 mid-coherence (ranks 420..1200 strided) = 560 features
    pool = ranked[:420]
    if len(ranked) > 560:
        mid_idx = np.linspace(420, min(len(ranked) - 1, 1400), 140).astype(int)
        for idx in mid_idx:
            if ranked[idx] not in pool:
                pool.append(ranked[idx])
    pool = pool[:560]

    # Interleaved split: every 7th feature goes to test (80 test, 480 train) -> matched coherence distribution!
    test_fids = [pool[i] for i in range(3, len(pool), 7)][:80]
    test_set = set(test_fids)
    train_fids = [f for f in pool if f not in test_set][:480]
    selected_fids = train_fids + test_fids
    print(f"  Selected train_fids={len(train_fids)}, test_fids={len(test_fids)}")
    print(f"  Mean coherence: train={np.mean([feat_info[f]['coherence'] for f in train_fids]):.3f}, "
          f"test={np.mean([feat_info[f]['coherence'] for f in test_fids]):.3f}")

    # 4. Causal amino-acid logit steering for all selected features
    print(f"[4] Running causal ESM-2 Layer-4 logit steering on {len(selected_fids)} features...")
    steering_map = compute_esm_causal_logit_steering(
        esm_model, esm_tok, sae, selected_fids, eval_prots, layer_idx=4, alpha_mult=2.0, device=device
    )

    # 5. Compute mean activating hidden states h_bar
    print("[5] Computing activation-weighted mean Layer-4 states h_bar...")
    h_bars = compute_mean_activating_states(
        esm_model, esm_tok, sae, train_prots, max_tr, selected_fids, layer_idx=4, device=device
    )

    # 6. Build feature profiles, nearest neighbors, and shortcut-proof evaluation windows
    print("[6] Building protein feature profiles and shortcut-proof random-offset eval windows...")
    W_dec = sae.decoder_directions().cpu()  # (10240, 320)
    cand_W = W_dec[cand_fids]
    cand_fid_arr = np.array(cand_fids)
    tr_W = W_dec[train_fids]
    rng = np.random.default_rng(42)

    profiles: Dict[str, Any] = {"train": [], "test": []}
    for split_name, fid_list in [("train", train_fids), ("test", test_fids)]:
        for f in fid_list:
            info = feat_info[f]
            scores_tr = max_tr[:, f]
            top5_tr = np.argsort(scores_tr)[-5:][::-1]
            zero_tr = np.where(scores_tr <= 1e-4)[0]
            neg3_tr = rng.choice(zero_tr, size=min(3, len(zero_tr)), replace=False)

            top5_struct, top5_raw, top5_wins = [], [], []
            for p_idx in top5_tr:
                seq = train_prots[int(p_idx)]["sequence"]
                pk = int(peak_tr[int(p_idx), f])
                lo = max(0, pk - 15)
                hi = min(len(seq), pk + 16)
                win = seq[lo:hi]
                top5_wins.append(win)
                top5_raw.append(format_protein_raw(win))
                top5_struct.append(
                    format_protein_structured(
                        win,
                        full_len=len(seq),
                        rel_pos=pk / max(1, len(seq)),
                        peak_aa=seq[min(pk, len(seq) - 1)],
                        peak_act=float(scores_tr[int(p_idx)]),
                    )
                )
            shared_kmers = extract_top_kmers(top5_wins, k=3, top_n=5)

            neg3_struct = []
            for p_idx in neg3_tr:
                seq = train_prots[int(p_idx)]["sequence"]
                start = int(rng.integers(0, max(1, len(seq) - 31)))
                win = seq[start : start + 31]
                neg3_struct.append(format_protein_structured(win, full_len=len(seq), rel_pos=(start + 15) / len(seq)))

            # Nearest active neighbor in decoder space
            cos_all = (W_dec[f : f + 1] @ cand_W.T).squeeze(0).numpy()
            order = np.argsort(cos_all)[::-1]
            nn_fid = int(cand_fid_arr[order[1]]) if int(cand_fid_arr[order[0]]) == f else int(cand_fid_arr[order[0]])
            nn_cos = float(cos_all[order[1]] if int(cand_fid_arr[order[0]]) == f else cos_all[order[0]])

            tr_cos = (W_dec[f : f + 1] @ tr_W.T).squeeze(0).numpy()
            max_train_cos = float(np.sort(tr_cos)[-2]) if f in train_fids else float(np.max(tr_cos))

            eval_detection_random = []
            eval_detection_naive_centered = []
            eval_discrimination_pair = None

            if split_name == "test":
                scores_ev = max_ev[:, f]
                pos_ev = np.argsort(scores_ev)[-2:][::-1]
                zero_ev = np.where(scores_ev <= 1e-4)[0]
                neg_ev = rng.choice(zero_ev, size=min(2, len(zero_ev)), replace=False)

                win_len = 32
                # 1) Shortcut-proof RANDOM-OFFSET natural windows (no peak centering!)
                for lbl, idx_arr in [(1, pos_ev), (0, neg_ev)]:
                    for p_idx in idx_arr:
                        seq = eval_prots[int(p_idx)]["sequence"]
                        pk = int(peak_ev[int(p_idx), f])
                        if lbl == 1:
                            # Uniform random offset that still covers pk (so peak sits uniformly anywhere in [0, win_len-1])
                            lo_min = max(0, pk - win_len + 1)
                            lo_max = min(len(seq) - win_len, pk)
                            offset = int(rng.integers(lo_min, max(lo_min + 1, lo_max + 1)))
                            peak_rel = float((pk - offset) / win_len)
                        else:
                            offset = int(rng.integers(0, max(1, len(seq) - win_len + 1)))
                            peak_rel = float(rng.uniform(0.0, 1.0))
                        win = seq[offset : offset + win_len]
                        eval_detection_random.append({
                            "label": lbl,
                            "offset": offset,
                            "peak_rel_in_win": peak_rel,
                            "summary": format_protein_structured(
                                win, full_len=len(seq), rel_pos=(offset + win_len / 2) / len(seq)
                            ),
                            "swissprot_desc": eval_prots[int(p_idx)]["description"][:180],
                        })

                # 2) Naive PEAK-CENTERED + HIGHLIGHTED windows (strictly for Chen 2026 shortcut audit!)
                for lbl, idx_arr in [(1, pos_ev), (0, neg_ev)]:
                    for p_idx in idx_arr:
                        seq = eval_prots[int(p_idx)]["sequence"]
                        pk = int(peak_ev[int(p_idx), f])
                        if lbl == 1:
                            offset = int(np.clip(pk - win_len // 2, 0, len(seq) - win_len))
                            peak_rel = float((pk - offset) / win_len)
                            n_hi = int(max(1, round(float(scores_ev[int(p_idx)]) * 4)))
                        else:
                            offset = int(rng.integers(0, max(1, len(seq) - win_len + 1)))
                            peak_rel = float(rng.uniform(0.0, 1.0))
                            n_hi = 0
                        win = seq[offset : offset + win_len]
                        eval_detection_naive_centered.append({
                            "label": lbl,
                            "offset": offset,
                            "peak_rel_in_win": peak_rel,
                            "n_highlighted": n_hi,
                            "summary": format_protein_structured(
                                win, full_len=len(seq), rel_pos=(offset + win_len / 2) / len(seq)
                            ) + f" | Highlighted_peak_pos={peak_rel:.2f}, n_active={n_hi}",
                        })

                # 3) Nearest-Neighbor Discrimination pair on held-out eval proteins
                scores_nn = max_ev[:, nn_fid]
                ex_f_idx = int(np.argmax(scores_ev - 0.5 * scores_nn))
                ex_nn_idx = int(np.argmax(scores_nn - 0.5 * scores_ev))

                def _make_disc_win(p_idx: int, target_f: int) -> str:
                    seq = eval_prots[p_idx]["sequence"]
                    pk = int(peak_ev[p_idx, target_f])
                    lo = max(0, pk - 15)
                    hi = min(len(seq), pk + 16)
                    return format_protein_structured(
                        seq[lo:hi], full_len=len(seq), rel_pos=pk / len(seq)
                    )

                eval_discrimination_pair = {
                    "nn_fid": nn_fid,
                    "nn_cos": nn_cos,
                    "target_summary": _make_disc_win(ex_f_idx, f),
                    "neighbor_summary": _make_disc_win(ex_nn_idx, nn_fid),
                    "target_desc": eval_prots[ex_f_idx]["description"][:180],
                    "neighbor_desc": eval_prots[ex_nn_idx]["description"][:180],
                }

            profiles[split_name].append({
                "fid": f,
                "coherence": info["coherence"],
                "n_active_tr": info["n_active_tr"],
                "n_active_ev": info["n_active_ev"],
                "max_train_cos": max_train_cos,
                "nn_fid": nn_fid,
                "nn_cos": nn_cos,
                "gt_description": info["gt_description"],
                "shared_kmers": shared_kmers,
                "top5_struct": top5_struct,
                "top5_raw": top5_raw,
                "neg3_struct": neg3_struct,
                "steering": steering_map[f],
                "eval_detection_random": eval_detection_random,
                "eval_detection_naive_centered": eval_detection_naive_centered,
                "eval_discrimination_pair": eval_discrimination_pair,
            })

    torch.save({
        "layer": 4,
        "d_model": sae.d_model,
        "train_fids": train_fids,
        "test_fids": test_fids,
        "W_dec_train": torch.stack([W_dec[f] for f in train_fids]),
        "W_dec_test": torch.stack([W_dec[f] for f in test_fids]),
        "h_bar_train": torch.stack([h_bars[f] for f in train_fids]),
        "h_bar_test": torch.stack([h_bars[f] for f in test_fids]),
    }, "results/protein/feature_vectors.pt")

    with open("results/protein/feature_profiles.json", "w") as f_out:
        json.dump({
            "layer": 4,
            "n_train_proteins": len(train_prots),
            "n_eval_proteins": len(eval_prots),
            "n_candidate_active_features": len(cand_fids),
            "profiles": profiles,
        }, f_out, indent=2)

    print("=== Stage A2 (ESM-2 + InterPLM) COMPLETED successfully! ===")


if __name__ == "__main__":
    main()
