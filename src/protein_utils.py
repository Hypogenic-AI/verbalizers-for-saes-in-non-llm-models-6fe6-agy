"""Protein domain utilities: amino-acid physicochemical descriptors, motif extraction,
and InterPLM public SAE checkpoint wrapper (zero Swiss-Prot text leakage in behavioral summaries).
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Standard 20 canonical amino acids
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

# Kyte-Doolittle hydropathy index
HYDROPATHY = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

AA_CLASSES = {
    "hydrophobic": set("AILMFVWY"),
    "positively_charged": set("KRH"),
    "negatively_charged": set("DE"),
    "polar_uncharged": set("STNQ"),
    "aromatic": set("FWY"),
    "cysteine": set("C"),
    "proline_glycine": set("PG"),
}


class InterPLMLoadedSAE(nn.Module):
    """Lightweight standalone loader for InterPLM `ae_normalized.pt` checkpoints."""

    def __init__(self, state_dict: Dict[str, torch.Tensor]):
        super().__init__()
        # Inspect standard keys from InterPLM ReLUSAE / AutoEncoder
        # Typical keys: encoder.weight, encoder.bias, decoder.weight, bias (b_dec), activation_rescale_factor
        self.register_buffer("_dummy", torch.zeros(1))
        self.state_keys = list(state_dict.keys())
        self.normalize_to_sqrt_d = bool(
            state_dict["normalize_to_sqrt_d"].item()
            if "normalize_to_sqrt_d" in state_dict
            else False
        )
        self.W_enc = nn.Parameter(state_dict["encoder.weight"].clone().float(), requires_grad=False)  # (d_sae, d_model)
        self.b_enc = nn.Parameter(state_dict["encoder.bias"].clone().float(), requires_grad=False)    # (d_sae,)
        self.W_dec = nn.Parameter(state_dict["decoder.weight"].clone().float(), requires_grad=False)  # (d_model, d_sae)
        if "bias" in state_dict:
            self.b_dec = nn.Parameter(state_dict["bias"].clone().float(), requires_grad=False)
        elif "decoder.bias" in state_dict:
            self.b_dec = nn.Parameter(state_dict["decoder.bias"].clone().float(), requires_grad=False)
        else:
            self.b_dec = nn.Parameter(torch.zeros(self.W_enc.shape[1]), requires_grad=False)
        if "activation_rescale_factor" in state_dict:
            self.register_buffer("rescale", state_dict["activation_rescale_factor"].clone().float())
        else:
            self.register_buffer("rescale", torch.ones(self.W_enc.shape[0]))
        self.d_sae, self.d_model = self.W_enc.shape

    def decoder_directions(self) -> torch.Tensor:
        """Return (d_sae, d_model) unit-normalized decoder vectors."""
        # InterPLM decoder.weight is Linear(d_sae, d_model) -> shape (d_model, d_sae)
        if self.W_dec.shape == (self.d_model, self.d_sae):
            w = self.W_dec.T
        else:
            w = self.W_dec
        return F.normalize(w, p=2, dim=-1)

    @torch.no_grad()
    def encode(self, x: torch.Tensor, normalize_features: bool = True) -> torch.Tensor:
        x_in = x.float()
        if self.normalize_to_sqrt_d:
            d = x_in.shape[-1]
            x_in = F.normalize(x_in, p=2, dim=-1) * (d ** 0.5)
        pre = F.linear(x_in - self.b_dec, self.W_enc, self.b_enc)
        f = F.relu(pre)
        if normalize_features:
            f = f / self.rescale.clamp(min=1e-8)
        return f


def compute_seq_properties(seq: str) -> Dict[str, float]:
    """Compute amino-acid composition and physicochemical summary for a protein segment."""
    clean = [c for c in seq.upper() if c in HYDROPATHY]
    n = max(1, len(clean))
    counts = Counter(clean)
    hydro = float(np.mean([HYDROPATHY[c] for c in clean])) if clean else 0.0
    pos_frac = sum(counts[c] for c in AA_CLASSES["positively_charged"]) / n
    neg_frac = sum(counts[c] for c in AA_CLASSES["negatively_charged"]) / n
    hyd_frac = sum(counts[c] for c in AA_CLASSES["hydrophobic"]) / n
    pol_frac = sum(counts[c] for c in AA_CLASSES["polar_uncharged"]) / n
    aro_frac = sum(counts[c] for c in AA_CLASSES["aromatic"]) / n
    cys_frac = counts["C"] / n
    pg_frac = (counts["P"] + counts["G"]) / n
    top_aa = [f"{aa}:{cnt/n:.0%}" for aa, cnt in counts.most_common(4)]
    return {
        "len": float(len(seq)),
        "mean_hydropathy": hydro,
        "hydrophobic_frac": hyd_frac,
        "pos_charge_frac": pos_frac,
        "neg_charge_frac": neg_frac,
        "net_charge_per_res": pos_frac - neg_frac,
        "polar_frac": pol_frac,
        "aromatic_frac": aro_frac,
        "cys_frac": cys_frac,
        "pg_frac": pg_frac,
        "top_aa_str": ", ".join(top_aa),
    }


def extract_top_kmers(seqs: List[str], k: int = 3, top_n: int = 5) -> List[str]:
    counts: Counter = Counter()
    for s in seqs:
        for i in range(max(0, len(s) - k + 1)):
            km = s[i : i + k]
            if all(c in AA_ALPHABET for c in km):
                counts[km] += 1
    return [f"{km}({cnt})" for km, cnt in counts.most_common(top_n)]


def format_protein_structured(
    seq_window: str,
    full_len: int,
    rel_pos: float,
    peak_aa: Optional[str] = None,
    peak_act: Optional[float] = None,
) -> str:
    """Format a protein window into structured physicochemical + residue motif descriptors."""
    p = compute_seq_properties(seq_window)
    region = "N-terminal" if rel_pos < 0.2 else ("C-terminal" if rel_pos > 0.8 else "internal")
    kmers = extract_top_kmers([seq_window], k=3, top_n=3)
    parts = [
        f"Pos: {region} ({rel_pos:.2f} of {full_len}aa)",
        f"Window({len(seq_window)}aa): {seq_window}",
        f"Hydropathy={p['mean_hydropathy']:+.2f} (hydrophobic={p['hydrophobic_frac']:.0%}, polar={p['polar_frac']:.0%}, aromatic={p['aromatic_frac']:.0%})",
        f"Charge: pos(K/R/H)={p['pos_charge_frac']:.0%}, neg(D/E)={p['neg_charge_frac']:.0%}, net={p['net_charge_per_res']:+.2f}",
        f"Special: Cys={p['cys_frac']:.0%}, Pro/Gly={p['pg_frac']:.0%}",
        f"Top residues: {p['top_aa_str']} | 3-mers: {', '.join(kmers) if kmers else 'none'}",
    ]
    if peak_aa is not None and peak_act is not None:
        parts.append(f"Peak activating residue: {peak_aa} (act={peak_act:.2f})")
    return " | ".join(parts)


def format_protein_raw(seq_window: str) -> str:
    """Raw baseline representation: plain amino-acid string without structural annotations."""
    return seq_window
