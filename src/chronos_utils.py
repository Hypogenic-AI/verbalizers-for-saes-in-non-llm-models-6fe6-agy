"""Chronos-T5 MeanScaleUniformBins tokenizer, TopK SAE module, and encoder hook utilities."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChronosMeanScaleTokenizer:
    """Exact implementation of Chronos-T5 MeanScaleUniformBins quantization."""

    def __init__(
        self,
        n_tokens: int = 4096,
        n_special_tokens: int = 2,
        low_limit: float = -15.0,
        high_limit: float = 15.0,
        pad_token_id: int = 0,
        eos_token_id: int = 1,
    ):
        self.n_tokens = n_tokens
        self.n_special_tokens = n_special_tokens
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        n_bins = n_tokens - n_special_tokens
        # Bin centers uniformly spaced in [low_limit, high_limit]
        self.centers = torch.linspace(low_limit, high_limit, n_bins)
        # Bin boundaries are midpoints between adjacent centers
        self.boundaries = 0.5 * (self.centers[:-1] + self.centers[1:])

    def encode(self, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize (B, L) float tensor -> (input_ids (B, L+1), attention_mask (B, L+1), scale (B, 1))."""
        device = context.device
        scale = torch.mean(torch.abs(context), dim=-1, keepdim=True)
        scale = torch.where(scale > 1e-6, scale, torch.ones_like(scale))
        scaled = context / scale
        boundaries = self.boundaries.to(device=device, dtype=scaled.dtype)
        token_ids = torch.bucketize(scaled, boundaries) + self.n_special_tokens
        token_ids = torch.clamp(token_ids, self.n_special_tokens, self.n_tokens - 1)
        eos = torch.full((context.shape[0], 1), self.eos_token_id, dtype=torch.long, device=device)
        input_ids = torch.cat([token_ids.long(), eos], dim=-1)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        return input_ids, attention_mask, scale

    def decode(self, token_ids: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Map generated token IDs (B, H) back to original scale float values."""
        device = token_ids.device
        centers = self.centers.to(device=device, dtype=scale.dtype)
        bin_idx = torch.clamp(token_ids - self.n_special_tokens, 0, len(centers) - 1)
        vals = centers[bin_idx]
        return vals * scale


class TopKSAE(nn.Module):
    """TopK Sparse Autoencoder (Gao et al., 2024 / Mishra, 2026 Dissecting Chronos).

    x_hat = (TopK(ReLU((x - b_dec) @ W_enc + b_enc), k)) @ W_dec + b_dec
    Decoder rows (d_sae, d_model) are kept unit-normalized during training.
    """

    def __init__(self, d_model: int, d_sae: int, k: int = 32):
        super().__init__()
        self.d_model = d_model
        self.d_sae = d_sae
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        self.W_enc = nn.Parameter(torch.empty(d_model, d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(torch.empty(d_sae, d_model))
        nn.init.kaiming_uniform_(self.W_dec, a=np.sqrt(5))
        self.normalize_decoder_()
        with torch.no_grad():
            self.W_enc.copy_(self.W_dec.T)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        norms = self.W_dec.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        self.W_dec.div_(norms)

    def encode_pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.encode_pre_acts(x)
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec

    def forward(
        self,
        x: torch.Tensor,
        dead_mask: Optional[torch.Tensor] = None,
        k_aux: int = 128,
        aux_coeff: float = 1.0 / 32.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        pre = self.encode_pre_acts(x)
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        x_hat = self.decode(z)

        recon_loss = F.mse_loss(x_hat, x)
        aux_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        if dead_mask is not None and dead_mask.any():
            residual = (x - x_hat).detach()
            dead_pre = pre * dead_mask.to(pre.dtype)
            k_a = min(k_aux, int(dead_mask.sum().item()))
            if k_a > 0:
                a_vals, a_idx = torch.topk(dead_pre, k=k_a, dim=-1)
                z_aux = torch.zeros_like(pre)
                z_aux.scatter_(-1, a_idx, a_vals)
                res_hat = z_aux @ self.W_dec
                aux_loss = F.mse_loss(res_hat, residual)

        loss = recon_loss + aux_coeff * aux_loss
        return x_hat, z, {"loss": loss, "recon_loss": recon_loss, "aux_loss": aux_loss}
