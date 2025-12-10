"""
Questo modulo implementa un'estensione del meccanismo di Multi-Head
Attention classico, introducendo space latent che viene implementanto all'interno
della struttura T5MLARoPE
"""
import torch
import torch.nn as nn
import math
from models.layers.rope import RotaryPositionEmbedding, apply_rope
from config import ModelConfig

cfg = ModelConfig()

class MultiHeadLatentAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=cfg.dropout, n_latents=cfg.n_latents, use_rope=True):
        super().__init__()
        assert d_model % n_heads == 0, "d_model deve essere divisibile per n_heads"

        self.use_rope = use_rope
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_latents = n_latents

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        self.latents = nn.Parameter(torch.randn(1, n_latents, d_model))

        if self.use_rope:
            assert self.d_head % 2 == 0, "RoPE richiede d_head pari"
            self.rope = RotaryPositionEmbedding(self.d_head)

    def split_heads(self, x):
        B, T, C = x.shape
        return x.view(B, T, self.n_heads, self.d_head).permute(0, 2, 1, 3)

    def merge_heads(self, x):
        B, H, T, D = x.shape
        return x.permute(0, 2, 1, 3).contiguous().view(B, T, H * D)

    def _rope_for_len(self, T, device, dtype):
        dummy = torch.zeros(1, T, self.d_head, device=device, dtype=dtype)
        return self.rope(dummy)

    def _normalize_mask_and_append_latents(self, mask, B, H, Tq, Tk_before, device):
        Tk_total = Tk_before + self.n_latents
        if mask is None:
            return torch.ones((B, H, Tq, Tk_total), dtype=torch.bool, device=device)
        mask = mask.to(device=device, dtype=torch.bool)

        if mask.dim() == 2:
            mask = mask[:Tq, :Tk_before].unsqueeze(0).unsqueeze(0)
        elif mask.dim() == 3:
            mask = mask[:, :Tq, :Tk_before].unsqueeze(1)
        elif mask.dim() == 4:
            mask = mask[:, :, :(1 if mask.size(2) == 1 else Tq), :Tk_before]
        else:
            raise ValueError(f"Mask con rank non supportato: {mask.size()}")

        if mask.size(1) != H:
            mask = mask.expand(B, H, mask.size(2), mask.size(3))

        latent_mask = torch.ones((B, H, mask.size(2), self.n_latents),
                                 dtype=torch.bool, device=device)
        mask = torch.cat([mask, latent_mask], dim=-1)
        mask = mask[:, :, :Tq, :Tk_total]
        return mask

    def forward(self, q, k, v, mask=None):
        if isinstance(q, tuple): q = q[0]
        if isinstance(k, tuple): k = k[0]
        if isinstance(v, tuple): v = v[0]

        if q.dim() == 2: q = q.unsqueeze(0)
        if k.dim() == 2: k = k.unsqueeze(0)
        if v.dim() == 2: v = v.unsqueeze(0)

        B, Tq, _ = q.shape
        _, Tk, _ = k.shape

        Q = self.split_heads(self.W_q(q))
        K = self.split_heads(self.W_k(k))
        V = self.split_heads(self.W_v(v))

        if self.use_rope:
            cos_q, sin_q = self._rope_for_len(Tq, q.device, Q.dtype)
            cos_k, sin_k = self._rope_for_len(Tk, k.device, K.dtype)
            Q = apply_rope(Q, cos_q, sin_q)
            K = apply_rope(K, cos_k, sin_k)

        lat = self.latents.repeat(B, 1, 1)
        K_lat = self.split_heads(lat)
        V_lat = self.split_heads(lat)
        K = torch.cat([K, K_lat], dim=2)
        V = torch.cat([V, V_lat], dim=2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = self._normalize_mask_and_append_latents(mask, B, self.n_heads, Tq, Tk, q.device)
        scores = scores.masked_fill(~mask, float('-inf'))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V)
        out = self.merge_heads(out)
        out = self.out(out)
        return out