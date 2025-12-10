"""
Questa classe implementa il meccansimo MUlti-Head attention (MHA) utilizzata all'interno dei modello
T5Standard del framework NanoSocrates
"""
import torch
import torch.nn as nn
import math
from config import ModelConfig

cfg = ModelConfig()
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=cfg.dropout):
        super().__init__()
        assert d_model % n_heads == 0, "d_model deve essere divisibile per n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        B, T_q, D = query.size()
        B, T_k, _ = key.size()

        Q = self.q_proj(query)
        K = self.k_proj(key)
        V = self.v_proj(value)

        Q = Q.view(B, T_q, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)


        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)
            mask = mask.to(dtype=torch.bool, device=scores.device)
            scores = scores.masked_fill(~mask, float('-inf'))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, T_q, D)
        out = self.out_proj(out)

        return out