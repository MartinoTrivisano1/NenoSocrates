"""
Questo script implementa il meccanismo di Rotary Position Embedding(RoPE), un metodo alternativo el calssico
Positional Encoding.
Questa è utilizzata all'interno della struttura del T5MLARoPE
"""
import torch
import torch.nn as nn
from config import ModelConfig
import math

cfg = ModelConfig()

class RotaryPositionEmbedding(nn.Module):
    def __init__(self, dim: int, base: int = 10000):
        super().__init__()
        assert dim % 2 == 0, "Il numero di dimensioni per RoPE deve essere pari"
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor):
        T = x.size(-2)
        device, dtype = x.device, x.dtype
        t = torch.arange(T, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()[None, None, :, :].to(dtype=dtype)
        sin = emb.sin()[None, None, :, :].to(dtype=dtype)
        return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    cos = cos[..., :x1.size(-1)]
    sin = sin[..., :x1.size(-1)]
    x_rot = torch.cat([
        x1 * cos - x2 * sin,
        x1 * sin + x2 * cos
    ], dim=-1)
    return x_rot