"""
Implementazione della positional embedding per il modello T5TSandard caratterizzata da un estentione
dinamica: se la sequenza in input supera max-len, il modulo rigenera automaticamente gli embedding
posizionali fino alla lunghezza richiesta.
"""
import torch
import torch.nn as nn
import math
from config import ModelConfig

cfg = ModelConfig()
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=cfg.max_len):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.register_buffer("pe", self._build_pe(max_len, d_model), persistent=False)

    def _build_pe(self, max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(self, x):
        seq_len = x.size(1)
        device = x.device
        if seq_len > self.pe.size(1):
            new_pe = self._build_pe(seq_len, self.d_model).to(device)
            self.pe = new_pe
            self.max_len = seq_len
        return x + self.pe[:, :seq_len].to(device)