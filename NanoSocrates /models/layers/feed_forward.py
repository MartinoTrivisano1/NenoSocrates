"""
Quesrto modulo definisce la componente Feed-forward utilizzata sia nell'encoder che ne decoder della architetture
del framework NanoSocrates
"""
import torch.nn as nn
from config import ModelConfig

cfg = ModelConfig()

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=cfg.dropout):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.linear1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x