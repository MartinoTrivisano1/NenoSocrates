"""
Implmentazione del modello T5 Standard che implementa la Multi-Head attention e lo standard Postional Encoding.
Definite nei moduli singoli presenti nella cartella layer.
"""
import torch
import torch.nn as nn
from models.layers.attention import MultiHeadAttention
from models.layers.positiona_encoding import PositionalEncoding
from models.layers.feed_forward import FeedForward
from config import ModelConfig
import math

"""Questa è la classe che implementa il layer dwll' Encoder"""
cfg = ModelConfig()
class EncoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, mask=None):
        attn_out = self.attn(x, x, x, mask)
        x = x + self.drop(attn_out)
        x = self.norm1(x)
        ff_out = self.ff(x)
        x = x + self.drop(ff_out)
        x = self.norm2(x)
        return x

"""Questa è la classe che implementa il layer dwl Decoder"""
class DecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.norm3 = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, enc_out=None, src_mask=None, tgt_mask=None):
        self_attn_out = self.self_attn(x, x, x, tgt_mask)
        x = x + self.drop(self_attn_out)
        x = self.norm1(x)

        if enc_out is not None:
            cross_out = self.cross_attn(x, enc_out, enc_out, src_mask)
            x = x + self.drop(cross_out)
            x = self.norm2(x)
        else:
            cross_out = torch.zeros_like(x)
        ff_out = self.ff(x)
        x = x + self.drop(ff_out)
        x = self.norm3(x)

        return x

"Classe che implementa la struttura del T5 standard"
class T5Standard(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = PositionalEncoding(cfg.d_model, cfg.max_len)
        self.encoder_layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.n_enc)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.n_dec)])
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.output = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.output.weight = self.embedding.weight  # T5 weight tying

    def forward(self, src=None, tgt=None, src_mask=None, tgt_mask=None):
        enc_out = None

        if src is not None:
            src = self.embedding(src.long())
            src = self.pos(src)
            for layer in self.encoder_layers:
                src = layer(src, src_mask)
            enc_out = src

        if tgt is not None:
            tgt = self.embedding(tgt.long())
            tgt = self.pos(tgt)
            for layer in self.decoder_layers:
                tgt = layer(tgt, enc_out, src_mask, tgt_mask)
            tgt = self.final_norm(tgt)
            logits = self.output(tgt) / math.sqrt(self.cfg.d_model)
            return logits

        if tgt is None and enc_out is not None:
            enc_out = self.final_norm(enc_out)
            logits = self.output(enc_out) / math.sqrt(self.cfg.d_model)
            return logits

        raise ValueError("Almeno uno tra src o tgt deve essere fornito.")


