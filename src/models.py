import math

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def embedding_layer(weights, freeze):
    return nn.Embedding.from_pretrained(torch.as_tensor(weights), freeze=freeze, padding_idx=0)


class RNNClassifier(nn.Module):
    def __init__(self, weights, cell="lstm", hidden=128, layers=1, dropout=0.4,
                 bidirectional=True, freeze=False):
        super().__init__()
        self.embed = embedding_layer(weights, freeze)
        self.emb_drop = nn.Dropout(0.25)
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(weights.shape[1], hidden, num_layers=layers, batch_first=True,
                       bidirectional=bidirectional, dropout=dropout if layers > 1 else 0)
        out_dim = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x, lengths):
        emb = self.emb_drop(self.embed(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (x != 0).unsqueeze(-1)
        mean_pool = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        max_pool = out.masked_fill(~mask, -1e4).max(1).values
        return self.head(torch.cat([mean_pool, max_pool], dim=1)).squeeze(1)


class CNNClassifier(nn.Module):
    def __init__(self, weights, filters=128, kernel_sizes=(3, 4, 5), dropout=0.5, freeze=False):
        super().__init__()
        self.embed = embedding_layer(weights, freeze)
        self.emb_drop = nn.Dropout(0.25)
        dim = weights.shape[1]
        self.convs = nn.ModuleList([
            nn.Sequential(nn.Conv1d(dim, filters, k, padding=k // 2),
                          nn.BatchNorm1d(filters), nn.ReLU())
            for k in kernel_sizes
        ])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(filters * len(kernel_sizes), 1))

    def forward(self, x, lengths):
        emb = self.emb_drop(self.embed(x)).transpose(1, 2)
        mask = (x != 0).unsqueeze(1)
        pooled = []
        for conv in self.convs:
            h = conv(emb)[:, :, :x.size(1)]
            pooled.append(h.masked_fill(~mask, -1e4).max(2).values)
        return self.head(torch.cat(pooled, dim=1)).squeeze(1)


class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_len=512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class TransformerClassifier(nn.Module):
    def __init__(self, weights, d_model=128, heads=4, layers=2, ff=256, dropout=0.2, freeze=False):
        super().__init__()
        self.embed = embedding_layer(weights, freeze)
        self.proj = nn.Linear(weights.shape[1], d_model)
        self.pos = PositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x, lengths):
        pad = x == 0
        h = self.drop(self.pos(self.proj(self.embed(x))))
        h = self.norm(self.encoder(h, src_key_padding_mask=pad))
        keep = (~pad).unsqueeze(-1)
        pooled = (h * keep).sum(1) / keep.sum(1).clamp(min=1)
        return self.head(pooled).squeeze(1)


def build_model(name, weights, **kw):
    if name in ("lstm", "gru"):
        return RNNClassifier(weights, cell=name, **kw)
    if name == "cnn":
        return CNNClassifier(weights, **kw)
    if name == "transformer":
        return TransformerClassifier(weights, **kw)
    raise ValueError(name)
