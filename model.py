"""Decoder-only GPT with explicit multi-head causal self-attention."""
import torch
from torch import nn


class Attention(nn.Module):
    def __init__(self, width, heads, context, dropout):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("future", torch.ones(context, context, dtype=torch.bool).triu(1))

    def forward(self, x):
        b, t, c = x.shape
        d = c // self.heads
        # Each head has its own query, key and value of dimension d.
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, d).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-2, -1)) / d**0.5
        scores = scores.masked_fill(self.future[:t, :t], float("-inf"))
        weights = self.drop(scores.softmax(dim=-1))
        mixed = (weights @ v).transpose(1, 2).reshape(b, t, c)
        return self.out(mixed)


class Block(nn.Module):
    def __init__(self, width, heads, context, dropout):
        super().__init__()
        self.attend = nn.Sequential(nn.LayerNorm(width), Attention(width, heads, context, dropout),
                                    nn.Dropout(dropout))
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attend(x)
        return x + self.mlp(x)


class GPT(nn.Module):
    def __init__(self, vocab, context=128, width=128, heads=4, layers=4, dropout=0.1):
        super().__init__()
        self.context = context
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.Sequential(*(Block(width, heads, context, dropout) for _ in range(layers)))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab))

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.position(positions)
        return self.readout(self.blocks(x))
