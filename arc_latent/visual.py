"""Minimal amortized VARC-inspired variant, not the official VARC architecture."""
import torch
from torch import nn


def stack(dim, layers):
    return nn.TransformerEncoder(nn.TransformerEncoderLayer(
        dim, 4, dim*4, dropout=0., activation="gelu", batch_first=True,
        norm_first=True), layers, enable_nested_tensor=False)


class VisualPatternModel(nn.Module):
    def __init__(self, side=6, dim=128, layers=2):
        super().__init__()
        self.config = dict(side=side, dim=dim, layers=layers)
        self.side = side
        self.color = nn.Embedding(11, dim)
        self.row = nn.Embedding(side, dim//2)
        self.col = nn.Embedding(side, dim//2)
        self.pair = nn.Linear(dim*2, dim)
        self.task = nn.Parameter(torch.randn(1, 1, dim)*.02)
        self.encoder = stack(dim, layers)
        self.latent_norm = nn.LayerNorm(dim)
        self.decoder = stack(dim, layers)
        self.head = nn.Linear(dim, 11)  # padding is predicted, permitting shape changes

    def position(self):
        r = self.row.weight[:, None].expand(-1, self.side, -1)
        c = self.col.weight[None].expand(self.side, -1, -1)
        return torch.cat([r, c], -1).flatten(0, 1)[None]

    def encode(self, xs, ys):
        b, k, h, w = xs.shape
        pair = self.pair(torch.cat([self.color(xs), self.color(ys)], -1))
        pair = pair.reshape(b*k, h*w, -1) + self.position()
        token = self.task.expand(b*k, -1, -1)
        # Do not mask PAD: input/output shape is part of the transformation evidence.
        sequence = torch.cat([token, pair], 1)
        # RE-ARC can add many demonstrations. Chunk only in eval mode; aggregate
        # raw pair states before the single task LayerNorm (not normalized chunks).
        if not self.training and len(sequence) > 8:
            states = torch.cat([self.encoder(chunk)[:, 0] for chunk in sequence.split(8)], 0)
        else:
            states = self.encoder(sequence)[:, 0]
        return self.latent_norm(states.reshape(b, k, -1).mean(1))

    def execute(self, x, z):
        tokens = self.color(x).flatten(1, 2) + self.position()
        states = self.decoder(torch.cat([z[:, None], tokens], 1))[:, 1:]
        return self.head(states).transpose(1, 2).reshape(-1, 11, self.side, self.side)

    def forward(self, xs, ys, x):
        z = self.encode(xs, ys)
        return self.execute(x, z)
