"""Connection Transformer: a transformer that reads connections as tokens, guided by the behaviour of the whole hour.

    connections (at most 60) -> values cut into bins -> tokens + [CLS] -> transformer ─┐
                                                                                       ├─> 16 small classifiers sharing their weights -> mean
    45 behaviour features    -> values cut into bins -> one small vector per feature ──┘
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Bins:
    """Cuts each column at its quantiles. A value becomes one number per bin: 1 for the bins below it, a fraction for its own, 0 above.

    A plain network treats 517 and 520 bytes as almost equal. With bins it can react to a precise range, as a decision tree does.
    (Piecewise linear encoding: Gorishniy et al., https://arxiv.org/abs/2203.05556)
    """

    def __init__(self, values, count):
        self.count = count
        self.edges = []
        for column in np.quantile(values, np.linspace(0, 1, count + 1), axis=0).T:
            edges = np.unique(column)
            self.edges.append(edges if len(edges) > 1 else np.array([edges[0] - 0.5, edges[0] + 0.5]))

    def __call__(self, values):
        encoded = np.zeros((*values.shape, self.count), dtype=np.float32)
        for j, edges in enumerate(self.edges):
            position = (values[:, j, None] - edges[:-1]) / np.diff(edges)
            low, high = np.zeros(len(edges) - 1), np.ones(len(edges) - 1)
            low[0], high[-1] = -1, 2  # values outside the training range
            encoded[:, j, :len(edges) - 1] = np.clip(position, low, high)
        return encoded


class Block(nn.Module):
    def __init__(self, size, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm_attention, self.norm_feedforward = nn.LayerNorm(size), nn.LayerNorm(size)
        self.query_key_value, self.output = nn.Linear(size, 3 * size), nn.Linear(size, size)
        self.feedforward = nn.Sequential(nn.Linear(size, 2 * size), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * size, size))

    def forward(self, x, real):
        batch, length, size = x.shape
        q, k, v = self.query_key_value(self.norm_attention(x)).view(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, real[:, None, None], dropout_p=self.dropout if self.training else 0.0)
        x = x + F.dropout(self.output(attended.transpose(1, 2).reshape(batch, length, size)), self.dropout, self.training)
        return x + F.dropout(self.feedforward(self.norm_feedforward(x)), self.dropout, self.training)


class SharedEnsemble(nn.Module):
    """Classifiers that share their layers; each one flips the sign of its own random half of the inputs (TabM, https://arxiv.org/abs/2410.24210)."""

    def __init__(self, input_size, hidden_size, members, dropout):
        super().__init__()
        self.signs = nn.Parameter(torch.randint(0, 2, (members, input_size)).float() * 2 - 1)
        self.shared = nn.Sequential(nn.Linear(input_size, hidden_size), nn.ReLU(), nn.Dropout(dropout),
                                    nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Dropout(dropout))
        self.weight = nn.Parameter(torch.randn(members, hidden_size) * hidden_size ** -0.5)
        self.bias = nn.Parameter(torch.zeros(members))

    def forward(self, x):
        return (self.shared(x[:, None] * self.signs) * self.weight).sum(-1) + self.bias


class ConnectionTransformer(nn.Module):
    def __init__(self, connection_size, features, feature_bins, size=48, heads=4, layers=2, feature_size=8, hidden_size=128, members=16,
                 dropout=0.1, head_dropout=0.2, hidden_connections=0.5, max_connections=60):
        super().__init__()
        self.hidden_connections = hidden_connections
        self.embed = nn.Sequential(nn.Linear(connection_size, size), nn.LayerNorm(size), nn.GELU(), nn.Linear(size, size))
        self.position = nn.Parameter(torch.randn(max_connections, size) * 0.02)
        self.cls = nn.Parameter(torch.randn(size) * 0.02)
        self.blocks = nn.ModuleList([Block(size, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(size)
        self.feature_weight = nn.Parameter(torch.randn(features, feature_bins, feature_size) * feature_bins ** -0.5)
        self.feature_bias = nn.Parameter(torch.zeros(features, feature_size))
        self.reconstruct = nn.Linear(size, features)
        self.classify = SharedEnsemble(size + features * feature_size, hidden_size, members, head_dropout)

    def forward(self, connections, lengths, features, mix=None):
        """Returns one logit per member, and the behaviour features guessed from the visible connections.

        mix: (share, order) blends each example with another one before the classifiers (training only).
        """
        batch, length = connections.shape[:2]
        real = torch.arange(length, device=connections.device) < lengths[:, None]
        if self.training:  # hide connections at random, never the first one
            visible = torch.rand(batch, length, device=connections.device) > self.hidden_connections
            visible[:, 0] = True
            real = real & visible
        tokens = torch.cat([self.cls.expand(batch, 1, -1), self.embed(connections) + self.position[:length]], dim=1)
        real = F.pad(real, (1, 0), value=True)
        for block in self.blocks:
            tokens = block(tokens, real)
        summary = self.norm(tokens)[:, 0]
        behaviour = F.relu(torch.einsum('bfn,fnd->bfd', features, self.feature_weight) + self.feature_bias).flatten(1)
        joined = torch.cat([summary, behaviour], dim=1)
        if mix is not None:
            share, order = mix
            joined = share * joined + (1 - share) * joined[order]
        return self.classify(joined), self.reconstruct(summary)
