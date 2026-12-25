import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    def __init__(self, d_model, hidden_dim):
        super(Expert, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, d_model)
        )

    def forward(self, x):
        return self.net(x)


class SwitchMoELayer(nn.Module):
    def __init__(self, d_model, hidden_dim, num_experts=4, noise_std=0.1):
        super(SwitchMoELayer, self).__init__()
        self.num_experts = num_experts
        self.noise_std = noise_std

        self.experts = nn.ModuleList([
            Expert(d_model, hidden_dim) for _ in range(num_experts)
        ])
        self.gate = nn.Linear(d_model, num_experts)

    def forward(self, x, padding_mask=None):
        """Returns the output and the load-balancing loss. Padding (True in `padding_mask`) is not routed: most positions are padding,
        and counting them would balance the experts on empty flows instead of real ones."""
        if padding_mask is None:
            padding_mask = torch.zeros(x.shape[:2], device=x.device)
        real = padding_mask == 0  # nn.TransformerEncoder turns the boolean mask into floats: 0 = real, -inf = padding
        tokens = x[real]  # (number of real flows, d_model)

        logits = self.gate(tokens)
        if self.training and self.noise_std > 0:
            logits = logits + torch.randn_like(logits) * self.noise_std
        router_probs = F.softmax(logits, dim=-1)
        gate_scores, expert_indices = router_probs.max(dim=-1)

        # n * sum(f_i * P_i): f = share of flows sent to each expert, P = mean probability of each expert (Fedus et al., eq. 4)
        f = F.one_hot(expert_indices, self.num_experts).float().mean(dim=0)
        aux_loss = self.num_experts * (f * router_probs.mean(dim=0)).sum()

        routed = torch.zeros_like(tokens)
        for i, expert in enumerate(self.experts):
            mask = expert_indices == i
            if mask.any():
                routed[mask] = (expert(tokens[mask]) * gate_scores[mask].unsqueeze(-1)).to(routed.dtype)

        output = torch.zeros_like(x)
        output[real] = routed
        return output, aux_loss


class SwitchTransformer(nn.Module):
    def __init__(self, d_model, nhead, num_experts=4, hidden_dim=None,
                 dropout=0.1, noise_std=0.1, batch_first=False):
        super(SwitchTransformer, self).__init__()
        if hidden_dim is None:
            hidden_dim = 4 * d_model

        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=batch_first
        )
        self.moe = SwitchMoELayer(d_model, hidden_dim, num_experts, noise_std)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.aux_loss = 0.0

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        src2 = self.self_attn(
            src, src, src,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask
        )[0]
        src = src + self.dropout(src2)
        src = self.norm1(src)

        src2, self.aux_loss = self.moe(src, src_key_padding_mask)
        src = src + self.dropout(src2)
        src = self.norm2(src)
        return src
