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

    def forward(self, x):
        batch_size, seq_len, d_model = x.shape

        logits = self.gate(x)  # (batch, seq_len, num_experts)
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(logits) * self.noise_std
            logits = logits + noise

        router_probs = F.softmax(logits, dim=-1)  # (batch, seq_len, num_experts)

        gate_scores, expert_indices = router_probs.max(dim=-1)  # (batch, seq_len)

        total_tokens = batch_size * seq_len
        f = torch.zeros(self.num_experts, device=x.device)
        for i in range(self.num_experts):
            f[i] = (expert_indices == i).float().sum() / total_tokens
        P = router_probs.mean(dim=[0, 1])
        aux_loss = self.num_experts * (f * P).sum()

        x_flat = x.reshape(-1, d_model)
        expert_indices_flat = expert_indices.reshape(-1)
        gate_scores_flat = gate_scores.reshape(-1)

        output = torch.zeros_like(x_flat)
        for i in range(self.num_experts):
            mask = (expert_indices_flat == i)
            if mask.any():
                expert_output = self.experts[i](x_flat[mask])
                output[mask] = expert_output * gate_scores_flat[mask].unsqueeze(-1)

        output = output.reshape(batch_size, seq_len, d_model)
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

        src2, self.aux_loss = self.moe(src)
        src = src + self.dropout(src2)
        src = self.norm2(src)
        return src