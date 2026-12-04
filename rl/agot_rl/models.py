"""Placeholder policy/value networks of plausible size, for throughput benchmarks.

Not the final architecture: they only need realistic compute per decision.
"""
from __future__ import annotations

import torch
from torch import nn

REGION_FEATURES = 46
GLOBAL_FEATURES = 113


class MlpPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 512):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, act_dim)
        self.v = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor):
        h = self.body(obs)
        return self.pi(h), self.v(h).squeeze(-1)


class RegionTransformerPolicy(nn.Module):
    """Regions as tokens (+1 global token), transformer encoder, pooled heads."""

    def __init__(self, obs_dim: int, act_dim: int, d: int = 128, layers: int = 3, heads: int = 4):
        super().__init__()
        self.R = (obs_dim - GLOBAL_FEATURES) // REGION_FEATURES
        self.region_in = nn.Linear(REGION_FEATURES, d)
        self.global_in = nn.Linear(GLOBAL_FEATURES, d)
        self.pos = nn.Parameter(torch.zeros(self.R + 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, batch_first=True, dropout=0.0)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.pi = nn.Linear(d, act_dim)
        self.v = nn.Linear(d, 1)

    def forward(self, obs: torch.Tensor):
        b = obs.shape[0]
        regions = obs[:, : self.R * REGION_FEATURES].reshape(b, self.R, REGION_FEATURES)
        glob = obs[:, self.R * REGION_FEATURES:]
        tokens = torch.cat([self.global_in(glob).unsqueeze(1), self.region_in(regions)], dim=1) + self.pos
        h = self.encoder(tokens)[:, 0]
        return self.pi(h), self.v(h).squeeze(-1)


def masked_sample(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    logits = logits.masked_fill(~masks, float("-inf"))
    return torch.distributions.Categorical(logits=logits).sample()


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class AgotPolicy(nn.Module):
    """Policy/value network used for training.

    Regions (and one global token) go through a transformer encoder. Logits
    for REGION action slots come from each region's own token (so "march to X"
    is tied to region X's representation); all other slots, and the value,
    come from the global token, which attends to the whole board including the
    flagged context region.
    """

    def __init__(self, obs_dim: int, act_dim: int, region_offset: int, d: int = 128, layers: int = 3, heads: int = 4):
        super().__init__()
        self.R = (obs_dim - GLOBAL_FEATURES) // REGION_FEATURES
        self.region_offset = region_offset
        self.region_in = nn.Linear(REGION_FEATURES, d)
        self.global_in = nn.Linear(GLOBAL_FEATURES, d)
        self.pos = nn.Parameter(torch.randn(self.R + 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=4 * d, batch_first=True, dropout=0.0, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.pi_global = nn.Linear(d, act_dim)
        self.pi_region = nn.Linear(d, 1)
        self.v = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        # Small initial logits: start near-uniform over legal actions.
        nn.init.zeros_(self.pi_global.bias)
        nn.init.normal_(self.pi_global.weight, std=0.01)
        nn.init.normal_(self.pi_region.weight, std=0.01)

    def forward(self, obs: torch.Tensor):
        b = obs.shape[0]
        regions = obs[:, : self.R * REGION_FEATURES].reshape(b, self.R, REGION_FEATURES)
        glob = obs[:, self.R * REGION_FEATURES:]
        tokens = torch.cat([self.global_in(glob).unsqueeze(1), self.region_in(regions)], dim=1) + self.pos
        h = self.norm(self.encoder(tokens))
        g = h[:, 0]
        logits = self.pi_global(g)
        region_logits = self.pi_region(h[:, 1:]).squeeze(-1)
        logits = torch.cat([logits[:, : self.region_offset],
                            logits[:, self.region_offset: self.region_offset + self.R] + region_logits,
                            logits[:, self.region_offset + self.R:]], dim=1)
        return logits, self.v(g).squeeze(-1)


def masked_logits(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~masks, torch.finfo(logits.dtype).min)


# ----------------------------------------------------------------------------- v2


class BiasedBlock(nn.Module):
    """Pre-norm transformer block whose attention scores get an additive bias per head."""

    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype).unsqueeze(0))
        x = x + self.out(a.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(self.n2(x))


class AgotPolicyV2(nn.Module):
    """Policy/value network, version 2.

    Inputs: region tokens (F features each) and one global token (G features).
    Attention gets a learned bias per (layer, head, border type) from the map's
    border table, so neighbouring regions are the natural place to look; the
    global token has no borders and attends to everything evenly.

    Outputs: every slot except REGION is scored from [global token ; context
    token], where the context token is the region the current step is about
    (the region being ordered, the march origin, the contested region), or a
    learned "no context" vector. REGION slots add each region's own score.
    """

    def __init__(self, obs_dim: int, act_dim: int, region_offset: int, F: int, G: int, context_feature: int,
                 borders: list[list[int]], n_border_types: int, d: int = 128, layers: int = 3, heads: int = 4,
                 local_heads: int = 2, local_bias: float = 2.0):
        super().__init__()
        self.F, self.G, self.ctx = F, G, context_feature
        self.R = (obs_dim - G) // F
        self.region_offset = region_offset
        self.region_in = nn.Linear(F, d)
        self.global_in = nn.Linear(G, d)
        self.pos = nn.Parameter(torch.randn(self.R + 1, d) * 0.02)
        self.blocks = nn.ModuleList([BiasedBlock(d, heads, 4 * d) for _ in range(layers)])
        # Border type per token pair; token 0 (global) has type 0 ("none") with everyone.
        t = torch.zeros(self.R + 1, self.R + 1, dtype=torch.long)
        t[1:, 1:] = torch.tensor(borders, dtype=torch.long)
        self.register_buffer("border_type", t, persistent=False)
        # Bias table [layer, head, type]: half the heads start local (neighbours +local_bias,
        # self +local_bias/2), the rest neutral; training adjusts all of them.
        init = torch.zeros(layers, heads, n_border_types)
        init[:, :local_heads, 2:] = local_bias
        init[:, :local_heads, 1] = local_bias / 2
        self.border_bias = nn.Parameter(init)
        self.norm = nn.LayerNorm(d)
        self.no_context = nn.Parameter(torch.zeros(d))
        self.pi = nn.Linear(2 * d, act_dim)
        self.pi_region = nn.Linear(d, 1)
        self.v = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.pi.bias)
        nn.init.normal_(self.pi.weight, std=0.01)
        nn.init.normal_(self.pi_region.weight, std=0.01)

    def forward(self, obs: torch.Tensor):
        b = obs.shape[0]
        regions = obs[:, : self.R * self.F].reshape(b, self.R, self.F)
        glob = obs[:, self.R * self.F:]
        x = torch.cat([self.global_in(glob).unsqueeze(1), self.region_in(regions)], dim=1) + self.pos
        for i, block in enumerate(self.blocks):
            x = block(x, self.border_bias[i][:, self.border_type])  # [heads, N, N]
        h = self.norm(x)
        g, hr = h[:, 0], h[:, 1:]
        flag = regions[:, :, self.ctx]
        has_ctx = flag.max(dim=1).values > 0.5
        idx = flag.argmax(dim=1)
        ctx = hr[torch.arange(b, device=obs.device), idx]
        ctx = torch.where(has_ctx.unsqueeze(1), ctx, self.no_context.to(ctx.dtype).expand_as(ctx))
        logits = self.pi(torch.cat([g, ctx], dim=1))
        region_logits = self.pi_region(hr).squeeze(-1)
        o, R = self.region_offset, self.R
        logits = torch.cat([logits[:, :o], logits[:, o:o + R] + region_logits, logits[:, o + R:]], dim=1)
        return logits, self.v(g).squeeze(-1)


def arch_from_spec(spec: dict, d: int = 128, layers: int = 3) -> dict:
    """Everything needed to rebuild the network, stored in checkpoints."""
    return {"version": 2, "obs_dim": spec["obsDim"], "act_dim": spec["actDim"], "region_offset": spec["offsets"]["region"],
            "F": spec["F"], "G": spec["G"], "context_feature": spec["contextFeature"], "borders": spec["borders"],
            "n_border_types": spec["nBorderTypes"], "d": d, "layers": layers, "order_mode": spec.get("orderMode", "fixed")}


def build_policy(arch: dict) -> nn.Module:
    if arch.get("version", 1) == 1:
        return AgotPolicy(arch["obs_dim"], arch["act_dim"], arch["region_offset"], d=arch["d"], layers=arch["layers"])
    return AgotPolicyV2(arch["obs_dim"], arch["act_dim"], arch["region_offset"], arch["F"], arch["G"], arch["context_feature"],
                        arch["borders"], arch["n_border_types"], d=arch["d"], layers=arch["layers"])
