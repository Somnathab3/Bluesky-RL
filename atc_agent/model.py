"""Entity-attention feature extractor for the v2 Dict observation.

    own (14) + sector (5) + fan (K x 3W)  -> MLP -> context (128)   -- the query
    traffic  (N x 11) -> token MLP -> masked attention pooled by the context
    obstacle (M x 8)  -> token MLP -> masked attention pooled by the context
    concat -> fusion MLP (256) -> SB3 actor / critic heads

Permutation invariant over intruders and obstacles; padded slots are masked
out of the attention softmax so their zero features contribute nothing.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


def _mlp(i, o):
    return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.SiLU(),
                         nn.Linear(o, o), nn.LayerNorm(o), nn.SiLU())


class _Pool(nn.Module):
    def __init__(self, in_dim, ctx_dim, out_dim, n_heads):
        super().__init__()
        self.tok = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.SiLU())
        self.q = nn.Linear(ctx_dim, out_dim)
        self.attn = nn.MultiheadAttention(out_dim, n_heads, batch_first=True)

    def forward(self, tokens, ctx, mask):
        emb = self.tok(tokens)
        q = self.q(ctx).unsqueeze(1)
        pad = mask < 0.5                          # True = ignore
        empty = pad.all(dim=1, keepdim=True)
        # branch-free: un-mask slot 0 on all-padded rows (avoids an all -inf softmax row) without a
        # GPU->CPU sync, so the forward is CUDA-graph capturable
        first = torch.zeros_like(pad); first[:, 0] = True
        pad = pad & ~(empty & first)
        pooled, _ = self.attn(q, emb, emb, key_padding_mask=pad)
        pooled = pooled.squeeze(1)
        return pooled.masked_fill(empty, 0.0)


class EntityExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, ctx_dim=128, traffic_dim=128, obstacle_dim=64,
                 fused_dim=256, n_heads=4):
        super().__init__(observation_space, features_dim=fused_dim)
        sp = observation_space.spaces
        ctx_in = sp["own"].shape[0] + sp["sector"].shape[0] + int(torch.tensor(sp["fan"].shape).prod())
        self.has_rich = "mpc_fan" in sp
        if self.has_rich:
            ctx_in += int(torch.tensor(sp["mpc_fan"].shape).prod())
        self.has_path = "path" in sp
        if self.has_path:
            ctx_in += int(sp["path"].shape[0])
        self.ctx = _mlp(ctx_in, ctx_dim)
        self.traffic = _Pool(sp["traffic"].shape[1], ctx_dim, traffic_dim, n_heads)
        self.obstacle = _Pool(sp["obstacle"].shape[1], ctx_dim, obstacle_dim, n_heads)
        self.fuse = _mlp(ctx_dim + traffic_dim + obstacle_dim, fused_dim)

    def forward(self, obs):
        parts = [obs["own"], obs["sector"], obs["fan"].flatten(1)]
        if self.has_rich:
            parts.append(obs["mpc_fan"].flatten(1))
        if self.has_path:
            parts.append(obs["path"])                 # appended last: a widened checkpoint keeps its old columns
        ctx = self.ctx(torch.cat(parts, dim=1))
        t = self.traffic(obs["traffic"], ctx, obs["traffic_mask"])
        o = self.obstacle(obs["obstacle"], ctx, obs["obstacle_mask"])
        return self.fuse(torch.cat([ctx, t, o], dim=1))


def policy_kwargs(net_arch=(256, 256), n_quantiles=25, n_critics=2):
    return dict(
        features_extractor_class=EntityExtractor,
        features_extractor_kwargs={},
        share_features_extractor=False,
        net_arch=dict(pi=list(net_arch), qf=list(net_arch)),
        n_quantiles=n_quantiles,
        n_critics=n_critics,
    )
