"""A5-SA entity-attention feature extractor, wired into SB3 via
BaseFeaturesExtractor so it plugs directly into PPO("MultiInputPolicy", ...).

    ownship/goal vector (9) + sector scalars (5)
                    |
                    v
            ownship encoder (MLP -> 128) ---- query ----.
                                                          |
    traffic entities  (10 x 12) -> shared MLP -> masked multi-head attention
    obstacle entities (5  x 8)  -> shared MLP -> masked multi-head attention
    sector points     (12 x 4)  -> shared MLP -> multi-head attention (no mask -- always 12 real points)
                                                          |
                                                          v
                                              fusion MLP (256 -> 256)
                                                          |
                                        SB3's own actor/critic heads (MultiInputPolicy default)

4 attention heads, LayerNorm, SiLU. Absent entities get key_padding_mask=True
(PyTorch MultiheadAttention convention: True = ignore) so they contribute
exactly zero to the pooled output regardless of their (irrelevant,
zero-padded) feature values -- the mask makes padding safe, not the values.
Permutation invariance follows from pooling being a single-query weighted
sum over entity tokens (commutative in the entity axis); verified by
tests/test_entity_attention.py, not just asserted.
"""

import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

OWN_FIELDS = [
    "goal_distance", "goal_cos_bearing", "goal_sin_bearing", "airspeed",
    "prev_heading_action", "prev_speed_action", "progress_rate",
    "sector_signed_clearance", "time_fraction_remaining",
    "traffic_total_count", "traffic_warning_count", "traffic_min_dcpa", "traffic_min_time_to_pz",
]
SECTOR_SCALAR_FIELDS = [
    "sector_inside", "sector_nearest_edge_distance",
    "sector_nearest_edge_cos_bearing", "sector_nearest_edge_sin_bearing",
    "sector_predicted_exit_clearance",
]
TRAFFIC_FIELDS = [
    "traffic_x", "traffic_y", "traffic_vx", "traffic_vy", "traffic_range",
    "traffic_closing_speed", "traffic_cos_track", "traffic_sin_track",
    "traffic_tcpa", "traffic_dcpa", "traffic_time_to_pz_entry", "traffic_cone_margin",
]
OBSTACLE_FIELDS = [
    "obstacle_x", "obstacle_y", "obstacle_range", "obstacle_radius",
    "obstacle_boundary_clearance", "obstacle_cos_bearing", "obstacle_sin_bearing",
    "obstacle_predicted_clearance",
]
SECTOR_POINT_FIELDS = ["sector_x", "sector_y", "sector_cos_bearing", "sector_sin_bearing"]


def _mlp(in_dim, out_dim):
    return nn.Sequential(
        nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.SiLU(),
        nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim), nn.SiLU(),
    )


def _safe_key_padding_mask(mask):
    """mask: (B, N) with 1=real, 0=pad. Returns the PyTorch convention
    (True=ignore), with a guard: if every entity in a batch row is padded,
    unmask the first slot instead -- otherwise MultiheadAttention's softmax
    over an all -inf row produces NaN. That guard only matters for
    curriculum stages with 0 real entities; the padded slot still
    contributes near-zero weight since its key is generic zero-input.
    """
    key_padding_mask = mask < 0.5
    all_masked = key_padding_mask.all(dim=1)
    if all_masked.any():
        key_padding_mask = key_padding_mask.clone()
        key_padding_mask[all_masked, 0] = False
    return key_padding_mask


class _AttentionPool(nn.Module):
    """Shared per-entity token encoder + single-query masked multi-head
    attention pooling down to one vector."""

    def __init__(self, in_fields, own_dim, out_dim, n_heads):
        super().__init__()
        self.token_encoder = nn.Sequential(
            nn.Linear(len(in_fields), out_dim), nn.LayerNorm(out_dim), nn.SiLU(),
        )
        self.query_proj = nn.Linear(own_dim, out_dim)
        self.attn = nn.MultiheadAttention(out_dim, n_heads, batch_first=True)

    def forward(self, tokens, own_emb, mask=None):
        # tokens: (B, N, F), own_emb: (B, own_dim), mask: (B, N) or None
        emb = self.token_encoder(tokens)
        q = self.query_proj(own_emb).unsqueeze(1)  # (B, 1, out_dim)
        if mask is not None:
            key_padding_mask = _safe_key_padding_mask(mask)
            all_masked = (mask < 0.5).all(dim=1)
        else:
            key_padding_mask = None
            all_masked = None
        pooled, attn_weights = self.attn(q, emb, emb, key_padding_mask=key_padding_mask)
        pooled = pooled.squeeze(1)
        attn_weights = attn_weights.squeeze(1)
        if all_masked is not None and all_masked.any():
            pooled = pooled.masked_fill(all_masked.unsqueeze(1), 0.0)
            attn_weights = attn_weights.masked_fill(all_masked.unsqueeze(1), 0.0)
        return pooled, attn_weights  # (B, out_dim), (B, N)


class EntityAttentionExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, own_dim=128, traffic_dim=128,
                 obstacle_dim=64, sector_dim=64, fused_dim=256, n_heads=4):
        super().__init__(observation_space, features_dim=fused_dim)

        own_input_dim = len(OWN_FIELDS) + len(SECTOR_SCALAR_FIELDS)
        self.own_encoder = _mlp(own_input_dim, own_dim)

        self.traffic_pool = _AttentionPool(TRAFFIC_FIELDS, own_dim, traffic_dim, n_heads)
        self.obstacle_pool = _AttentionPool(OBSTACLE_FIELDS, own_dim, obstacle_dim, n_heads)
        self.sector_pool = _AttentionPool(SECTOR_POINT_FIELDS, own_dim, sector_dim, n_heads)

        fusion_in = own_dim + traffic_dim + obstacle_dim + sector_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, fused_dim), nn.LayerNorm(fused_dim), nn.SiLU(),
            nn.Linear(fused_dim, fused_dim), nn.LayerNorm(fused_dim), nn.SiLU(),
        )
        self._last_attn_weights = {}

    def forward(self, obs):
        own_in = torch.cat([obs[f] for f in OWN_FIELDS] + [obs[f] for f in SECTOR_SCALAR_FIELDS], dim=-1)
        own_emb = self.own_encoder(own_in)

        traffic_tokens = torch.stack([obs[f] for f in TRAFFIC_FIELDS], dim=-1)
        traffic_pooled, traffic_attn = self.traffic_pool(traffic_tokens, own_emb, obs["traffic_mask"])

        obstacle_tokens = torch.stack([obs[f] for f in OBSTACLE_FIELDS], dim=-1)
        obstacle_pooled, obstacle_attn = self.obstacle_pool(obstacle_tokens, own_emb, obs["obstacle_mask"])

        sector_tokens = torch.stack([obs[f] for f in SECTOR_POINT_FIELDS], dim=-1)
        sector_pooled, sector_attn = self.sector_pool(sector_tokens, own_emb, mask=None)

        self._last_attn_weights = {
            "traffic": traffic_attn.detach(), "obstacle": obstacle_attn.detach(),
            "sector": sector_attn.detach(),
        }

        fused = torch.cat([own_emb, traffic_pooled, obstacle_pooled, sector_pooled], dim=-1)
        return self.fusion(fused)
