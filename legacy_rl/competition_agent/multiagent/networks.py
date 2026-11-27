"""Shared decentralized actors and permutation-equivariant centralized critics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sb3_contrib import TQC
from stable_baselines3 import PPO
from torch.distributions import Normal

from competition_agent.models.entity_attention import EntityAttentionExtractor

# sb3_contrib.tqc.policies.LOG_STD_MIN/MAX -- duplicated here rather than
# imported since they are module-level constants, not part of the public API.
TQC_LOG_STD_MIN = -20.0
TQC_LOG_STD_MAX = 2.0
TQC_TANH_EPSILON = 1e-6


class SharedPPOActor(nn.Module):
    """PPO C2-compatible Gaussian actor operating on local observations only."""

    def __init__(self, observation_space):
        super().__init__()
        self.features_extractor = EntityAttentionExtractor(observation_space)
        self.policy_net = nn.Sequential(
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
        )
        self.action_net = nn.Linear(256, 2)
        self.log_std = nn.Parameter(torch.zeros(2))

    def mean(self, local_obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.action_net(self.policy_net(self.features_extractor(local_obs)))

    def distribution(self, local_obs: dict[str, torch.Tensor]) -> Normal:
        mean = self.mean(local_obs)
        return Normal(mean, self.log_std.exp().expand_as(mean))

    def act(
        self, local_obs: dict[str, torch.Tensor], deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        distribution = self.distribution(local_obs)
        actions = distribution.mean if deterministic else distribution.sample()
        log_prob = distribution.log_prob(actions).sum(dim=-1)
        return actions, log_prob

    def evaluate_actions(
        self, local_obs: dict[str, torch.Tensor], actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        distribution = self.distribution(local_obs)
        return (
            distribution.log_prob(actions).sum(dim=-1),
            distribution.entropy().sum(dim=-1),
        )

    def load_ppo_c2(self, checkpoint: str | Path, device: str = "cpu") -> dict:
        """Copy every compatible actor tensor from a frozen PPO checkpoint."""
        source = PPO.load(str(checkpoint), device=device).policy
        source_extractor = source.pi_features_extractor
        copied = {
            "features_extractor": self.features_extractor.load_state_dict(
                source_extractor.state_dict(), strict=True
            ),
            "policy_net": self.policy_net.load_state_dict(
                source.mlp_extractor.policy_net.state_dict(), strict=True
            ),
            "action_net": self.action_net.load_state_dict(
                source.action_net.state_dict(), strict=True
            ),
        }
        with torch.no_grad():
            self.log_std.copy_(source.log_std)
        return {
            "checkpoint": str(checkpoint),
            "copied_groups": list(copied),
            "tensor_count": len(self.state_dict()),
            "exact": all(not item.missing_keys and not item.unexpected_keys for item in copied.values()),
        }


class SharedTQCActor(nn.Module):
    """TQC/SAC-style tanh-squashed Gaussian actor operating on local observations only.

    Mirrors ``sb3_contrib.tqc.policies.Actor`` exactly (same ``latent_pi``/``mu``/
    ``log_std`` submodule shapes and the same squashed-Gaussian log-prob
    correction) so ``load_tqc_c2`` can copy every compatible tensor with no
    reinterpretation, and so a warm-started actor reproduces the source
    single-agent TQC policy's outputs before any multi-agent training.
    """

    def __init__(self, observation_space, net_arch: tuple[int, ...] = (256, 256)):
        super().__init__()
        self.features_extractor = EntityAttentionExtractor(observation_space)
        layers: list[nn.Module] = []
        last_dim = self.features_extractor.features_dim
        for hidden in net_arch:
            layers += [nn.Linear(last_dim, hidden), nn.ReLU()]
            last_dim = hidden
        self.latent_pi = nn.Sequential(*layers)
        self.mu = nn.Linear(last_dim, 2)
        self.log_std = nn.Linear(last_dim, 2)

    def _dist_params(
        self, local_obs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.latent_pi(self.features_extractor(local_obs))
        mean = self.mu(latent)
        log_std = torch.clamp(self.log_std(latent), TQC_LOG_STD_MIN, TQC_LOG_STD_MAX)
        return mean, log_std

    @staticmethod
    def _atanh(x: torch.Tensor) -> torch.Tensor:
        # Numerically stable inverse tanh, matching SB3's TanhBijector.inverse.
        eps = torch.finfo(x.dtype).eps
        return 0.5 * (torch.log1p(x.clamp(-1.0 + eps, 1.0 - eps)) - torch.log1p(-x.clamp(-1.0 + eps, 1.0 - eps)))

    @staticmethod
    def _gaussian_log_prob(mean: torch.Tensor, log_std: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        std = log_std.exp()
        var = std.pow(2)
        log_prob = -0.5 * (((value - mean) ** 2) / var + 2 * log_std + np.log(2 * np.pi))
        return log_prob.sum(dim=-1)

    def _squashed_log_prob(
        self, mean: torch.Tensor, log_std: torch.Tensor, gaussian: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        log_prob = self._gaussian_log_prob(mean, log_std, gaussian)
        log_prob -= torch.log(1 - action.pow(2) + TQC_TANH_EPSILON).sum(dim=-1)
        return log_prob

    def forward(self, local_obs: dict[str, torch.Tensor], deterministic: bool = False) -> torch.Tensor:
        mean, log_std = self._dist_params(local_obs)
        if deterministic:
            gaussian = mean
        else:
            gaussian = mean + log_std.exp() * torch.randn_like(mean)
        return torch.tanh(gaussian)

    def action_log_prob(
        self, local_obs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reparameterized sample + log-prob, exactly matching TQC's Actor.action_log_prob."""
        mean, log_std = self._dist_params(local_obs)
        gaussian = mean + log_std.exp() * torch.randn_like(mean)
        action = torch.tanh(gaussian)
        log_prob = self._squashed_log_prob(mean, log_std, gaussian, action)
        return action, log_prob

    def load_tqc_c2(self, checkpoint: str | Path, device: str = "cpu") -> dict:
        """Copy every compatible actor tensor from a frozen TQC checkpoint."""
        source = TQC.load(str(checkpoint), device=device).policy.actor
        copied = {
            "features_extractor": self.features_extractor.load_state_dict(
                source.features_extractor.state_dict(), strict=True
            ),
            "latent_pi": self.latent_pi.load_state_dict(
                source.latent_pi.state_dict(), strict=True
            ),
            "mu": self.mu.load_state_dict(source.mu.state_dict(), strict=True),
            "log_std": self.log_std.load_state_dict(source.log_std.state_dict(), strict=True),
        }
        return {
            "checkpoint": str(checkpoint),
            "copied_groups": list(copied),
            "tensor_count": len(self.state_dict()),
            "exact": all(not item.missing_keys and not item.unexpected_keys for item in copied.values()),
        }


class CentralizedValueCritic(nn.Module):
    """Masked aircraft-set critic producing one value per active aircraft.

    The same local encoder is applied to each aircraft.  Self-attention and a
    masked mean then aggregate the aircraft set, making outputs permutation
    equivariant and the team context permutation invariant.
    """

    def __init__(self, observation_space, embed_dim: int = 256, n_heads: int = 4):
        super().__init__()
        self.agent_encoder = EntityAttentionExtractor(
            observation_space, fused_dim=embed_dim
        )
        self.aircraft_attention = nn.MultiheadAttention(
            embed_dim, n_heads, batch_first=True
        )
        self.value_head = nn.Sequential(
            nn.Linear(embed_dim * 3, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )

    def forward(
        self, global_state: dict[str, torch.Tensor], active_mask: torch.Tensor
    ) -> torch.Tensor:
        batch_size, n_agents = active_mask.shape
        flat_obs = {
            key: value.reshape(batch_size * n_agents, *value.shape[2:])
            for key, value in global_state.items()
        }
        encoded = self.agent_encoder(flat_obs).reshape(batch_size, n_agents, -1)
        padding_mask = active_mask < 0.5
        # MultiheadAttention cannot consume an all-padded row. Rollout batches
        # exclude such rows, but this guard keeps diagnostics finite.
        all_inactive = padding_mask.all(dim=1)
        if all_inactive.any():
            padding_mask = padding_mask.clone()
            padding_mask[all_inactive, 0] = False
        attended, _ = self.aircraft_attention(
            encoded, encoded, encoded, key_padding_mask=padding_mask
        )
        weights = active_mask.unsqueeze(-1)
        pooled = (attended * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        pooled = pooled.unsqueeze(1).expand(-1, n_agents, -1)
        values = self.value_head(torch.cat([encoded, attended, pooled], dim=-1)).squeeze(-1)
        return values * active_mask


class CentralizedQuantileCritic(nn.Module):
    """Masked, permutation-equivariant joint-action quantile critic for MATQC.

    Structurally mirrors ``CentralizedValueCritic`` (shared per-agent local
    encoder -> masked self-attention over the aircraft set -> masked-mean team
    context), except each agent's own action is fused into its token before
    attention (a centralized critic must see the joint action, not just the
    joint observation), and the head produces ``n_critics`` independent sets
    of ``n_quantiles`` values per agent instead of one scalar value --
    mirroring ``sb3_contrib.TQC``'s twin/multi truncated-quantile critics.
    Each critic head is a separate small MLP (decorrelated random init) so
    top-quantile truncation still controls overestimation meaningfully, even
    though all heads share the same attention/pooling backbone.
    """

    def __init__(
        self,
        observation_space,
        action_dim: int = 2,
        embed_dim: int = 256,
        n_heads: int = 4,
        n_critics: int = 2,
        n_quantiles: int = 25,
    ):
        super().__init__()
        self.n_critics = n_critics
        self.n_quantiles = n_quantiles
        self.agent_encoder = EntityAttentionExtractor(observation_space, fused_dim=embed_dim)
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim)
        )
        self.fuse = nn.Linear(embed_dim * 2, embed_dim)
        self.aircraft_attention = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.quantile_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dim * 3, 256), nn.ReLU(),
                    nn.Linear(256, 256), nn.ReLU(),
                    nn.Linear(256, n_quantiles),
                )
                for _ in range(n_critics)
            ]
        )

    def forward(
        self,
        global_state: dict[str, torch.Tensor],
        joint_actions: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns (batch, n_agents, n_critics, n_quantiles), zeroed for inactive agents."""
        batch_size, n_agents = active_mask.shape
        flat_obs = {
            key: value.reshape(batch_size * n_agents, *value.shape[2:])
            for key, value in global_state.items()
        }
        obs_encoded = self.agent_encoder(flat_obs).reshape(batch_size, n_agents, -1)
        action_encoded = self.action_encoder(joint_actions)
        fused = torch.relu(self.fuse(torch.cat([obs_encoded, action_encoded], dim=-1)))

        padding_mask = active_mask < 0.5
        all_inactive = padding_mask.all(dim=1)
        if all_inactive.any():
            padding_mask = padding_mask.clone()
            padding_mask[all_inactive, 0] = False
        attended, _ = self.aircraft_attention(
            fused, fused, fused, key_padding_mask=padding_mask
        )
        weights = active_mask.unsqueeze(-1)
        pooled = (attended * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        pooled = pooled.unsqueeze(1).expand(-1, n_agents, -1)

        head_input = torch.cat([fused, attended, pooled], dim=-1)
        quantiles = torch.stack([head(head_input) for head in self.quantile_heads], dim=2)
        return quantiles * active_mask.unsqueeze(-1).unsqueeze(-1)


def numpy_obs_to_torch(
    observations: dict[str, np.ndarray], device: torch.device | str
) -> dict[str, torch.Tensor]:
    """Convert a batched NumPy Dict observation without changing its values."""
    return {
        key: torch.as_tensor(value, dtype=torch.float32, device=device)
        for key, value in observations.items()
    }
