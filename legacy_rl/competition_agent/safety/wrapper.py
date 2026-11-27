"""Env wrapper that emits the constraint cost into ``info``.

Placement: this wrapper only READS committed state after ``env.step`` returns
and writes a scalar into ``info``. It does not touch the action, the reward,
the observation, termination, or ``_update_metrics``. Removing it reproduces
the unwrapped run exactly.

``info["cost"]`` is what the replay buffer and cost critic consume;
``info["episode_cost"]`` and the violation/margin splits are diagnostics.
"""

from __future__ import annotations

import gymnasium as gym

from competition_agent.safety.cost import CostConfig, CostTracker


class CostEnv(gym.Wrapper):
    """Attach a constraint-cost signal to a competition single-agent env."""

    def __init__(self, env, config: CostConfig | None = None):
        super().__init__(env)
        self.cost_config = config or CostConfig()
        self.tracker = CostTracker(self.cost_config)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.tracker.reset(self.env)
        info["cost"] = 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        cost = self.tracker.step_cost(self.env)
        info["cost"] = cost
        info["episode_cost"] = self.tracker.episode_cost
        info["episode_violation_s"] = self.tracker.episode_violation_s
        info["episode_margin_s"] = self.tracker.episode_margin_s
        return obs, reward, terminated, truncated, info
