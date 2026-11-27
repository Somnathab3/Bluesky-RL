"""Gym wrapper that vets the policy's action before the env applies it.

Placement matters for scoring integrity. ``competition_env.step`` calls
``_get_action`` once, before any ``bs.sim.step()``, and only then enters the
``action_frequency`` loop that runs ``_update_metrics``. Substituting the action
in ``Wrapper.step`` therefore happens strictly upstream of every scored
quantity: the shield cannot write a metric, and removing the wrapper reproduces
the unshielded run exactly.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym

from competition_agent.shield.geometry import HazardField
from competition_agent.shield.shield import (
    Shield, ShieldConfig, snapshot_state)
from competition_agent.shield.projector import speed_target_symmetric


class ShieldedEnv(gym.Wrapper):
    """Wrap a competition SA env so every action is feasibility-vetted.

    ``speed_target`` must match the env the policy was trained under -- the
    symmetric [135,165] mapping for the A / C3 hero lineage, the asymmetric
    [100,163] one for the v2 lineage.
    """

    def __init__(self, env, config: ShieldConfig | None = None,
                 speed_target=speed_target_symmetric, enabled: bool = True):
        super().__init__(env)
        self.config = config or ShieldConfig()
        self.speed_target = speed_target
        self.enabled = enabled
        self.shield: Shield | None = None
        self.episode_interventions = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        hazards = HazardField.from_env(self.env)
        stats = self.shield.stats if self.shield is not None else None
        self.shield = Shield(hazards, self.config, self.speed_target)
        if stats is not None:
            self.shield.stats = stats          # accumulate across episodes
        self.episode_interventions = 0
        return obs, info

    def step(self, action):
        if self.enabled and self.shield is not None:
            state = snapshot_state(self.env, self.shield.hz)
            action, shield_info = self.shield.filter(state, action)
            if shield_info["intervened"]:
                self.episode_interventions += 1
        else:
            shield_info = {"intervened": False}

        obs, reward, terminated, truncated, info = self.env.step(action)
        info["shield"] = shield_info
        info["shield_episode_interventions"] = self.episode_interventions
        return obs, reward, terminated, truncated, info

    def shield_stats(self):
        return self.shield.stats.as_dict() if self.shield is not None else {}
