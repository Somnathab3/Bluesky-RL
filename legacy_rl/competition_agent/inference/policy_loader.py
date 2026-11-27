"""One authoritative SB3 + VecNormalize loading routine for final policies.

Construct exact environment -> exact wrappers -> VecNormalize.load(...) ->
training=False, norm_reward=False -> load policy. Never feed an SB3 policy
raw observations if it was trained behind VecNormalize -- see
reports/finalization/03_evaluator_audit.md.

The VecNormalize.load() call needs a venv only to read its declared
observation/action spaces; _SpaceOnlyEnv below supplies those without
constructing a second BlueSky simulation instance (BlueSky is a
process-global singleton -- see bluesky_zoo/competition/competition.py).
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

_ACTION_SPACE = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)


def _algorithm_class(name: str):
    name = name.upper()
    if name == "PPO":
        from stable_baselines3 import PPO
        return PPO
    if name == "SAC":
        from stable_baselines3 import SAC
        return SAC
    if name == "TD3":
        from stable_baselines3 import TD3
        return TD3
    if name == "TQC":
        from sb3_contrib import TQC
        return TQC
    if name == "CROSSQ":
        from sb3_contrib import CrossQ
        return CrossQ
    raise ValueError(f"unsupported algorithm: {name!r}")


def _sa_observation_space(max_intruders: int = 10):
    """The exact Dict observation space PhysicsObservationEnv builds, without
    constructing a live (BlueSky-backed) environment instance."""
    from competition_agent.env.observation_wrapper import PhysicsObservationEnv

    holder = object.__new__(PhysicsObservationEnv)
    holder.max_intruders = max_intruders
    return PhysicsObservationEnv._build_observation_space(holder)


class _SpaceOnlyEnv(gym.Env):
    """Placeholder env exposing only observation_space/action_space, for
    VecNormalize.load()'s venv argument. Never reset or stepped."""

    metadata = {"render_modes": []}

    def __init__(self, observation_space, action_space):
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(self, *, seed=None, options=None):
        raise NotImplementedError("placeholder env for VecNormalize.load(); never stepped")

    def step(self, action):
        raise NotImplementedError("placeholder env for VecNormalize.load(); never stepped")


def _load_vecnormalize(path, observation_space, action_space):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    dummy = DummyVecEnv([lambda: _SpaceOnlyEnv(observation_space, action_space)])
    vecnorm = VecNormalize.load(str(path), dummy)
    vecnorm.training = False
    vecnorm.norm_reward = False
    return vecnorm


class PolicyBundle:
    """A loaded SB3 model plus its (optional) VecNormalize, behind one
    single-agent / batched-multi-agent predict interface."""

    def __init__(self, model, vecnorm=None):
        self.model = model
        self.vecnorm = vecnorm

    def _normalize(self, batched_obs: dict) -> dict:
        if self.vecnorm is None:
            return batched_obs
        return self.vecnorm.normalize_obs(batched_obs)

    def act(self, observation: dict, deterministic: bool = True) -> np.ndarray:
        """One aircraft, one non-batched Dict observation -> action, shape (2,)."""
        batched = {key: np.expand_dims(np.asarray(value), 0) for key, value in observation.items()}
        normalized = self._normalize(batched)
        action, _ = self.model.predict(normalized, deterministic=deterministic)
        return np.clip(np.asarray(action[0], dtype=np.float32), -1.0, 1.0)

    def act_batch(self, batched_observation: dict, deterministic: bool = True) -> np.ndarray:
        """Multiple aircraft, Dict observation already stacked with a leading
        agent-count dimension -> actions, shape (n_agents, 2)."""
        normalized = self._normalize(batched_observation)
        actions, _ = self.model.predict(normalized, deterministic=deterministic)
        return np.clip(np.asarray(actions, dtype=np.float32), -1.0, 1.0)


def load_policy_bundle(entry: dict, device: str = "auto") -> PolicyBundle:
    """Load the SB3 policy (+ VecNormalize, if declared) described by one
    configs/final_models.json entry (as returned by registry.resolve_entry)."""
    from competition_agent.inference.registry import REPO_ROOT

    algorithm_cls = _algorithm_class(entry["algorithm"])
    checkpoint = REPO_ROOT / entry["checkpoint"]
    model = algorithm_cls.load(str(checkpoint), device=device)

    vecnorm = None
    normalization = entry.get("normalization")
    if normalization:
        norm_path = REPO_ROOT / normalization
        max_intruders = entry.get("environment", {}).get("max_intruders", 10)
        observation_space = _sa_observation_space(max_intruders)
        vecnorm = _load_vecnormalize(norm_path, observation_space, _ACTION_SPACE)
    return PolicyBundle(model, vecnorm)
