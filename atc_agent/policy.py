"""Load a trained checkpoint and act on raw environment observations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import TQC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .config import ActionConfig, ObsConfig, RewardConfig
from .env import make_env


def _dataclass_from(cls, data):
    if not data:
        return cls()
    return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in data.items()})


class Policy:
    """A checkpoint plus the env configuration it was trained with."""

    def __init__(self, model_path, vecnorm_path=None, device="auto", margins=None):
        self.margins = dict(margins or {})
        self.model_path = Path(model_path)
        self.model = TQC.load(str(self.model_path), device=device, custom_objects={"buffer_size": 1})
        meta_path = self.model_path.with_name("env_config.json")
        if not meta_path.exists():
            meta_path = self.model_path.parent / "env_config.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.obs_cfg = _dataclass_from(ObsConfig, meta.get("obs"))
        self.action_cfg = _dataclass_from(ActionConfig, meta.get("action"))
        self.reward_cfg = _dataclass_from(RewardConfig, meta.get("reward"))
        self.vecnorm = None
        if vecnorm_path and Path(vecnorm_path).exists():
            self.vecnorm = VecNormalize.load(str(vecnorm_path), DummyVecEnv([self.make_env]))
            self.vecnorm.training = False
            self.vecnorm.norm_reward = False

    def make_env(self, **kwargs):
        kwargs.setdefault("obs_cfg", self.obs_cfg)
        kwargs.setdefault("action_cfg", self.action_cfg)
        kwargs.setdefault("reward_cfg", self.reward_cfg)
        return make_env(**kwargs)

    def act(self, obs):
        if self.margins:
            from .inflate import inflate
            obs = inflate(obs, self.obs_cfg, **self.margins)
        if self.vecnorm is not None:
            obs = self.vecnorm.normalize_obs(obs)
        action, _ = self.model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)
