"""Replay buffer that stores the MPC teacher's label for every visited state.

AtcEnv(teacher_labels=True) puts the controller's decision for the state an
action was taken from into ``info["teacher_action_obs"]``; this buffer keeps
it next to the transition and returns it with every sample, so TQCBC can
regularise the actor toward the teacher's choice on the states RL visits
(DAgger inside RL) instead of toward a frozen clone.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch as th
from stable_baselines3.common.buffers import DictReplayBuffer


class TeacherDictSamples(NamedTuple):
    observations: dict
    actions: th.Tensor
    next_observations: dict
    dones: th.Tensor
    rewards: th.Tensor
    teacher_actions: th.Tensor      # (B, action_dim + 1): label columns then a presence flag


class TeacherDictReplayBuffer(DictReplayBuffer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_actions = np.zeros((self.buffer_size, self.n_envs, self.action_dim), dtype=np.float32)
        self.has_teacher = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        pos = self.pos
        for i, info in enumerate(infos):
            lab = info.get("teacher_action_obs")
            if lab is not None:
                self.teacher_actions[pos, i] = np.asarray(lab, dtype=np.float32)
                self.has_teacher[pos, i] = 1.0
            else:
                self.has_teacher[pos, i] = 0.0
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
        env_indices = np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))
        obs_ = self._normalize_obs({k: v[batch_inds, env_indices, :] for k, v in self.observations.items()}, env)
        next_obs_ = self._normalize_obs({k: v[batch_inds, env_indices, :] for k, v in self.next_observations.items()}, env)
        observations = {k: self.to_torch(v) for k, v in obs_.items()}
        next_observations = {k: self.to_torch(v) for k, v in next_obs_.items()}
        dones = self.to_torch(self.dones[batch_inds, env_indices] * (1 - self.timeouts[batch_inds, env_indices])).reshape(-1, 1)
        rewards = self.to_torch(self._normalize_reward(self.rewards[batch_inds, env_indices].reshape(-1, 1), env))
        teacher = np.concatenate([self.teacher_actions[batch_inds, env_indices],
                                  self.has_teacher[batch_inds, env_indices][:, None]], axis=1)
        return TeacherDictSamples(observations, self.to_torch(self.actions[batch_inds, env_indices]),
                                  next_observations, dones, rewards, self.to_torch(teacher))
