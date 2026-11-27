"""Stable-Baselines3 VecEnv over FastSim: hundreds of GPU environments as one vector env."""

from __future__ import annotations

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from .fastsim import FastSim
from .observation import ObservationBuilder


class FastVecEnv(VecEnv):
    def __init__(self, n_envs, device="cuda", teacher_labels=False, train_margins=None, **sim_kwargs):
        self.train_margins = dict(train_margins or {})
        self.sim = FastSim(n_envs, device=device, **sim_kwargs)
        builder = ObservationBuilder(self.sim.oc)
        obs_space = builder.space()
        act_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        super().__init__(n_envs, obs_space, act_space)
        self._actions = None
        self.teacher_labels = teacher_labels
        self._teacher = None
        if teacher_labels:
            from .fastmpc import FastMPC
            self._teacher = FastMPC(self.sim)
        self.ep_returns = np.zeros(n_envs)
        self.ep_lens = np.zeros(n_envs, dtype=int)

    # ------------------------------------------------------------ helpers
    def _obs_numpy(self):
        o = self.sim.observe()
        out = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in o.items()}
        if self.train_margins:
            from .inflate import inflate
            out = inflate(out, self.sim.oc, **self.train_margins)
        return out

    def _single(self, obs, i):
        return {k: v[i] for k, v in obs.items()}

    # ---------------------------------------------------------- VecEnv API
    def reset(self):
        self.sim.reset_envs(list(range(self.num_envs)))
        self.sim._ctx = self.sim.compute_context()
        self.sim.reset_reward_state(torch.arange(self.num_envs, device=self.sim.dev))
        self.ep_returns[:] = 0; self.ep_lens[:] = 0
        self._last_obs = self._obs_numpy()
        return self._last_obs

    def step_async(self, actions):
        self._actions = np.asarray(actions, dtype=np.float32)

    def step_wait(self):
        labels = None
        if self._teacher is not None:
            labels = self._teacher.act().detach().cpu().numpy()        # teacher's choice for the CURRENT state
        reward, term, trunc = self.sim.step(self._actions)
        if self._teacher is not None:
            self._teacher.prev_offset = self.sim.off_frac * self.sim.ac.residual_deg
        reward = reward.detach().cpu().numpy(); term = term.detach().cpu().numpy(); trunc = trunc.detach().cpu().numpy()
        done = term | trunc
        obs = self._obs_numpy()
        self.ep_returns += reward; self.ep_lens += 1
        infos = []
        for i in range(self.num_envs):
            info = {}
            if labels is not None:
                info["teacher_action_obs"] = labels[i]
            if done[i]:
                info.update(self.sim.metrics(i))
                info["episode"] = {"r": float(self.ep_returns[i]), "l": int(self.ep_lens[i])}
                info["terminal_observation"] = self._single(obs, i)
                info["TimeLimit.truncated"] = bool(trunc[i] and not term[i])
            infos.append(info)
        done_idx = np.where(done)[0]
        if len(done_idx):
            self.sim.reset_envs(done_idx.tolist())
            if self._teacher is not None:
                self._teacher.reset_envs(torch.as_tensor(done_idx, device=self.sim.dev))
            self.sim._ctx = self.sim.compute_context()
            self.sim.reset_reward_state(torch.as_tensor(done_idx, device=self.sim.dev))
            self.ep_returns[done_idx] = 0; self.ep_lens[done_idx] = 0
            fresh = self._obs_numpy()
            for k in obs:
                obs[k][done_idx] = fresh[k][done_idx]
        self._last_obs = obs
        return obs, reward, done, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.sim, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self.sim, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self.sim, method_name)(*args, **kwargs)] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        self.sim.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs
