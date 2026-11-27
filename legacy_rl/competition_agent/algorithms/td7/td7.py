"""TD7 with SALE, LAP, value clipping, and online policy checkpointing.

Adapted from the authors' MIT-licensed reference implementation:
https://github.com/sfujim/TD7
"""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces

from competition_agent.curriculum.config import TD7Config


def _avg_l1_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hp: TD7Config):
        super().__init__()
        h, z = hp.hidden_dim, hp.embedding_dim
        self.l0 = nn.Linear(state_dim, h)
        self.l1 = nn.Linear(z + h, h)
        self.l2 = nn.Linear(h, h)
        self.l3 = nn.Linear(h, action_dim)

    def forward(self, state: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        action = _avg_l1_norm(self.l0(state))
        action = torch.cat((action, zs), dim=1)
        action = F.relu(self.l1(action))
        action = F.relu(self.l2(action))
        return torch.tanh(self.l3(action))


class Encoder(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hp: TD7Config):
        super().__init__()
        h, z = hp.hidden_dim, hp.embedding_dim
        self.zs1 = nn.Linear(state_dim, h)
        self.zs2 = nn.Linear(h, h)
        self.zs3 = nn.Linear(h, z)
        self.zsa1 = nn.Linear(z + action_dim, h)
        self.zsa2 = nn.Linear(h, h)
        self.zsa3 = nn.Linear(h, z)

    def zs(self, state: torch.Tensor) -> torch.Tensor:
        zs = F.elu(self.zs1(state))
        zs = F.elu(self.zs2(zs))
        return _avg_l1_norm(self.zs3(zs))

    def zsa(self, zs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        zsa = F.elu(self.zsa1(torch.cat((zs, action), dim=1)))
        zsa = F.elu(self.zsa2(zsa))
        return self.zsa3(zsa)


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hp: TD7Config):
        super().__init__()
        h, z = hp.hidden_dim, hp.embedding_dim
        self.q01 = nn.Linear(state_dim + action_dim, h)
        self.q1 = nn.Linear(2 * z + h, h)
        self.q2 = nn.Linear(h, h)
        self.q3 = nn.Linear(h, 1)
        self.q02 = nn.Linear(state_dim + action_dim, h)
        self.q4 = nn.Linear(2 * z + h, h)
        self.q5 = nn.Linear(h, h)
        self.q6 = nn.Linear(h, 1)

    def forward(self, state: torch.Tensor, action: torch.Tensor,
                zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        sa = torch.cat((state, action), dim=1)
        embeddings = torch.cat((zsa, zs), dim=1)
        q1 = torch.cat((_avg_l1_norm(self.q01(sa)), embeddings), dim=1)
        q1 = self.q3(F.elu(self.q2(F.elu(self.q1(q1)))))
        q2 = torch.cat((_avg_l1_norm(self.q02(sa)), embeddings), dim=1)
        q2 = self.q6(F.elu(self.q5(F.elu(self.q4(q2)))))
        return torch.cat((q1, q2), dim=1)


class LAPReplayBuffer:
    """Loss-adjusted prioritized replay with lazy host-memory allocation."""

    def __init__(self, state_dim: int, action_dim: int, device: torch.device,
                 max_size: int, batch_size: int):
        self.state_dim, self.action_dim = state_dim, action_dim
        self.device, self.max_size, self.batch_size = device, int(max_size), batch_size
        self.capacity = self.pos = self.size = 0
        self.full = False
        self.max_priority = 1.0
        self.state = np.empty((0, state_dim), dtype=np.float32)
        self.action = np.empty((0, action_dim), dtype=np.float32)
        self.next_state = np.empty((0, state_dim), dtype=np.float32)
        self.reward = np.empty((0, 1), dtype=np.float32)
        self.not_done = np.empty((0, 1), dtype=np.float32)
        self.priority = torch.empty(0, dtype=torch.float32, device=device)
        self.indices: Optional[torch.Tensor] = None

    def _grow(self, required: int) -> None:
        if required <= self.capacity:
            return
        new_capacity = min(self.max_size, max(required, 1024, self.capacity * 2))
        def grow(array: np.ndarray, width: int) -> np.ndarray:
            result = np.empty((new_capacity, width), dtype=np.float32)
            if self.size:
                result[:self.size] = array[:self.size]
            return result
        self.state = grow(self.state, self.state_dim)
        self.action = grow(self.action, self.action_dim)
        self.next_state = grow(self.next_state, self.state_dim)
        self.reward = grow(self.reward, 1)
        self.not_done = grow(self.not_done, 1)
        priority = torch.empty(new_capacity, dtype=torch.float32, device=self.device)
        if self.size:
            priority[:self.size] = self.priority[:self.size]
        self.priority = priority
        self.capacity = new_capacity

    def add(self, state: np.ndarray, action: np.ndarray, next_state: np.ndarray,
            reward: float, terminated: bool) -> None:
        self._grow(min(self.size + 1, self.max_size))
        self.state[self.pos] = state
        self.action[self.pos] = action
        self.next_state[self.pos] = next_state
        self.reward[self.pos] = reward
        self.not_done[self.pos] = 1.0 - float(terminated)
        self.priority[self.pos] = self.max_priority
        self.pos = (self.pos + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        self.full = self.size == self.max_size

    def sample(self):
        csum = torch.cumsum(self.priority[:self.size], dim=0)
        values = torch.rand(self.batch_size, device=self.device) * csum[-1]
        self.indices = torch.searchsorted(csum, values).clamp(max=self.size - 1)
        idx = self.indices.cpu().numpy()
        tensor = lambda x: torch.as_tensor(x[idx], dtype=torch.float32, device=self.device)
        return tensor(self.state), tensor(self.action), tensor(self.next_state), tensor(self.reward), tensor(self.not_done)

    def update_priority(self, priority: torch.Tensor) -> None:
        assert self.indices is not None
        values = priority.reshape(-1).detach()
        self.priority[self.indices] = values
        self.max_priority = max(float(values.max()), self.max_priority)

    def reset_max_priority(self) -> None:
        if self.size:
            self.max_priority = float(self.priority[:self.size].max())

    def reset(self) -> None:
        self.pos = self.size = 0
        self.full = False
        self.max_priority = 1.0

    def state_dict(self) -> dict[str, Any]:
        return {
            "state_dim": self.state_dim, "action_dim": self.action_dim,
            "max_size": self.max_size, "batch_size": self.batch_size,
            "pos": self.pos, "size": self.size, "full": self.full,
            "max_priority": self.max_priority,
            "state": self.state[:self.size].copy(),
            "action": self.action[:self.size].copy(),
            "next_state": self.next_state[:self.size].copy(),
            "reward": self.reward[:self.size].copy(),
            "not_done": self.not_done[:self.size].copy(),
            "priority": self.priority[:self.size].detach().cpu(),
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if payload["state_dim"] != self.state_dim or payload["action_dim"] != self.action_dim:
            raise ValueError("Replay-buffer dimensions do not match this TD7 agent")
        size = int(payload["size"])
        self._grow(size)
        for name in ("state", "action", "next_state", "reward", "not_done"):
            getattr(self, name)[:size] = payload[name]
        self.priority[:size] = payload["priority"].to(self.device)
        self.size, self.pos = size, int(payload["pos"])
        self.full = bool(payload["full"])
        self.max_priority = float(payload["max_priority"])


class TD7:
    """Small SB3-compatible facade around the authors' online TD7 algorithm."""

    def __init__(self, env=None, hp: Optional[TD7Config] = None, device: str = "auto",
                 seed: int = 42, use_checkpoints: bool = True,
                 observation_space=None, action_space=None):
        self.hp = hp or TD7Config()
        self.env = env
        self.observation_space = observation_space or env.observation_space
        self.action_space = action_space or env.action_space
        if not isinstance(self.action_space, spaces.Box):
            raise TypeError("TD7 requires a continuous Box action space")
        if not np.allclose(self.action_space.low, -self.action_space.high):
            raise ValueError("TD7 requires a symmetric action space")
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else
            "cpu" if device == "auto" else device
        )
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.seed = seed
        self.use_checkpoints = use_checkpoints
        self.state_dim = spaces.flatdim(self.observation_space)
        self.action_dim = spaces.flatdim(self.action_space)
        self.max_action = np.asarray(self.action_space.high, dtype=np.float32)

        self.actor = Actor(self.state_dim, self.action_dim, self.hp).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic = Critic(self.state_dim, self.action_dim, self.hp).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        self.encoder = Encoder(self.state_dim, self.action_dim, self.hp).to(self.device)
        self.fixed_encoder = copy.deepcopy(self.encoder)
        self.fixed_encoder_target = copy.deepcopy(self.encoder)
        self.checkpoint_actor = copy.deepcopy(self.actor)
        self.checkpoint_encoder = copy.deepcopy(self.encoder)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.hp.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.hp.critic_lr)
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=self.hp.encoder_lr)
        self.replay_buffer = LAPReplayBuffer(
            self.state_dim, self.action_dim, self.device,
            self.hp.buffer_size, self.hp.batch_size,
        )
        self.policy = self.actor
        self.num_timesteps = self.training_steps = 0
        self.learning_starts = self.hp.initial_random_steps
        self.random_warmup = True
        self.eps_since_update = self.timesteps_since_update = 0
        self.max_eps_before_update = 1
        self.min_return, self.best_min_return = 1e8, -1e8
        self.max_value, self.min_value = -1e8, 1e8
        self.max_target = self.min_target = 0.0
        self.checkpoint_update_count = 0
        self.last_train_metrics: dict[str, float] = {}

    def get_env(self):
        return self.env

    def set_env(self, env) -> None:
        self.env = env

    def prepare_stage(self, warmup_steps: int) -> None:
        self.replay_buffer.reset()
        self.learning_starts = int(warmup_steps)
        self.random_warmup = False
        self.eps_since_update = self.timesteps_since_update = 0
        self.max_eps_before_update = 1
        self.min_return, self.best_min_return = 1e8, -1e8
        self.max_value, self.min_value = -1e8, 1e8
        self.max_target = self.min_target = 0.0
        self.checkpoint_actor.load_state_dict(self.actor.state_dict())
        self.checkpoint_encoder.load_state_dict(self.fixed_encoder.state_dict())

    def _flatten_obs(self, obs: Any) -> np.ndarray:
        if isinstance(obs, dict):
            first_key = next(iter(self.observation_space.spaces))
            batched = np.asarray(obs[first_key]).shape != self.observation_space[first_key].shape
            if batched:
                n = len(obs[first_key])
                return np.stack([
                    spaces.flatten(self.observation_space, {k: np.asarray(v)[i] for k, v in obs.items()})
                    for i in range(n)
                ]).astype(np.float32)
        return np.asarray(spaces.flatten(self.observation_space, obs), dtype=np.float32)

    def _select(self, states: np.ndarray, checkpoint: bool, explore: bool) -> np.ndarray:
        states = np.atleast_2d(states)
        with torch.no_grad():
            state = torch.as_tensor(states, dtype=torch.float32, device=self.device)
            encoder = self.checkpoint_encoder if checkpoint else self.fixed_encoder
            actor = self.checkpoint_actor if checkpoint else self.actor
            action = actor(state, encoder.zs(state))
            if explore:
                action = action + torch.randn_like(action) * self.hp.exploration_noise
            action = action.clamp(-1.0, 1.0).cpu().numpy() * self.max_action
        return action

    def predict(self, observation: Any, deterministic: bool = True):
        flat = self._flatten_obs(observation)
        batched = flat.ndim == 2
        actions = self._select(flat, checkpoint=self.use_checkpoints, explore=not deterministic)
        return (actions if batched else actions[0]), None

    def train(self) -> dict[str, float]:
        if self.replay_buffer.size < self.hp.batch_size:
            return {}
        self.training_steps += 1
        state, action, next_state, reward, not_done = self.replay_buffer.sample()

        with torch.no_grad():
            next_zs = self.encoder.zs(next_state)
        zs = self.encoder.zs(state)
        encoder_loss = F.mse_loss(self.encoder.zsa(zs, action), next_zs)
        self.encoder_optimizer.zero_grad()
        encoder_loss.backward()
        self.encoder_optimizer.step()

        with torch.no_grad():
            fixed_target_zs = self.fixed_encoder_target.zs(next_state)
            noise = (torch.randn_like(action) * self.hp.target_policy_noise).clamp(
                -self.hp.noise_clip, self.hp.noise_clip)
            next_action = (self.actor_target(next_state, fixed_target_zs) + noise).clamp(-1.0, 1.0)
            fixed_target_zsa = self.fixed_encoder_target.zsa(fixed_target_zs, next_action)
            target_q = self.critic_target(
                next_state, next_action, fixed_target_zsa, fixed_target_zs).min(1, keepdim=True)[0]
            target_q = reward + not_done * self.hp.discount * target_q.clamp(self.min_target, self.max_target)
            self.max_value = max(self.max_value, float(target_q.max()))
            self.min_value = min(self.min_value, float(target_q.min()))
            fixed_zs = self.fixed_encoder.zs(state)
            fixed_zsa = self.fixed_encoder.zsa(fixed_zs, action)

        q_values = self.critic(state, action, fixed_zsa, fixed_zs)
        td_loss = (q_values - target_q).abs()
        huber = torch.where(
            td_loss < self.hp.min_priority,
            0.5 * td_loss.pow(2), self.hp.min_priority * td_loss,
        ).sum(1).mean()
        self.critic_optimizer.zero_grad()
        huber.backward()
        self.critic_optimizer.step()
        priority = td_loss.max(1)[0].clamp(min=self.hp.min_priority).pow(self.hp.lap_alpha)
        self.replay_buffer.update_priority(priority)

        actor_loss_value = float("nan")
        if self.training_steps % self.hp.policy_freq == 0:
            actor_action = self.actor(state, fixed_zs)
            actor_zsa = self.fixed_encoder.zsa(fixed_zs, actor_action)
            actor_loss = -self.critic(state, actor_action, actor_zsa, fixed_zs).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            actor_loss_value = float(actor_loss.detach())

        if self.training_steps % self.hp.target_update_rate == 0:
            self.actor_target.load_state_dict(self.actor.state_dict())
            self.critic_target.load_state_dict(self.critic.state_dict())
            self.fixed_encoder_target.load_state_dict(self.fixed_encoder.state_dict())
            self.fixed_encoder.load_state_dict(self.encoder.state_dict())
            self.replay_buffer.reset_max_priority()
            self.max_target, self.min_target = self.max_value, self.min_value
        self.last_train_metrics = {
            "encoder_loss": float(encoder_loss.detach()),
            "critic_loss": float(huber.detach()),
            "actor_loss": actor_loss_value,
            "mean_replay_priority": float(self.replay_buffer.priority[:self.replay_buffer.size].mean()),
            "q_target_mean": float(target_q.mean()),
            "q_target_min": float(target_q.min()),
            "q_target_max": float(target_q.max()),
            "checkpoint_update_count": float(self.checkpoint_update_count),
            "learning_rate": self.hp.actor_lr,
        }
        return self.last_train_metrics

    def _train_and_reset(self) -> None:
        for _ in range(self.timesteps_since_update):
            if self.training_steps == self.hp.steps_before_checkpointing:
                self.best_min_return *= self.hp.checkpoint_reset_weight
                self.max_eps_before_update = self.hp.max_checkpoint_episodes
            self.train()
        self.eps_since_update = self.timesteps_since_update = 0
        self.min_return = 1e8

    def maybe_train_and_checkpoint(self, episode_steps: int, episode_return: float) -> None:
        self.eps_since_update += 1
        self.timesteps_since_update += episode_steps
        self.min_return = min(self.min_return, episode_return)
        if self.min_return < self.best_min_return:
            self._train_and_reset()
        elif self.eps_since_update == self.max_eps_before_update:
            self.best_min_return = self.min_return
            self.checkpoint_actor.load_state_dict(self.actor.state_dict())
            self.checkpoint_encoder.load_state_dict(self.fixed_encoder.state_dict())
            self.checkpoint_update_count += 1
            self._train_and_reset()

    @staticmethod
    def _slice_obs(obs: Any, index: int) -> Any:
        return {k: np.asarray(v)[index] for k, v in obs.items()} if isinstance(obs, dict) else obs[index]

    def learn(self, total_timesteps: int, callback=None, progress_bar: bool = False,
              reset_num_timesteps: bool = True):
        del progress_bar
        if reset_num_timesteps:
            self.num_timesteps = 0
        if callback is not None:
            callback.init_callback(self)
            callback.on_training_start(locals(), globals())
        obs = self.env.reset()
        n_envs = self.env.num_envs
        episode_returns = np.zeros(n_envs, dtype=np.float64)
        episode_steps = np.zeros(n_envs, dtype=np.int64)
        while self.num_timesteps < total_timesteps:
            if self.random_warmup and self.num_timesteps < self.learning_starts:
                actions = np.stack([self.action_space.sample() for _ in range(n_envs)])
            else:
                actions = self._select(self._flatten_obs(obs), checkpoint=False, explore=True)
            next_obs, rewards, dones, infos = self.env.step(actions)
            for i in range(n_envs):
                state_i = self._flatten_obs(self._slice_obs(obs, i))
                successor = infos[i].get("terminal_observation", self._slice_obs(next_obs, i))
                next_state_i = self._flatten_obs(successor)
                truncated = bool(infos[i].get("TimeLimit.truncated", infos[i].get("truncated", False)))
                self.replay_buffer.add(state_i, actions[i], next_state_i, rewards[i], bool(dones[i] and not truncated))
                episode_returns[i] += rewards[i]
                episode_steps[i] += 1
            self.num_timesteps += n_envs

            if self.num_timesteps >= self.learning_starts:
                if self.use_checkpoints:
                    for i, done in enumerate(dones):
                        if done:
                            raw_return = infos[i].get("episode", {}).get("r", episode_returns[i])
                            self.maybe_train_and_checkpoint(int(episode_steps[i]), float(raw_return))
                else:
                    for _ in range(n_envs):
                        self.train()

            for i, done in enumerate(dones):
                if done:
                    episode_returns[i] = 0.0
                    episode_steps[i] = 0
            obs = next_obs
            if callback is not None:
                callback.update_locals(locals())
                if not callback.on_step():
                    break
        if callback is not None:
            callback.on_training_end()
        return self

    def save(self, path: str) -> None:
        payload = {
            "hp": asdict(self.hp), "seed": self.seed,
            "observation_space": self.observation_space, "action_space": self.action_space,
            "use_checkpoints": self.use_checkpoints,
            "networks": {name: getattr(self, name).state_dict() for name in (
                "actor", "actor_target", "critic", "critic_target", "encoder",
                "fixed_encoder", "fixed_encoder_target", "checkpoint_actor", "checkpoint_encoder")},
            "optimizers": {"actor": self.actor_optimizer.state_dict(),
                           "critic": self.critic_optimizer.state_dict(),
                           "encoder": self.encoder_optimizer.state_dict()},
            "counters": {name: getattr(self, name) for name in (
                "num_timesteps", "training_steps", "eps_since_update", "timesteps_since_update",
                "max_eps_before_update", "min_return", "best_min_return", "max_value",
                "min_value", "max_target", "min_target", "checkpoint_update_count")},
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, target)

    def save_internal_checkpoint(self, path: str) -> None:
        """Save the return-selected actor/encoder independently of KPI checkpoints."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "checkpoint_actor": self.checkpoint_actor.state_dict(),
            "checkpoint_encoder": self.checkpoint_encoder.state_dict(),
            "checkpoint_update_count": self.checkpoint_update_count,
        }, target)

    def save_replay_buffer(self, path: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.replay_buffer.state_dict(), target)

    def load_replay_buffer(self, path: str) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.replay_buffer.load_state_dict(payload)

    @classmethod
    def load(cls, path: str, env=None, device: str = "auto") -> "TD7":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(env=env, hp=TD7Config(**payload["hp"]), device=device,
                    seed=payload["seed"], use_checkpoints=payload["use_checkpoints"],
                    observation_space=payload["observation_space"], action_space=payload["action_space"])
        for name, state in payload["networks"].items():
            getattr(model, name).load_state_dict(state)
        model.actor_optimizer.load_state_dict(payload["optimizers"]["actor"])
        model.critic_optimizer.load_state_dict(payload["optimizers"]["critic"])
        model.encoder_optimizer.load_state_dict(payload["optimizers"]["encoder"])
        for name, value in payload["counters"].items():
            setattr(model, name, value)
        return model
