"""MATQC: a centralized-critic, decentralized-actor adaptation of TQC.

Off-policy counterpart to ``mappo.py``. The shared actor is a tanh-squashed
Gaussian (``SharedTQCActor``) warm-started from the frozen single-agent
TQC-v1 checkpoint; the fresh centralized critic (``CentralizedQuantileCritic``)
sees the masked joint observation/action set and predicts truncated quantile
distributions, mirroring ``sb3_contrib.TQC.train()``'s critic loss/target
construction exactly (quantile Huber loss, top-quantile-per-net truncation,
entropy-regularized target, Polyak-averaged target critic, auto entropy
temperature).

Applies the same stabilization learned from the MAPPO 250k pilot regression
(see reports/MULTI_AGENT_CTDE_AUDIT.md): the actor is warm-started already
competent while the critic starts random, so actor gradient updates are
frozen for an initial ``critic_warmup_transitions`` window, and rewards are
return-normalized before being used as critic targets.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sb3_contrib.common.utils import quantile_huber_loss

from competition_agent.multiagent.env import MultiAgentMarginEnv
from competition_agent.multiagent.mappo import RunningMeanStd
from competition_agent.multiagent.networks import (
    CentralizedQuantileCritic,
    SharedTQCActor,
    numpy_obs_to_torch,
)


@dataclass
class MATQCConfig:
    gamma: float = 0.995
    tau: float = 0.005
    # The pretrained actor is already competent; MATQC should apply a small
    # cooperative correction, not relearn flying, and should move slowly
    # relative to a critic that starts from scratch on a much harder
    # (joint, attention-based) function than single-agent TQC's critic.
    actor_learning_rate: float = 3.0e-5
    critic_learning_rate: float = 3.0e-4
    ent_coef_learning_rate: float = 3.0e-4
    initial_entropy: float = 0.1
    buffer_size: int = 200_000  # joint timesteps (each holds up to n_agents transitions)
    batch_size: int = 128  # joint timesteps sampled per gradient step
    learning_starts: int = 2_000  # agent-transitions before any gradient step
    n_critics: int = 2
    n_quantiles: int = 25
    top_quantiles_to_drop_per_net: int = 2
    target_update_interval: int = 1
    checkpoint_interval_transitions: int = 25_000
    # Stabilization (see module docstring / reports/MULTI_AGENT_CTDE_AUDIT.md):
    # v1 pilot collapsed (98.8% -> 5.8% completion by 250k transitions) despite
    # clean loss curves. Root cause found by external code review + line audit:
    # the actor loss fed a fresh, un-detached joint action sample (all 10
    # agent slots gradient-carrying) into the shared-parameter critic, so
    # d(actor_loss)/dtheta received cross-agent terms d(Q_i)/d(a_j) for j != i
    # through the SAME shared weights that produce agent j's own action --
    # noise unrelated to what agent j should learn from its own observation.
    # Fixed in gradient_step() via a per-ego-agent masked critic pass (only
    # agent i's own action slot carries gradient for Q_i). Also slowed the
    # actor down relative to the critic (delayed updates, lower LR) and
    # extended critic warm-up, since the joint attention critic is a harder
    # function to learn than single-agent TQC's critic.
    critic_warmup_transitions: int = 50_000
    actor_update_delay: int = 5  # actor updates only every Nth critic update
    normalize_rewards: bool = True
    reward_clip: float = 10.0


class JointReplayBuffer:
    """Circular buffer of joint (masked) timesteps; sampling returns whole aircraft sets
    at once because the centralized critic's attention needs the joint context."""

    def __init__(self, capacity: int, n_agents: int, observation_keys: dict[str, tuple[int, ...]]):
        self.capacity = int(capacity)
        self.n_agents = n_agents
        self.observation_keys = observation_keys
        self.local_obs = {
            key: np.zeros((self.capacity, n_agents, *shape), dtype=np.float32)
            for key, shape in observation_keys.items()
        }
        self.next_local_obs = {
            key: np.zeros((self.capacity, n_agents, *shape), dtype=np.float32)
            for key, shape in observation_keys.items()
        }
        self.actions = np.zeros((self.capacity, n_agents, 2), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, n_agents), dtype=np.float32)
        self.terminated = np.zeros((self.capacity, n_agents), dtype=np.float32)
        self.active_mask = np.zeros((self.capacity, n_agents), dtype=np.float32)
        self.next_active_mask = np.zeros((self.capacity, n_agents), dtype=np.float32)
        self._pos = 0
        self._full = False

    def add(
        self, *, local_obs, next_local_obs, actions, rewards, terminated,
        active_mask, next_active_mask,
    ):
        idx = self._pos
        for key in self.observation_keys:
            self.local_obs[key][idx] = local_obs[key]
            self.next_local_obs[key][idx] = next_local_obs[key]
        self.actions[idx] = actions
        self.rewards[idx] = rewards
        self.terminated[idx] = terminated
        self.active_mask[idx] = active_mask
        self.next_active_mask[idx] = next_active_mask
        self._pos += 1
        if self._pos >= self.capacity:
            self._pos = 0
            self._full = True

    def __len__(self) -> int:
        return self.capacity if self._full else self._pos

    def sample(self, batch_size: int, rng: np.random.Generator, device) -> dict:
        size = len(self)
        indices = rng.integers(0, size, size=batch_size)
        to_tensor = lambda array: torch.as_tensor(array[indices], dtype=torch.float32, device=device)
        return {
            "local_obs": {key: to_tensor(value) for key, value in self.local_obs.items()},
            "next_local_obs": {key: to_tensor(value) for key, value in self.next_local_obs.items()},
            "actions": to_tensor(self.actions),
            "rewards": to_tensor(self.rewards),
            "terminated": to_tensor(self.terminated),
            "active_mask": to_tensor(self.active_mask),
            "next_active_mask": to_tensor(self.next_active_mask),
        }


class MATQCTrainer:
    def __init__(
        self,
        env: MultiAgentMarginEnv,
        warmstart_checkpoint: str | Path,
        config: MATQCConfig | None = None,
        device: str = "auto",
        training_seed: int = 12345,
    ):
        if training_seed == 42:
            raise ValueError("seed 42 is reserved for final reporting")
        self.env = env
        self.config = config or MATQCConfig()
        self.training_seed = int(training_seed)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.agent_ids = list(env.possible_agents)
        self.n_agents = len(self.agent_ids)
        observation_space = env.observation_space(self.agent_ids[0])
        self._seed_everything()

        self.actor = SharedTQCActor(observation_space).to(self.device)
        self.transfer_report = self.actor.load_tqc_c2(
            warmstart_checkpoint, device=str(self.device)
        )
        self._seed_everything()
        self.critic = CentralizedQuantileCritic(
            observation_space, n_critics=self.config.n_critics, n_quantiles=self.config.n_quantiles,
        ).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        self.critic_target.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.config.critic_learning_rate)
        self.target_entropy = -2.0  # -action_dim, matching SB3's continuous-action default
        self.log_ent_coef = torch.nn.Parameter(
            torch.log(torch.tensor(self.config.initial_entropy, device=self.device)),
        )
        self.ent_coef_optimizer = torch.optim.Adam([self.log_ent_coef], lr=self.config.ent_coef_learning_rate)

        observation_keys = {
            key: tuple(subspace.shape) for key, subspace in observation_space.spaces.items()
        }
        self.replay_buffer = JointReplayBuffer(self.config.buffer_size, self.n_agents, observation_keys)
        self._rng = np.random.default_rng(self.training_seed)

        self.agent_transitions = 0
        self.joint_environment_steps = 0
        self.simulated_seconds = 0.0
        self.gradient_updates = 0
        self.episodes = 0
        self.nan_count = 0
        self.inf_count = 0
        self.next_candidate_transition = self.config.checkpoint_interval_transitions

        self.reward_rms = RunningMeanStd()
        self._return_accumulator = np.zeros(self.n_agents, dtype=np.float64)
        # Raw (unnormalized) per-agent episode reward tracking, for
        # episode_rewards.csv. Independent of reward_rms/_return_accumulator
        # above, which only exist to normalize critic targets.
        self._episode_raw_reward = np.zeros(self.n_agents, dtype=np.float64)
        self._episode_reached = np.zeros(self.n_agents, dtype=bool)
        self._episode_csv_path: Path | None = None

        self._seed_everything()
        self.observations, _ = self.env.reset(seed=self.training_seed)

    def _seed_everything(self):
        random.seed(self.training_seed)
        np.random.seed(self.training_seed)
        torch.manual_seed(self.training_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.training_seed)

    @property
    def actor_frozen(self) -> bool:
        """See MAPPOTrainer.actor_frozen: the same cold-critic-corrupts-warm-actor
        failure mode applies here, and TQC's actor loss has no clipping
        mechanism at all to cushion it, so this guard matters even more."""
        return self.agent_transitions < self.config.critic_warmup_transitions

    def _padded_observation(self, observations, active_ids=None):
        active = set(self.env.agents if active_ids is None else active_ids) & set(observations)
        space = self.env.observation_space(self.agent_ids[0])
        zero = {
            key: np.zeros(subspace.shape, dtype=np.float32)
            for key, subspace in space.spaces.items()
        }
        padded = {
            key: np.stack(
                [
                    np.asarray(observations.get(ac_id, zero)[key], dtype=np.float32)
                    if ac_id in active else zero[key]
                    for ac_id in self.agent_ids
                ]
            )
            for key in zero
        }
        mask = np.asarray(
            [1.0 if ac_id in active else 0.0 for ac_id in self.agent_ids], dtype=np.float32,
        )
        return padded, mask

    @torch.no_grad()
    def _act(self, state, deterministic=False):
        # `state[key]` is already (n_agents, *feature_shape) -- n_agents IS the
        # batch dimension the actor/EntityAttentionExtractor expects, exactly
        # as MAPPOTrainer.collect_rollout treats it. No extra leading dim.
        tensor_obs = numpy_obs_to_torch(state, self.device)
        return self.actor(tensor_obs, deterministic=deterministic).cpu().numpy()

    def collect_step(self) -> None:
        state, active_mask = self._padded_observation(self.observations)
        actions_np = self._act(state, deterministic=False)
        active_indices = np.flatnonzero(active_mask)
        actions_dict = {self.agent_ids[index]: actions_np[index] for index in active_indices}

        sim_time_before = float(self.env.sim_time)
        next_observations, rewards_dict, terminated_dict, truncated_dict, _ = self.env.step(actions_dict)
        self.joint_environment_steps += 1
        self.simulated_seconds += float(self.env.sim_time) - sim_time_before

        rewards = np.zeros(self.n_agents, dtype=np.float32)
        terminated = np.zeros(self.n_agents, dtype=np.float32)
        truncated = np.zeros(self.n_agents, dtype=np.float32)
        for index in active_indices:
            ac_id = self.agent_ids[index]
            rewards[index] = float(rewards_dict[ac_id])
            terminated[index] = float(terminated_dict[ac_id])
            truncated[index] = float(truncated_dict[ac_id])
            self._episode_raw_reward[index] += rewards[index]
            if terminated_dict[ac_id]:
                self._episode_reached[index] = True

        if self.config.normalize_rewards:
            done_mask = np.maximum(terminated, truncated) > 0.5
            self._return_accumulator = self._return_accumulator * self.config.gamma + rewards
            self.reward_rms.update(self._return_accumulator[active_indices])
            self._return_accumulator[done_mask] = 0.0
            scale = np.sqrt(self.reward_rms.var + 1e-8)
            rewards = np.clip(
                rewards / scale, -self.config.reward_clip, self.config.reward_clip
            ).astype(np.float32)

        bootstrap_ids = set(self.env.agents) | {
            ac_id for ac_id in actions_dict
            if truncated_dict[ac_id] and not terminated_dict[ac_id]
        }
        live_next = {
            ac_id: next_observations[ac_id] for ac_id in bootstrap_ids if ac_id in next_observations
        }
        next_state, next_mask = self._padded_observation(live_next, active_ids=bootstrap_ids)

        actions_full = np.zeros((self.n_agents, 2), dtype=np.float32)
        actions_full[active_indices] = actions_np[active_indices]
        self.replay_buffer.add(
            local_obs=state, next_local_obs=next_state, actions=actions_full,
            rewards=rewards, terminated=terminated,
            active_mask=active_mask, next_active_mask=next_mask,
        )
        transitions = int(active_mask.sum())
        self.agent_transitions += transitions
        self.observations = next_observations
        if not self.env.agents:
            self._flush_episode_rewards()
            self.episodes += 1
            self.observations, _ = self.env.reset()

    def _flush_episode_rewards(self) -> None:
        """Append this episode's raw (unnormalized) per-agent reward totals
        to episode_rewards.csv, then reset the accumulator for the next
        episode. No-op outside train() (self._episode_csv_path unset)."""
        if self._episode_csv_path is not None:
            is_new = not self._episode_csv_path.exists()
            with self._episode_csv_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                if is_new:
                    writer.writerow([
                        "episode", "aircraft_id", "episode_reward", "reached",
                        "agent_transitions_at_end", "joint_environment_steps_at_end",
                    ])
                for index, ac_id in enumerate(self.agent_ids):
                    writer.writerow([
                        self.episodes, ac_id, float(self._episode_raw_reward[index]),
                        int(self._episode_reached[index]),
                        self.agent_transitions, self.joint_environment_steps,
                    ])
        self._episode_raw_reward[:] = 0.0
        self._episode_reached[:] = False

    def _isolated_actor_loss(
        self, batch: dict, actions_pi: torch.Tensor, log_prob: torch.Tensor,
        active_mask: torch.Tensor, ent_coef: torch.Tensor,
    ) -> torch.Tensor:
        """Per-agent actor loss with cross-agent gradient isolation.

        The critic conditions Q_i on the FULL joint action (all 10 slots), and
        every slot is produced by the SAME shared actor. Feeding one jointly
        gradient-attached action tensor into the critic means
        d(Q_i)/d(theta) picks up d(Q_i)/d(a_j) * d(a_j)/d(theta) for every
        j != i -- noise about how agent j's action affects agent i's value,
        routed into the very same weights that produce agent j's OWN action
        from agent j's OWN observation. Only d(Q_i)/d(a_i) is the correct
        per-agent policy-gradient signal (matches MADDPG: agent i's loss only
        differentiates through a_i, other agents' actions are treated as
        given data). Built as one batched critic pass: for "ego" index i,
        every action slot is the detached joint sample except slot i.
        """
        batch_size, n_agents = self.config.batch_size, self.n_agents
        actions_pi_batch = actions_pi.reshape(batch_size, n_agents, 2)
        actions_pi_detached = actions_pi_batch.detach()

        ego_eye = torch.eye(n_agents, device=self.device, dtype=torch.bool).view(n_agents, 1, n_agents, 1)
        ego_joint_actions = torch.where(
            ego_eye, actions_pi_batch.unsqueeze(0), actions_pi_detached.unsqueeze(0),
        )  # (n_agents, batch, n_agents, 2) -- gradient only on the diagonal slot

        mega = n_agents * batch_size
        mega_actions = ego_joint_actions.reshape(mega, n_agents, 2)
        mega_local_obs = {
            key: value.unsqueeze(0).expand(n_agents, *value.shape).reshape(mega, *value.shape[1:])
            for key, value in batch["local_obs"].items()
        }
        mega_active_mask = active_mask.unsqueeze(0).expand(n_agents, -1, -1).reshape(mega, n_agents)

        mega_quantiles = self.critic(mega_local_obs, mega_actions, mega_active_mask)
        ego_indices = torch.arange(n_agents, device=self.device).repeat_interleave(batch_size)
        row_indices = torch.arange(mega, device=self.device)
        own_quantiles = mega_quantiles[row_indices, ego_indices]  # (mega, n_critics, n_quantiles)
        q_pi_own = own_quantiles.reshape(mega, -1).mean(dim=1, keepdim=True)

        # Reorder to the same ego-major (i*batch_size + b) layout as q_pi_own.
        own_active = active_mask.transpose(0, 1).reshape(-1) > 0.5
        own_log_prob = log_prob.reshape(batch_size, n_agents, 1).transpose(0, 1).reshape(-1, 1)

        per_agent_actor_loss = (ent_coef * own_log_prob - q_pi_own)[own_active]
        return per_agent_actor_loss.mean()

    def gradient_step(self) -> dict[str, float]:
        batch = self.replay_buffer.sample(self.config.batch_size, self._rng, self.device)
        active_mask = batch["active_mask"]
        flat_active = active_mask.reshape(-1) > 0.5

        def flatten(tensor):
            return tensor.reshape(-1, *tensor.shape[2:])

        local_obs = {key: flatten(value) for key, value in batch["local_obs"].items()}
        next_local_obs = {key: flatten(value) for key, value in batch["next_local_obs"].items()}
        actions = flatten(batch["actions"])
        rewards = batch["rewards"].reshape(-1, 1)
        terminated = batch["terminated"].reshape(-1, 1)

        ent_coef = torch.exp(self.log_ent_coef.detach())

        actions_pi, log_prob = self.actor.action_log_prob(local_obs)
        log_prob = log_prob.reshape(-1, 1)

        ent_coef_loss = -(
            self.log_ent_coef * (log_prob.detach() + self.target_entropy)[flat_active]
        ).mean()
        self.ent_coef_optimizer.zero_grad(set_to_none=True)
        ent_coef_loss.backward()
        self.ent_coef_optimizer.step()

        with torch.no_grad():
            next_actions, next_log_prob = self.actor.action_log_prob(next_local_obs)
            next_actions = next_actions.reshape(self.config.batch_size, self.n_agents, 2)
            next_log_prob = next_log_prob.reshape(self.config.batch_size, self.n_agents, 1)
            next_quantiles = self.critic_target(batch["next_local_obs"], next_actions, batch["next_active_mask"])
            batch_n_agents = next_quantiles.shape[0] * next_quantiles.shape[1]
            flat_next_quantiles = next_quantiles.reshape(batch_n_agents, -1)
            n_target_quantiles = flat_next_quantiles.shape[1] - (
                self.config.top_quantiles_to_drop_per_net * self.config.n_critics
            )
            sorted_next, _ = torch.sort(flat_next_quantiles, dim=1)
            sorted_next = sorted_next[:, :n_target_quantiles]
            target = sorted_next - ent_coef * next_log_prob.reshape(-1, 1)
            target = rewards + (1.0 - terminated) * self.config.gamma * target
            target = target.unsqueeze(1)  # (B*N, 1, n_target_quantiles)

        current_quantiles = self.critic(batch["local_obs"], batch["actions"], active_mask)
        current_flat = current_quantiles.reshape(batch_n_agents, self.config.n_critics, self.config.n_quantiles)
        per_sample_loss = quantile_huber_loss(
            current_flat[flat_active], target[flat_active], sum_over_quantiles=False
        )
        critic_loss = per_sample_loss
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss = torch.tensor(0.0, device=self.device)
        update_actor = (not self.actor_frozen) and (self.gradient_updates % self.config.actor_update_delay == 0)
        if update_actor:
            actor_loss = self._isolated_actor_loss(batch, actions_pi, log_prob, active_mask, ent_coef)
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()

        if self.gradient_updates % self.config.target_update_interval == 0:
            with torch.no_grad():
                for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
                    target_param.mul_(1.0 - self.config.tau).add_(self.config.tau * param)

        self.gradient_updates += 1
        finite = bool(torch.isfinite(critic_loss).all() and torch.isfinite(actor_loss).all())
        if not finite:
            if torch.isnan(critic_loss).any() or torch.isnan(actor_loss).any():
                self.nan_count += 1
            if torch.isinf(critic_loss).any() or torch.isinf(actor_loss).any():
                self.inf_count += 1

        return {
            "critic_loss": float(critic_loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "actor_updated": bool(update_actor),
            "entropy_coefficient": float(ent_coef.item()),
            "actor_frozen": float(self.actor_frozen),
            "nan_count": self.nan_count,
            "inf_count": self.inf_count,
        }

    def train(self, transition_budget: int, run_dir: str | Path) -> dict:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        candidates_dir = run_dir / "candidates"
        candidates_dir.mkdir(parents=True, exist_ok=True)
        self._episode_csv_path = run_dir / "episode_rewards.csv"
        self.save(candidates_dir / "step_000000_warmstart.pt")
        started = time.perf_counter()
        history = []
        last_metrics = {}
        # Windowed accumulators for the print/log interval below. A single
        # last-gradient-step snapshot is misleading for actor_loss: it is only
        # computed on 1-in-actor_update_delay gradient steps, and the log
        # interval (every 50 joint steps) is a multiple of the default
        # actor_update_delay (5), so gradient_updates % actor_update_delay
        # lands on the same fixed residue at every single print once
        # collect/gradient stepping is 1:1 -- meaning a raw last-step snapshot
        # can print actor_loss=0.0 for an entire run even while the actor is
        # training normally on the un-printed steps in between.
        window_critic_loss_sum = 0.0
        window_critic_loss_count = 0
        window_actor_loss_sum = 0.0
        window_actor_loss_count = 0
        while self.agent_transitions < transition_budget:
            self.collect_step()
            if len(self.replay_buffer) * self.n_agents >= self.config.learning_starts and self.agent_transitions >= self.config.learning_starts:
                last_metrics = self.gradient_step()
                window_critic_loss_sum += last_metrics["critic_loss"]
                window_critic_loss_count += 1
                if last_metrics["actor_updated"]:
                    window_actor_loss_sum += last_metrics["actor_loss"]
                    window_actor_loss_count += 1
            elapsed = time.perf_counter() - started
            rate = self.agent_transitions / max(elapsed, 1e-9)
            mean_critic_loss = (
                window_critic_loss_sum / window_critic_loss_count
                if window_critic_loss_count else float("nan")
            )
            mean_actor_loss = (
                window_actor_loss_sum / window_actor_loss_count
                if window_actor_loss_count else float("nan")
            )
            row = {
                "joint_environment_steps": self.joint_environment_steps,
                "agent_transitions": self.agent_transitions,
                "simulated_seconds": self.simulated_seconds,
                "episodes": self.episodes,
                "gradient_updates": self.gradient_updates,
                "elapsed_s": elapsed,
                "transitions_per_s": rate,
                **last_metrics,
                "critic_loss_window_mean": mean_critic_loss,
                "actor_loss_window_mean": mean_actor_loss,
                "actor_updates_in_window": window_actor_loss_count,
            }
            if self.joint_environment_steps % 50 == 0:
                history.append(row)
                print(
                    f"[MATQC pid={__import__('os').getpid()}] joint_steps={self.joint_environment_steps} "
                    f"transitions={self.agent_transitions}/{transition_budget} "
                    f"episodes={self.episodes} rate={rate:.1f}/s "
                    f"critic_loss={mean_critic_loss:.4f} "
                    f"actor_loss={mean_actor_loss:.4f} (n={window_actor_loss_count}) "
                    f"ent_coef={last_metrics.get('entropy_coefficient', float('nan')):.4f} "
                    f"frozen={bool(last_metrics.get('actor_frozen', 1.0))}",
                    flush=True,
                )
                self.save(run_dir / "latest.pt")
                (run_dir / "training_progress.json").write_text(
                    json.dumps(row, indent=2) + "\n", encoding="utf-8"
                )
                window_critic_loss_sum = 0.0
                window_critic_loss_count = 0
                window_actor_loss_sum = 0.0
                window_actor_loss_count = 0
            while self.agent_transitions >= self.next_candidate_transition:
                self.save(candidates_dir / f"step_{self.next_candidate_transition:06d}.pt")
                self.next_candidate_transition += self.config.checkpoint_interval_transitions
        summary = {
            "algorithm": "matqc",
            "requested_agent_transition_budget": transition_budget,
            "actual_agent_transitions": self.agent_transitions,
            "joint_environment_steps": self.joint_environment_steps,
            "simulated_seconds": self.simulated_seconds,
            "episodes": self.episodes,
            "gradient_updates": self.gradient_updates,
            "elapsed_s": time.perf_counter() - started,
            "training_seed": self.training_seed,
            "seed_42_used": False,
            "config": asdict(self.config),
            "transfer_report": self.transfer_report,
            "nan_count": self.nan_count,
            "inf_count": self.inf_count,
            "candidate_checkpoints": [str(path) for path in sorted(candidates_dir.glob("*.pt"))],
            "history": history,
        }
        self.save(run_dir / "final.pt")
        (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    def save(self, path: str | Path):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
                "log_ent_coef": self.log_ent_coef.detach().cpu(),
                "config": asdict(self.config),
                "training_seed": self.training_seed,
                "agent_transitions": self.agent_transitions,
                "joint_environment_steps": self.joint_environment_steps,
                "simulated_seconds": self.simulated_seconds,
                "gradient_updates": self.gradient_updates,
                "episodes": self.episodes,
                "transfer_report": self.transfer_report,
            },
            Path(path),
        )

    def load(self, path: str | Path):
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"], strict=True)
        self.critic.load_state_dict(checkpoint["critic"], strict=True)
        self.critic_target.load_state_dict(checkpoint["critic_target"], strict=True)
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        with torch.no_grad():
            self.log_ent_coef.copy_(checkpoint["log_ent_coef"].to(self.device))
        self.agent_transitions = int(checkpoint["agent_transitions"])
        self.joint_environment_steps = int(checkpoint.get("joint_environment_steps", 0))
        self.simulated_seconds = float(checkpoint.get("simulated_seconds", 0.0))
        self.gradient_updates = int(checkpoint["gradient_updates"])
        self.episodes = int(checkpoint["episodes"])
        interval = self.config.checkpoint_interval_transitions
        self.next_candidate_transition = ((self.agent_transitions // interval) + 1) * interval
        return checkpoint
