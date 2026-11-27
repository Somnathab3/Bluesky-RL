"""MAPPO with a shared C2 actor and a fresh centralized set critic."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from competition_agent.multiagent.env import MultiAgentMarginEnv
from competition_agent.multiagent.networks import (
    CentralizedValueCritic,
    SharedPPOActor,
    numpy_obs_to_torch,
)


@dataclass
class MAPPOConfig:
    gamma: float = 0.995
    gae_lambda: float = 0.95
    actor_learning_rate: float = 2.5e-4
    critic_learning_rate: float = 3.0e-4
    clip_range: float = 0.15
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 6
    rollout_steps: int = 512
    minibatch_timesteps: int = 32
    team_reward_mix: float = 0.0
    checkpoint_interval_transitions: int = 25_000
    # Stabilization added after the 250k pilot showed monotonic safety
    # degradation (see reports/MULTI_AGENT_CTDE_AUDIT.md post-training update):
    critic_warmup_transitions: int = 20_000  # actor frozen; only critic trains
    target_kl: float | None = 0.02  # SB3-style early epoch stop (1.5x threshold)
    normalize_rewards: bool = True
    reward_clip: float = 10.0


class RunningMeanStd:
    """Welford-style running mean/variance, mirroring SB3 VecNormalize's estimator."""

    def __init__(self, eps: float = 1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = eps

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        if values.size == 0:
            return
        batch_mean = values.mean()
        batch_var = values.var()
        batch_count = values.size
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        self.mean += delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * self.count * batch_count / total_count
        self.var = m2 / total_count
        self.count = total_count


class JointRolloutBuffer:
    """Synchronized padded rollouts; padding is always paired with active_mask."""

    FIELDS = (
        "local_obs", "global_state", "actions", "rewards", "values", "log_probs",
        "terminated", "truncated", "active_mask",
    )

    def __init__(self):
        self.local_obs = []
        self.global_state = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.next_values = []
        self.log_probs = []
        self.terminated = []
        self.truncated = []
        self.active_mask = []

    def add(
        self, *, local_obs, global_state, actions, rewards, values, next_values,
        log_probs, terminated, truncated, active_mask,
    ):
        self.local_obs.append(local_obs)
        self.global_state.append(global_state)
        self.actions.append(actions)
        self.rewards.append(rewards)
        self.values.append(values)
        self.next_values.append(next_values)
        self.log_probs.append(log_probs)
        self.terminated.append(terminated)
        self.truncated.append(truncated)
        self.active_mask.append(active_mask)

    def __len__(self):
        return len(self.actions)

    def tensors(self, device) -> dict:
        data = {
            "local_obs": {
                key: torch.as_tensor(
                    np.stack([step[key] for step in self.local_obs]),
                    dtype=torch.float32,
                    device=device,
                )
                for key in self.local_obs[0]
            },
            "global_state": {
                key: torch.as_tensor(
                    np.stack([step[key] for step in self.global_state]),
                    dtype=torch.float32,
                    device=device,
                )
                for key in self.global_state[0]
            },
        }
        for name in (
            "actions", "rewards", "values", "next_values", "log_probs",
            "terminated", "truncated", "active_mask",
        ):
            data[name] = torch.as_tensor(
                np.stack(getattr(self, name)), dtype=torch.float32, device=device
            )
        return data


def compute_masked_gae(data: dict, config: MAPPOConfig):
    rewards = data["rewards"]
    values = data["values"]
    next_values = data["next_values"]
    terminated = data["terminated"]
    done = torch.maximum(terminated, data["truncated"])
    active = data["active_mask"]
    advantages = torch.zeros_like(rewards)
    running = torch.zeros(rewards.shape[1], device=rewards.device)
    for step in reversed(range(rewards.shape[0])):
        bootstrap = 1.0 - terminated[step]
        delta = rewards[step] + config.gamma * next_values[step] * bootstrap - values[step]
        running = delta + config.gamma * config.gae_lambda * (1.0 - done[step]) * running
        running = running * active[step]
        advantages[step] = running
    returns = (advantages + values) * active
    return advantages, returns


class MAPPOTrainer:
    def __init__(
        self,
        env: MultiAgentMarginEnv,
        warmstart_checkpoint: str | Path,
        config: MAPPOConfig | None = None,
        device: str = "auto",
        training_seed: int = 12345,
    ):
        if training_seed == 42:
            raise ValueError("seed 42 is reserved for final reporting")
        self.env = env
        self.config = config or MAPPOConfig()
        self.training_seed = int(training_seed)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.agent_ids = list(env.possible_agents)
        self.n_agents = len(self.agent_ids)
        observation_space = env.observation_space(self.agent_ids[0])
        self._seed_everything()
        self.actor = SharedPPOActor(observation_space).to(self.device)
        self.transfer_report = self.actor.load_ppo_c2(
            warmstart_checkpoint, device=str(self.device)
        )
        self._seed_everything()
        self.critic = CentralizedValueCritic(observation_space).to(self.device)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.config.actor_learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=self.config.critic_learning_rate
        )
        self.agent_transitions = 0
        self.joint_environment_steps = 0
        self.simulated_seconds = 0.0
        self.updates = 0
        self.episodes = 0
        self.next_candidate_transition = self.config.checkpoint_interval_transitions
        self.reward_rms = RunningMeanStd()
        self._return_accumulator = np.zeros(self.n_agents, dtype=np.float64)
        self._seed_everything()
        self.observations, _ = self.env.reset(seed=self.training_seed)

    @property
    def actor_frozen(self) -> bool:
        """True during the initial critic warm-up, before the fresh critic has
        calibrated to the (already-competent) warm-started actor. Freezing the
        actor here prevents early PPO updates from being driven by essentially
        random value estimates -- the same failure mode
        ``StageWarmupCallback`` guards against for single-agent off-policy
        curriculum handoffs elsewhere in this repo.
        """
        return self.agent_transitions < self.config.critic_warmup_transitions

    def _seed_everything(self):
        random.seed(self.training_seed)
        np.random.seed(self.training_seed)
        torch.manual_seed(self.training_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.training_seed)

    def _padded_observation(
        self, observations, active_ids=None
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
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
            [1.0 if ac_id in active else 0.0 for ac_id in self.agent_ids],
            dtype=np.float32,
        )
        return padded, mask

    @torch.no_grad()
    def _critic_values(self, state, mask):
        if mask.sum() == 0:
            return np.zeros(self.n_agents, dtype=np.float32)
        tensor_state = {
            key: torch.as_tensor(value[None], dtype=torch.float32, device=self.device)
            for key, value in state.items()
        }
        tensor_mask = torch.as_tensor(mask[None], dtype=torch.float32, device=self.device)
        return self.critic(tensor_state, tensor_mask)[0].cpu().numpy()

    def collect_rollout(self, remaining_budget: int) -> JointRolloutBuffer:
        buffer = JointRolloutBuffer()
        while len(buffer) < self.config.rollout_steps and remaining_budget > 0:
            state, active_mask = self._padded_observation(self.observations)
            active_indices = np.flatnonzero(active_mask)
            local_batch = {
                key: value[active_indices] for key, value in state.items()
            }
            with torch.no_grad():
                raw_actions, active_log_probs = self.actor.act(
                    numpy_obs_to_torch(local_batch, self.device), deterministic=False
                )
            raw_actions_np = raw_actions.cpu().numpy()
            actions_dict = {
                self.agent_ids[index]: raw_actions_np[position]
                for position, index in enumerate(active_indices)
            }
            values = self._critic_values(state, active_mask)
            sim_time_before = float(self.env.sim_time)
            next_observations, rewards_dict, terminated_dict, truncated_dict, _ = self.env.step(actions_dict)
            self.joint_environment_steps += 1
            self.simulated_seconds += float(self.env.sim_time) - sim_time_before
            actions = np.zeros((self.n_agents, 2), dtype=np.float32)
            rewards = np.zeros(self.n_agents, dtype=np.float32)
            terminated = np.zeros(self.n_agents, dtype=np.float32)
            truncated = np.zeros(self.n_agents, dtype=np.float32)
            log_probs = np.zeros(self.n_agents, dtype=np.float32)
            for position, index in enumerate(active_indices):
                ac_id = self.agent_ids[index]
                actions[index] = raw_actions_np[position]
                rewards[index] = float(rewards_dict[ac_id])
                terminated[index] = float(terminated_dict[ac_id])
                truncated[index] = float(truncated_dict[ac_id])
                log_probs[index] = float(active_log_probs[position].cpu())
            team_mean = float(rewards[active_indices].mean())
            mix = self.config.team_reward_mix
            rewards[active_indices] = (
                (1.0 - mix) * rewards[active_indices] + mix * team_mean
            )

            if self.config.normalize_rewards:
                done_mask = np.maximum(terminated, truncated) > 0.5
                self._return_accumulator = (
                    self._return_accumulator * self.config.gamma + rewards
                )
                self.reward_rms.update(self._return_accumulator[active_indices])
                self._return_accumulator[done_mask] = 0.0
                scale = np.sqrt(self.reward_rms.var + 1e-8)
                rewards = np.clip(
                    rewards / scale, -self.config.reward_clip, self.config.reward_clip
                ).astype(np.float32)

            # The parallel step returns final observations for terminated
            # aircraft too. Only currently live aircraft belong to S_{t+1}.
            bootstrap_ids = set(self.env.agents) | {
                ac_id for ac_id in actions_dict
                if truncated_dict[ac_id] and not terminated_dict[ac_id]
            }
            live_next = {
                ac_id: next_observations[ac_id]
                for ac_id in bootstrap_ids
                if ac_id in next_observations
            }
            next_state, next_mask = self._padded_observation(
                live_next, active_ids=bootstrap_ids
            )
            next_values = self._critic_values(next_state, next_mask)
            buffer.add(
                local_obs=state,
                global_state=state,
                actions=actions,
                rewards=rewards,
                values=values,
                next_values=next_values,
                log_probs=log_probs,
                terminated=terminated,
                truncated=truncated,
                active_mask=active_mask,
            )
            transitions = int(active_mask.sum())
            self.agent_transitions += transitions
            remaining_budget -= transitions
            self.observations = next_observations
            if not self.env.agents:
                self.episodes += 1
                self.observations, _ = self.env.reset()
        return buffer

    def update(self, buffer: JointRolloutBuffer) -> dict[str, float]:
        data = buffer.tensors(self.device)
        advantages, returns = compute_masked_gae(data, self.config)
        active_advantages = advantages[data["active_mask"] > 0.5]
        advantages = (advantages - active_advantages.mean()) / (
            active_advantages.std(unbiased=False) + 1e-8
        )
        time_count = len(buffer)
        frozen = self.actor_frozen
        stats = {
            "policy_loss": [], "value_loss": [], "entropy": [],
            "clip_fraction": [], "approx_kl": [],
        }
        epochs_run = 0
        stop_early = False
        for _ in range(self.config.update_epochs):
            epochs_run += 1
            epoch_kl = []
            permutation = torch.randperm(time_count, device=self.device)
            for start in range(0, time_count, self.config.minibatch_timesteps):
                indices = permutation[start : start + self.config.minibatch_timesteps]
                mask = data["active_mask"][indices]
                flat_mask = mask.reshape(-1) > 0.5
                local_obs = {
                    key: value[indices].reshape(-1, *value.shape[2:])[flat_mask]
                    for key, value in data["local_obs"].items()
                }
                actions = data["actions"][indices].reshape(-1, 2)[flat_mask]
                old_log_probs = data["log_probs"][indices].reshape(-1)[flat_mask]
                batch_advantages = advantages[indices].reshape(-1)[flat_mask]
                new_log_probs, entropy = self.actor.evaluate_actions(local_obs, actions)
                log_ratio = new_log_probs - old_log_probs
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    # SB3's k3 approximate-KL estimator (http://joschu.net/blog/kl-approx.html).
                    approx_kl = float(torch.mean((torch.exp(log_ratio) - 1) - log_ratio))
                unclipped = ratio * batch_advantages
                clipped = torch.clamp(
                    ratio, 1.0 - self.config.clip_range, 1.0 + self.config.clip_range
                ) * batch_advantages
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                actor_loss = policy_loss - self.config.entropy_coef * entropy.mean()
                if not frozen:
                    self.actor_optimizer.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.actor.parameters(), self.config.max_grad_norm
                    )
                    self.actor_optimizer.step()

                batch_state = {
                    key: value[indices] for key, value in data["global_state"].items()
                }
                predicted_values = self.critic(batch_state, mask)
                value_loss = F.mse_loss(
                    predicted_values[mask > 0.5], returns[indices][mask > 0.5]
                )
                self.critic_optimizer.zero_grad(set_to_none=True)
                (self.config.value_coef * value_loss).backward()
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), self.config.max_grad_norm
                )
                self.critic_optimizer.step()

                stats["policy_loss"].append(float(policy_loss.detach()))
                stats["value_loss"].append(float(value_loss.detach()))
                stats["entropy"].append(float(entropy.mean().detach()))
                stats["approx_kl"].append(approx_kl)
                stats["clip_fraction"].append(
                    float((torch.abs(ratio - 1.0) > self.config.clip_range).float().mean())
                )
                epoch_kl.append(approx_kl)
            # SB3-style early stop: once actor updates start pushing the policy
            # too far in a single PPO update (large mean approx-KL over an
            # epoch), stop consuming further epochs of this same batch rather
            # than continuing to overfit/drift on stale advantage estimates.
            if (
                not frozen
                and self.config.target_kl is not None
                and float(np.mean(epoch_kl)) > 1.5 * self.config.target_kl
            ):
                stop_early = True
                break
        self.updates += 1
        result = {key: float(np.mean(values)) for key, values in stats.items()}
        result["actor_frozen"] = float(frozen)
        result["epochs_run"] = float(epochs_run)
        result["stopped_early_for_kl"] = float(stop_early)
        return result

    def train(self, transition_budget: int, run_dir: str | Path) -> dict:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        candidates_dir = run_dir / "candidates"
        candidates_dir.mkdir(parents=True, exist_ok=True)
        if self.agent_transitions == 0:
            self.save(candidates_dir / "step_000000_warmstart.pt")
        started = time.perf_counter()
        history = []
        while self.agent_transitions < transition_budget:
            buffer = self.collect_rollout(transition_budget - self.agent_transitions)
            metrics = self.update(buffer)
            elapsed = time.perf_counter() - started
            rate = self.agent_transitions / max(elapsed, 1e-9)
            eta = max(transition_budget - self.agent_transitions, 0) / max(rate, 1e-9)
            row = {
                "update": self.updates,
                "agent_transitions": self.agent_transitions,
                "joint_environment_steps": self.joint_environment_steps,
                "simulated_seconds": self.simulated_seconds,
                "episodes": self.episodes,
                "elapsed_s": elapsed,
                "eta_s": eta,
                "transitions_per_s": rate,
                **metrics,
            }
            history.append(row)
            print(
                f"[MAPPO pid={__import__('os').getpid()}] update={self.updates} "
                f"transitions={self.agent_transitions}/{transition_budget} "
                f"joint_steps={self.joint_environment_steps} sim_s={self.simulated_seconds:.0f} "
                f"episodes={self.episodes} rate={rate:.1f}/s eta={eta:.1f}s "
                f"pi={metrics['policy_loss']:.4f} vf={metrics['value_loss']:.4f} "
                f"kl={metrics['approx_kl']:.4f} epochs={int(metrics['epochs_run'])} "
                f"frozen={bool(metrics['actor_frozen'])}",
                flush=True,
            )
            self.save(run_dir / "latest.pt")
            while self.agent_transitions >= self.next_candidate_transition:
                self.save(
                    candidates_dir
                    / f"step_{self.next_candidate_transition:06d}.pt"
                )
                self.next_candidate_transition += self.config.checkpoint_interval_transitions
            (run_dir / "training_progress.json").write_text(
                json.dumps(row, indent=2) + "\n", encoding="utf-8"
            )
        summary = {
            "algorithm": "mappo",
            "requested_agent_transition_budget": transition_budget,
            "actual_agent_transitions": self.agent_transitions,
            "joint_environment_steps": self.joint_environment_steps,
            "simulated_seconds": self.simulated_seconds,
            "episodes": self.episodes,
            "updates": self.updates,
            "elapsed_s": time.perf_counter() - started,
            "training_seed": self.training_seed,
            "seed_42_used": False,
            "config": asdict(self.config),
            "transfer_report": self.transfer_report,
            "candidate_checkpoints": [
                str(path) for path in sorted(candidates_dir.glob("*.pt"))
            ],
            "history": history,
        }
        self.save(run_dir / "final.pt")
        (run_dir / "training_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary

    def save(self, path: str | Path):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
                "config": asdict(self.config),
                "training_seed": self.training_seed,
                "agent_transitions": self.agent_transitions,
                "joint_environment_steps": self.joint_environment_steps,
                "simulated_seconds": self.simulated_seconds,
                "updates": self.updates,
                "episodes": self.episodes,
                "transfer_report": self.transfer_report,
            },
            Path(path),
        )

    def load(self, path: str | Path):
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"], strict=True)
        self.critic.load_state_dict(checkpoint["critic"], strict=True)
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.agent_transitions = int(checkpoint["agent_transitions"])
        self.joint_environment_steps = int(checkpoint.get("joint_environment_steps", 0))
        self.simulated_seconds = float(checkpoint.get("simulated_seconds", 0.0))
        self.updates = int(checkpoint["updates"])
        self.episodes = int(checkpoint["episodes"])
        interval = self.config.checkpoint_interval_transitions
        self.next_candidate_transition = (
            (self.agent_transitions // interval) + 1
        ) * interval
        return checkpoint
