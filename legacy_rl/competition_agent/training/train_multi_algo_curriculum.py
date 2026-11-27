"""Multi-Algorithm Fixed Curriculum Pipeline for AI4REAL-NET.

Implements the shared fixed 2.1M C0 -> C1 -> C1.5 -> C2 curriculum for PPO, SAC,
TD3, TD7, CrossQ, and TQC.

Curriculum Structure & Fixed Budgets:
  C0  -- 0 intruders, 0 obstacles   -- 100,000 steps (learn basic navigation)
  C1  -- 0 intruders, 5 obstacles   -- 500,000 steps (learn obstacle avoidance)
  C1.5-- 4 intruders, 5 obstacles   -- 500,000 steps (learn moderate traffic avoidance)
  C2  -- 10 intruders, 5 obstacles  -- 1,000,000 steps (learn full competition)

Key Features & 12-Environment Scaling:
1. High-Throughput 12-Environment Scaling:
   Scales gradient_steps dynamically with n_envs (e.g. gradient_steps = 192 for 12 envs)
   across SAC/TD3, uses the stable SB3-Contrib default of one update for TQC/CrossQ,
   and adjusts PPO rollout size cleanly.
2. Sequential Multi-Algorithm Execution Support:
   Supports --algo all or comma-separated selections and runs them sequentially.
3. Periodic Evaluation & Matched best.zip / vecnorm.pkl Checkpointing:
   Evaluates policy every 25k-50k steps during fixed stage training. Saves matched best.zip
   and vecnorm.pkl when a new high CDR score is achieved. Final state at stage completion
   is archived as final.zip and final_vecnorm.pkl so best.zip and vecnorm.pkl are never overwritten.
4. Preserved VecNormalize Statistics Across Handoffs:
   Loads previous stage vecnorm.pkl using VecNormalize.load() so running reward/obs statistics
   are preserved seamlessly across stage handoffs without distribution shifts.
5. Overrides & Safety Locks for Old Checkpoints:
   Explicitly enforces train_freq=(64, "step"), dynamic gradient_steps (192 for 12 envs), batch_size=256,
   and learning_starts=0 when loading any checkpoint.
6. Stage-Local Warm-Up Callback (Fixes the 105k SB3 trap):
   Uses transferred policy pi for stage exploration while StageWarmupCallback sets gradient_steps = 0
   for initial warm-up transitions to populate fresh replay buffer before updates resume.
7. Consistent Maximum-Entropy Initialization & Handoff Reset:
   Uses ent_coef="auto_0.1" and resets alpha plus its optimizer on curriculum handoffs.
8. Benchmark Seed Isolation:
   Uses a non-42 training seed and rejects seed 42, which is reserved for final evaluation.

Usage:
    uv run python -m competition_agent.training.train_multi_algo_curriculum --algo sac [--n-envs 12]
    uv run python -m competition_agent.training.train_multi_algo_curriculum --algo all [--n-envs 12]
    uv run python -m competition_agent.training.train_multi_algo_curriculum --algo sac,ppo,td3 [--n-envs 12]
    uv run python -m competition_agent.training.train_multi_algo_curriculum --algo td7 [--n-envs 12]
    uv run python -m competition_agent.training.train_multi_algo_curriculum --algo crossq [--n-envs 12]
    uv run python -m competition_agent.training.train_multi_algo_curriculum --algo tqc [--n-envs 12]
    uv run python -m competition_agent.training.train_multi_algo_curriculum --smoke-test
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO, SAC, TD3
from sb3_contrib import CrossQ, TQC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecNormalize,
    unwrap_vec_normalize,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit

import bluesky_gym
from competition_agent.models.entity_attention import EntityAttentionExtractor
from competition_agent.curriculum.config import (
    DEFAULT_TRAINING_SEED,
    EXISTING_CURRICULUM_SCHEDULE,
    FINAL_BENCHMARK_SEED,
    OFF_POLICY_STAGE_WARMUP_STEPS,
    SB3_CONTRIB_GRADIENT_STEPS,
    SB3_CONTRIB_INITIAL_ENTROPY,
    TOTAL_CURRICULUM_TIMESTEPS,
    C2_HARD_STAGE,
    RewardConfig,
    TD7Config,
)
from competition_agent.curriculum.margin_reward import MarginRewardEnv
from competition_agent.curriculum.hard_scenarios import (
    C2HardScenarioGenerator,
    HARD_EVAL_MIX,
    ScenarioTypeInfoWrapper,
)
from competition_agent.logging.csv_logger import TelemetryCallback
from competition_agent.algorithms.td7 import TD7
from competition_agent.env.flatten_observation import (
    FixedDictFlattenObservation,
    flatten_dict_observation,
)

bluesky_gym.register_envs()
SEED = DEFAULT_TRAINING_SEED

STAGES = [dict(stage) for stage in EXISTING_CURRICULUM_SCHEDULE]


def compute_target_grad_steps(n_envs: int) -> int:
    """Dynamically scales gradient_steps with n_envs to preserve UTD ~ 0.25 across SAC/TD3."""
    return max(16, int(64 * (n_envs / 4)))


def algorithm_gradient_steps(algo_name: str, n_envs: int) -> int:
    """Use the validated update rate for each algorithm family."""
    if algo_name in {"crossq", "tqc"}:
        return SB3_CONTRIB_GRADIENT_STEPS
    return compute_target_grad_steps(n_envs)


def validate_training_seed(seed: int) -> int:
    """Keep the final benchmark scenario seed out of every training environment."""
    if seed == FINAL_BENCHMARK_SEED:
        raise ValueError("Training seed 42 is reserved for the final benchmark.")
    return seed


def resolve_stage_warmup_steps(
    algo_name: str, stage_name: str, configured_steps: int, smoke_mode: bool
) -> int:
    """Give fresh TQC/CrossQ replay buffers enough data after a task shift."""
    if algo_name == "tqc" and stage_name == "C2HARD" and not smoke_mode:
        return configured_steps
    if algo_name in {"crossq", "tqc"} and stage_name != "C0" and not smoke_mode:
        return max(configured_steps, OFF_POLICY_STAGE_WARMUP_STEPS)
    return configured_steps


class StageWarmupCallback(BaseCallback):
    """Stage-local buffer warm-up for SB3 off-policy algorithms."""

    def __init__(self, warmup_steps: int, target_gradient_steps: int = 192, verbose: int = 0):
        super().__init__(verbose)
        self.warmup_steps = warmup_steps
        self.target_gradient_steps = target_gradient_steps
        self.start_timesteps = 0

    def _on_training_start(self) -> None:
        self.start_timesteps = self.num_timesteps
        if self.warmup_steps > 0 and hasattr(self.model, "gradient_steps"):
            self.model.gradient_steps = 0
            print(f"  [StageWarmup] Pausing updates for first {self.warmup_steps:,} stage-local transitions...")

    def _on_step(self) -> bool:
        if self.warmup_steps > 0 and hasattr(self.model, "gradient_steps"):
            stage_elapsed = self.num_timesteps - self.start_timesteps
            if self.model.gradient_steps == 0 and stage_elapsed >= self.warmup_steps:
                self.model.gradient_steps = self.target_gradient_steps
                print(f"  [StageWarmup] Warm-up complete at step {self.num_timesteps:,}. Resuming gradient updates (gradient_steps={self.target_gradient_steps}).")
        return True


class ScenarioMixAuditCallback(BaseCallback):
    """Persist completed-episode counts for the C2-HARD training mixture."""

    def __init__(self, output_path: Path, verbose: int = 0):
        super().__init__(verbose)
        self.output_path = output_path
        self.counts = {}

    def _write(self):
        total = sum(self.counts.values())
        payload = {
            "completed_episodes": total,
            "counts": self.counts,
            "shares": {name: count / total for name, count in self.counts.items()} if total else {},
        }
        with open(self.output_path, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)

    def _on_step(self):
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for info, done in zip(infos, dones):
            if done and info.get("scenario_type"):
                category = str(info["scenario_type"])
                self.counts[category] = self.counts.get(category, 0) + 1
        if sum(self.counts.values()) % 100 == 0 and self.counts:
            self._write()
        return True

    def _on_training_end(self):
        self._write()


class PeriodicBestSaveCallback(BaseCallback):
    """Periodically evaluates policy and saves genuine best.zip & vecnorm.pkl based on CDR metrics."""

    def __init__(
        self,
        eval_freq: int,
        n_intruders: int,
        n_obstacles: int,
        reward_cfg: RewardConfig,
        stage_dir: Path,
        n_eval_episodes: int = 30,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.n_intruders = n_intruders
        self.n_obstacles = n_obstacles
        self.reward_cfg = reward_cfg
        self.stage_dir = stage_dir
        self.n_eval_episodes = n_eval_episodes
        self.best_score = -float("inf")
        self.last_eval_step = 0
        self.best_meta = {}
        self.history_path = stage_dir / "development_evaluations.jsonl"

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval_step >= self.eval_freq:
            self.last_eval_step = self.num_timesteps
            metrics = evaluate_development_policy(
                n_intruders=self.n_intruders,
                n_obstacles=self.n_obstacles,
                reward_cfg=self.reward_cfg,
                model=self.model,
                vecnormalize=self.training_env,
                n_episodes=self.n_eval_episodes,
            )
            cr = metrics["completion_rate"]
            mean_int = metrics["mean_intrusion_s"]
            obs_events = metrics["obstacle_events"]
            # CDR Composite Evaluation Score
            score = (cr * 1000.0) - (mean_int * 10.0) - (obs_events * 50.0)
            record = {"timestep": self.num_timesteps, "kpi_score": score, **metrics}
            with open(self.history_path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
            self.model.save(str(self.stage_dir / "latest.zip"))
            if hasattr(self.training_env, "save"):
                self.training_env.save(str(self.stage_dir / "latest_vecnorm.pkl"))
            if isinstance(self.model, TD7):
                self.model.save_internal_checkpoint(str(self.stage_dir / "td7_internal_checkpoint.pt"))
            if score > self.best_score:
                self.best_score = score
                self.best_meta = {
                    "best_eval_step": self.num_timesteps,
                    "eval_score": score,
                    **metrics,
                }
                self.model.save(str(self.stage_dir / "best.zip"))
                if hasattr(self.training_env, "save"):
                    self.training_env.save(str(self.stage_dir / "vecnorm.pkl"))
                print(f"  [PeriodicBestSave] New stage best score: {score:.1f} (Completion={cr*100:.1f}%) -> saved best.zip & vecnorm.pkl")
        return True


class HardeningBestSaveCallback(BaseCallback):
    """Select C2-HARD checkpoints on hard improvement under normal-C2 guardrails."""

    def __init__(self, eval_freq: int, reward_cfg: RewardConfig, stage_dir: Path,
                 n_eval_episodes: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.reward_cfg = reward_cfg
        self.stage_dir = stage_dir
        self.n_eval_episodes = n_eval_episodes
        self.last_eval_step = 0
        self.best_hard_score = -float("inf")
        self.baseline_normal = {}
        self.best_meta = {}
        self.history_path = stage_dir / "development_evaluations.jsonl"

    @staticmethod
    def hard_score(metrics):
        return (
            metrics["completion_rate"] * 1000.0
            - metrics["mean_intrusion_s"] * 10.0
            - metrics["mean_obstacle_s"] * 5.0
            - metrics["mean_sector_outside_s"] * 5.0
            - metrics["mean_stagnation_seconds"] * 0.25
        )

    def _panels(self):
        normal = evaluate_development_policy(
            10, 5, self.reward_cfg, self.model, vecnormalize=self.training_env,
            n_episodes=self.n_eval_episodes, seed=1000,
        )
        hard = evaluate_development_policy(
            10, 5, self.reward_cfg, self.model, vecnormalize=self.training_env,
            n_episodes=self.n_eval_episodes, seed=2000, scenario_mix=HARD_EVAL_MIX,
        )
        return normal, hard

    def _save(self, name: str):
        self.model.save(str(self.stage_dir / f"{name}.zip"))
        self.training_env.save(str(self.stage_dir / (
            "vecnorm.pkl" if name == "best" else f"{name}_vecnorm.pkl"
        )))

    def _on_training_start(self):
        normal, hard = self._panels()
        score = self.hard_score(hard)
        self.baseline_normal = normal
        self.best_hard_score = score
        self.best_meta = {
            "best_eval_step": self.num_timesteps,
            "hard_score": score,
            "normal_metrics": normal,
            "hard_metrics": hard,
            "selected_baseline": True,
        }
        self._save("best")
        with open(self.history_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps({"timestep": self.num_timesteps, "candidate": "baseline",
                                     "hard_score": score, "normal": normal, "hard": hard}) + "\n")
        print(
            f"  [C2HARD baseline] normal completion={normal['completion_rate']*100:.1f}% | "
            f"hard completion={hard['completion_rate']*100:.1f}% | hard score={score:.1f}"
        )

    def _normal_guardrails_pass(self, metrics):
        baseline = self.baseline_normal
        return (
            metrics["completion_rate"] >= baseline["completion_rate"] - 0.01
            and metrics["mean_intrusion_s"] <= baseline["mean_intrusion_s"] + 2.0
            and metrics["mean_obstacle_s"] <= baseline["mean_obstacle_s"] + 2.0
            and metrics["mean_sector_outside_s"] <= baseline["mean_sector_outside_s"] + 1.0
        )

    def _on_step(self):
        if self.num_timesteps - self.last_eval_step < self.eval_freq:
            return True
        self.last_eval_step = self.num_timesteps
        normal, hard = self._panels()
        score = self.hard_score(hard)
        guardrails = self._normal_guardrails_pass(normal)
        improved = guardrails and score > self.best_hard_score
        record = {
            "timestep": self.num_timesteps, "candidate": "fine_tuned",
            "hard_score": score, "normal_guardrails_pass": guardrails,
            "selected": improved, "normal": normal, "hard": hard,
        }
        with open(self.history_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        self._save("latest")
        if improved:
            self.best_hard_score = score
            self.best_meta = {
                "best_eval_step": self.num_timesteps,
                "hard_score": score,
                "normal_metrics": normal,
                "hard_metrics": hard,
                "selected_baseline": False,
            }
            self._save("best")
        print(
            f"  [C2HARD eval] normal={normal['completion_rate']*100:.1f}% | "
            f"hard={hard['completion_rate']*100:.1f}% | score={score:.1f} | "
            f"guardrails={'PASS' if guardrails else 'FAIL'} | selected={improved}"
        )
        return True


class MilestoneCheckpointCallback(BaseCallback):
    """Save recoverable 25/50/75/100% snapshots without affecting selection."""

    def __init__(self, run_dir: Path, global_offset: int, stage_timesteps: int, verbose: int = 0):
        super().__init__(verbose)
        self.run_dir = run_dir / "milestones"
        self.global_offset = global_offset
        self.targets = [target for target in [
            int(TOTAL_CURRICULUM_TIMESTEPS * fraction)
            for fraction in (0.25, 0.50, 0.75, 1.0)
        ] if global_offset < target <= global_offset + stage_timesteps]
        self.saved: set[int] = set()

    def _on_step(self) -> bool:
        global_step = self.global_offset + self.num_timesteps
        for target in self.targets:
            if target not in self.saved and global_step >= target:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                stem = f"step_{target:07d}"
                self.model.save(str(self.run_dir / f"{stem}.zip"))
                if hasattr(self.training_env, "save"):
                    self.training_env.save(str(self.run_dir / f"{stem}_vecnorm.pkl"))
                if isinstance(self.model, TD7):
                    self.model.save_internal_checkpoint(str(self.run_dir / f"{stem}_td7_internal.pt"))
                self.saved.add(target)
        return True


class TrainingMetricsCallback(BaseCallback):
    """Compact common/algorithm-specific optimizer telemetry."""

    FIELDS = [
        "timesteps", "learning_rate", "actor_loss", "critic_loss", "encoder_loss",
        "entropy_coefficient", "mean_replay_priority", "q_target_mean", "q_target_min",
        "q_target_max", "checkpoint_update_count", "batch_norm_running_mean",
        "batch_norm_running_var", "n_quantiles", "dropped_quantiles_per_net",
    ]

    def __init__(self, path: Path, log_freq: int = 1_000):
        super().__init__()
        self.path, self.log_freq, self.last_log = path, log_freq, 0
        self.stream = self.writer = None

    def _on_training_start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = open(self.path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.stream, fieldnames=self.FIELDS)
        self.writer.writeheader()

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_log < self.log_freq:
            return True
        self.last_log = self.num_timesteps
        row = {field: "" for field in self.FIELDS}
        row["timesteps"] = self.num_timesteps
        if isinstance(self.model, TD7):
            row.update(self.model.last_train_metrics)
        else:
            values = getattr(self.model.logger, "name_to_value", {})
            row["learning_rate"] = values.get("train/learning_rate", "")
            row["actor_loss"] = values.get("train/actor_loss", "")
            row["critic_loss"] = values.get("train/critic_loss", "")
            row["entropy_coefficient"] = values.get("train/ent_coef", "")
            if isinstance(self.model, CrossQ):
                bn_modules = [
                    m for m in self.model.policy.modules()
                    if hasattr(m, "running_mean") or hasattr(m, "ra_mean")
                ]
                if bn_modules:
                    means = [getattr(m, "running_mean", getattr(m, "ra_mean", None)) for m in bn_modules]
                    variances = [getattr(m, "running_var", getattr(m, "ra_var", None)) for m in bn_modules]
                    row["batch_norm_running_mean"] = float(th.cat(means).mean())
                    row["batch_norm_running_var"] = float(th.cat(variances).mean())
            elif isinstance(self.model, TQC):
                row["n_quantiles"] = self.model.critic.n_quantiles
                row["dropped_quantiles_per_net"] = self.model.top_quantiles_to_drop_per_net
        self.writer.writerow({field: row.get(field, "") for field in self.FIELDS})
        self.stream.flush()
        return True

    def _on_training_end(self) -> None:
        if self.stream:
            self.stream.close()


#: Residual heading mapping for this process. Training thunks capture the value
#: explicitly (SubprocVecEnv pickles the closure), while the in-process
#: evaluation envs fall back to this, so training and evaluation cannot end up
#: on different action mappings -- which would make every development number
#: meaningless.
_RESIDUAL_HEADING_DEG: Optional[float] = None


def make_env_fn(
    n_intruders: int,
    n_obstacles: int,
    reward_cfg: RewardConfig,
    flatten_observation: bool = False,
    scenario_mix: Optional[Dict[str, float]] = None,
    residual_heading_deg: Optional[float] = None,
):
    if residual_heading_deg is None:
        residual_heading_deg = _RESIDUAL_HEADING_DEG

    def _thunk():
        env = MarginRewardEnv(
            reward_config=reward_cfg,
            max_intruders=10,
            n_intruders=n_intruders,
            n_obstacles=n_obstacles,
            residual_heading_deg=residual_heading_deg,
        )
        if scenario_mix is not None:
            env.scenario_generator = C2HardScenarioGenerator(scenario_mix)
            env = ScenarioTypeInfoWrapper(env)
        if flatten_observation:
            env = FixedDictFlattenObservation(env)
        return Monitor(env)
    return _thunk


def create_vec_env(
    n_intruders: int,
    n_obstacles: int,
    n_envs: int,
    reward_cfg: RewardConfig,
    vecnorm_path: Optional[Path] = None,
    flatten_observation: bool = False,
    scenario_mix: Optional[Dict[str, float]] = None,
    residual_heading_deg: Optional[float] = None,
):
    fns = [
        make_env_fn(
            n_intruders, n_obstacles, reward_cfg, flatten_observation, scenario_mix,
            residual_heading_deg,
        )
        for _ in range(n_envs)
    ]
    base = DummyVecEnv(fns) if n_envs == 1 else SubprocVecEnv(fns, start_method="spawn")

    if vecnorm_path is not None and vecnorm_path.exists():
        vec_norm = VecNormalize.load(str(vecnorm_path), base)
        vec_norm.training = True
        vec_norm.norm_obs = False
        vec_norm.norm_reward = True
        vec_norm.clip_reward = 10.0
        vec_norm.gamma = reward_cfg.gamma
        print(f"  Loaded VecNormalize statistics from: {vecnorm_path}")
        return vec_norm
    else:
        return VecNormalize(base, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=reward_cfg.gamma)


def compute_ppo_n_steps(n_envs: int, target: int = 4096, batch_size: int = 256) -> int:
    raw = max(64, target // n_envs)
    for c in range(raw, raw + 500):
        if (c * n_envs) % batch_size == 0:
            return c
    return raw


def build_algo_instance(algo_name: str, train_env: VecNormalize, device: str, n_envs: int, reward_cfg: Optional[RewardConfig] = None, seed: int = SEED, td7_initial_random_steps: Optional[int] = None) -> Any:
    algo_name = algo_name.lower()
    gamma_val = reward_cfg.gamma if reward_cfg else 0.995
    grad_steps = compute_target_grad_steps(n_envs)
    
    if algo_name == "ppo":
        policy_kwargs = dict(
            features_extractor_class=EntityAttentionExtractor,
            features_extractor_kwargs=dict(),
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
        )
        n_steps = compute_ppo_n_steps(n_envs)
        return PPO(
            "MultiInputPolicy", train_env,
            n_steps=n_steps, seed=seed,
            gamma=gamma_val, gae_lambda=0.95,
            learning_rate=2.5e-4, clip_range=0.15,
            batch_size=256, n_epochs=6, ent_coef=0.02,
            vf_coef=0.5, max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            device=device, verbose=1,
        )
        
    elif algo_name == "sac":
        policy_kwargs = dict(
            features_extractor_class=EntityAttentionExtractor,
            features_extractor_kwargs=dict(),
            net_arch=dict(pi=[256, 256], qf=[256, 256]),
        )
        return SAC(
            "MultiInputPolicy", train_env,
            seed=seed, gamma=gamma_val,
            learning_rate=3e-4, buffer_size=500_000,
            learning_starts=0, batch_size=256,
            tau=0.005, ent_coef="auto_0.1",
            train_freq=(64, "step"), gradient_steps=grad_steps,
            policy_kwargs=policy_kwargs,
            device=device, verbose=1,
        )
        
    elif algo_name == "td3":
        policy_kwargs = dict(
            features_extractor_class=EntityAttentionExtractor,
            features_extractor_kwargs=dict(),
            net_arch=dict(pi=[256, 256], qf=[256, 256]),
        )
        n_actions = train_env.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))
        return TD3(
            "MultiInputPolicy", train_env,
            seed=seed, gamma=gamma_val,
            learning_rate=3e-4, buffer_size=500_000,
            learning_starts=0, batch_size=256,
            tau=0.005, action_noise=action_noise,
            train_freq=(64, "step"), gradient_steps=grad_steps,
            policy_kwargs=policy_kwargs,
            device=device, verbose=1,
        )
    elif algo_name == "td7":
        return TD7(
            env=train_env,
            hp=TD7Config(initial_random_steps=(
                TD7Config.initial_random_steps
                if td7_initial_random_steps is None else td7_initial_random_steps
            )),
            device=device,
            seed=seed,
            use_checkpoints=True,
        )
    elif algo_name == "crossq":
        if not isinstance(train_env.observation_space, spaces.Box):
            raise ValueError("CrossQ requires the fixed 241-value Dict-to-Box observation adapter")
        return CrossQ(
            "MlpPolicy", train_env,
            seed=seed, gamma=gamma_val,
            learning_rate=1e-3, buffer_size=1_000_000,
            learning_starts=100, batch_size=256,
            train_freq=(1, "step"), gradient_steps=SB3_CONTRIB_GRADIENT_STEPS,
            ent_coef=f"auto_{SB3_CONTRIB_INITIAL_ENTROPY}",
            device=device, verbose=1,
        )
    elif algo_name == "tqc":
        policy_kwargs = dict(
            features_extractor_class=EntityAttentionExtractor,
            features_extractor_kwargs=dict(),
            net_arch=dict(pi=[256, 256], qf=[256, 256]),
            n_critics=2,
            n_quantiles=25,
        )
        return TQC(
            "MultiInputPolicy", train_env,
            seed=seed, gamma=gamma_val,
            learning_rate=3e-4, buffer_size=1_000_000,
            learning_starts=100, batch_size=256,
            train_freq=(1, "step"), gradient_steps=SB3_CONTRIB_GRADIENT_STEPS,
            ent_coef=f"auto_{SB3_CONTRIB_INITIAL_ENTROPY}",
            policy_kwargs=policy_kwargs,
            device=device, verbose=1,
        )
    else:
        raise ValueError(
            f"Unsupported algorithm: '{algo_name}'. "
            "Choose from 'ppo', 'sac', 'td3', 'td7', 'crossq', 'tqc'."
        )


def transfer_checkpoint_weights(
    model: Any,
    warmstart_path: Path,
    train_env: VecNormalize,
    stage_warmup_steps: int,
    device: str,
    n_envs: int = 12,
    training_seed: int = SEED,
    reset_entropy: bool = True,
    init_alpha: float = 0.1,
) -> Any:
    print(f"  Warm-starting policy from: {warmstart_path}")

    # TD7 is a lightweight custom implementation, not an SB3 BaseAlgorithm.
    # Its loader restores the algorithm-specific discount from TD7Config and
    # therefore does not accept SB3's ``seed`` or ``gamma`` keyword arguments.
    if isinstance(model, TD7):
        loaded_model = TD7.load(str(warmstart_path), env=train_env, device=device)
        loaded_model.seed = training_seed
        np.random.seed(training_seed)
        th.manual_seed(training_seed)
        loaded_model.set_env(train_env)
        loaded_model.prepare_stage(stage_warmup_steps)
        print("  TD7 LAP replay reset; using policy exploration during stage-local warm-up.")
        return loaded_model

    algo_class = model.__class__
    loaded_model = algo_class.load(
        str(warmstart_path), env=train_env, device=device,
        seed=training_seed, gamma=model.gamma,
    )
    loaded_model.set_env(train_env)

    if isinstance(loaded_model, (CrossQ, TQC)):
        loaded_model.train_freq = TrainFreq(1, TrainFrequencyUnit.STEP)
        loaded_model.gradient_steps = SB3_CONTRIB_GRADIENT_STEPS
        loaded_model.batch_size = 256
        if loaded_model.replay_buffer is not None:
            loaded_model.replay_buffer.reset()
        loaded_model.learning_starts = 0
        if reset_entropy and loaded_model.log_ent_coef is not None:
            with th.no_grad():
                loaded_model.log_ent_coef.fill_(
                    np.log(SB3_CONTRIB_INITIAL_ENTROPY)
                )
            loaded_model.ent_coef_optimizer = th.optim.Adam(
                [loaded_model.log_ent_coef], lr=loaded_model.lr_schedule(1)
            )
        entropy_action = (
            f"entropy reset to {SB3_CONTRIB_INITIAL_ENTROPY}"
            if reset_entropy else "learned entropy state preserved"
        )
        print(
            f"  {loaded_model.__class__.__name__} replay reset; {entropy_action} and "
            f"gradient_steps={SB3_CONTRIB_GRADIENT_STEPS}."
        )
        return loaded_model

    grad_steps = compute_target_grad_steps(n_envs)
    # Force optimal high-throughput update settings matching n_envs (e.g. 192 for 12 envs)
    if hasattr(loaded_model, "train_freq"):
        loaded_model.train_freq = TrainFreq(64, TrainFrequencyUnit.STEP)
    if hasattr(loaded_model, "gradient_steps"):
        loaded_model.gradient_steps = grad_steps
    if hasattr(loaded_model, "batch_size"):
        loaded_model.batch_size = 256

    # Reset replay buffer and learning_starts for off-policy algorithms
    if hasattr(loaded_model, "replay_buffer") and loaded_model.replay_buffer is not None:
        loaded_model.replay_buffer.reset()
        loaded_model.learning_starts = 0
        print("  ReplayBuffer reset.")

    # Reset SAC Entropy Coefficient (Alpha) to restore exploration momentum
    if reset_entropy and hasattr(loaded_model, "log_ent_coef") and loaded_model.log_ent_coef is not None:
        with th.no_grad():
            loaded_model.log_ent_coef.fill_(th.log(th.tensor(init_alpha, device=loaded_model.device)))
        if hasattr(loaded_model, "ent_coef_tensor") and loaded_model.ent_coef_tensor is not None:
            loaded_model.ent_coef_tensor = th.exp(loaded_model.log_ent_coef).detach()
        if hasattr(loaded_model, "ent_coef_optimizer") and loaded_model.ent_coef_optimizer is not None:
            loaded_model.ent_coef_optimizer = th.optim.Adam([loaded_model.log_ent_coef], lr=loaded_model.lr_schedule(1))
        print(f"  SAC Entropy Coefficient (alpha) reset to {init_alpha:.4f} for fresh stage exploration.")

    print(f"  [StageWarmup] Collecting {stage_warmup_steps:,} initial stage transitions with policy actions before updates resume (target gradient_steps={grad_steps})...")
    return loaded_model


def evaluate_development_policy(
    n_intruders: int,
    n_obstacles: int,
    reward_cfg: RewardConfig,
    model: Any,
    vecnormalize: Optional[VecNormalize] = None,
    n_episodes: int = 50,
    seed: int = 1000,
    scenario_mix: Optional[Dict[str, float]] = None,
    residual_heading_deg: Optional[float] = None,
) -> Dict[str, float]:
    """Deterministic evaluation through matched, frozen VecNormalize statistics."""
    if residual_heading_deg is None:
        residual_heading_deg = _RESIDUAL_HEADING_DEG
    if seed == FINAL_BENCHMARK_SEED:
        raise ValueError("Seed 42 is reserved for the final benchmark and cannot select or tune a model.")
    env = MarginRewardEnv(
        reward_config=reward_cfg, max_intruders=10,
        n_intruders=n_intruders, n_obstacles=n_obstacles,
        residual_heading_deg=residual_heading_deg,
    )
    if scenario_mix is not None:
        env.scenario_generator = C2HardScenarioGenerator(scenario_mix)
        env = ScenarioTypeInfoWrapper(env)
    raw_observation_space = env.observation_space
    normalizer = unwrap_vec_normalize(vecnormalize) if vecnormalize is not None else None
    normalizer_was_training = normalizer.training if normalizer is not None else None
    if normalizer is not None:
        normalizer.training = False
    obs_rms_before = None
    if normalizer is not None and normalizer.norm_obs:
        if isinstance(normalizer.obs_rms, dict):
            obs_rms_before = {
                key: (np.array(rms.mean, copy=True), np.array(rms.var, copy=True), float(rms.count))
                for key, rms in normalizer.obs_rms.items()
            }
        else:
            rms = normalizer.obs_rms
            obs_rms_before = (np.array(rms.mean, copy=True), np.array(rms.var, copy=True), float(rms.count))
    records = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        episode_reward = 0.0
        actions = []
        goal_distances_nm = []
        stagnation_flags = []
        while not done:
            policy_obs = obs
            if isinstance(policy_obs, dict) and isinstance(
                getattr(model, "observation_space", None), spaces.Box
            ):
                policy_obs = flatten_dict_observation(raw_observation_space, policy_obs)
            if normalizer is not None:
                policy_obs = normalizer.normalize_obs(policy_obs)
            action, _ = model.predict(policy_obs, deterministic=True)
            actions.append(np.asarray(action, dtype=np.float64))
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += float(reward)
            goal_distances_nm.append(float(info.get("goal_distance_nm", 0.0)))
            if len(goal_distances_nm) > 20:
                progress_200s_nm = goal_distances_nm[-21] - goal_distances_nm[-1]
                stagnation_flags.append(progress_200s_nm < 1.0)
            else:
                stagnation_flags.append(False)
            done = terminated or truncated
        action_array = np.asarray(actions)
        heading = action_array[:, 0]
        reversals = int(np.sum(heading[1:] * heading[:-1] < 0.0)) if len(heading) > 1 else 0
        stagnation_events = 0
        maximum_stagnation_steps = 0
        current_stagnation_steps = 0
        was_stagnating = False
        for is_stagnating in stagnation_flags:
            if is_stagnating:
                current_stagnation_steps += 1
                if not was_stagnating:
                    stagnation_events += 1
                maximum_stagnation_steps = max(maximum_stagnation_steps, current_stagnation_steps)
            else:
                current_stagnation_steps = 0
            was_stagnating = is_stagnating
        records.append({
            **info,
            "episode_reward": episode_reward,
            "heading_reversals_per_100": 100.0 * reversals / max(len(actions), 1),
            "mean_abs_heading_action_change": float(np.abs(np.diff(heading)).mean()) if len(heading) > 1 else 0.0,
            "mean_abs_speed_action_change": float(np.abs(np.diff(action_array[:, 1])).mean()) if len(actions) > 1 else 0.0,
            "stagnation_seconds": 10.0 * float(sum(stagnation_flags)),
            "stagnation_events": stagnation_events,
            "maximum_stagnation_duration_s": 10.0 * maximum_stagnation_steps,
        })

    env.close()
    if obs_rms_before is not None:
        if isinstance(obs_rms_before, dict):
            for key, (mean, var, count) in obs_rms_before.items():
                np.testing.assert_array_equal(normalizer.obs_rms[key].mean, mean)
                np.testing.assert_array_equal(normalizer.obs_rms[key].var, var)
                assert float(normalizer.obs_rms[key].count) == count
        else:
            mean, var, count = obs_rms_before
            np.testing.assert_array_equal(normalizer.obs_rms.mean, mean)
            np.testing.assert_array_equal(normalizer.obs_rms.var, var)
            assert float(normalizer.obs_rms.count) == count
    if normalizer is not None:
        normalizer.training = normalizer_was_training
    values = lambda key: np.asarray([float(row.get(key, 0.0)) for row in records])
    flight, intrusion = values("flight_time"), values("intrusion_time")
    obstacle, sector = values("time_in_restricted_area"), values("time_outside_sector")
    return {
        "completion_rate": float(values("waypoint_reached").mean()),
        "mean_flight_time_s": float(flight.mean()),
        "median_flight_time_s": float(np.median(flight)),
        "p95_flight_time_s": float(np.percentile(flight, 95)),
        "intrusion_events": int(values("intrusion_events").sum()),
        "mean_intrusion_s": float(intrusion.mean()),
        "p95_intrusion_s": float(np.percentile(intrusion, 95)),
        "zero_intrusion_rate": float((intrusion == 0).mean()),
        "obstacle_events": int(values("restricted_area_events").sum()),
        "mean_obstacle_s": float(obstacle.mean()),
        "zero_obstacle_rate": float((obstacle == 0).mean()),
        "sector_exit_events": int(values("sector_exit_events").sum()),
        "mean_sector_outside_s": float(sector.mean()),
        "zero_sector_exit_rate": float((values("sector_exit_events") == 0).mean()),
        "mean_episode_reward": float(values("episode_reward").mean()),
        "heading_reversals_per_100": float(values("heading_reversals_per_100").mean()),
        "mean_abs_heading_action_change": float(values("mean_abs_heading_action_change").mean()),
        "mean_abs_speed_action_change": float(values("mean_abs_speed_action_change").mean()),
        "mean_stagnation_seconds": float(values("stagnation_seconds").mean()),
        "stagnation_events": int(values("stagnation_events").sum()),
        "mean_maximum_stagnation_duration_s": float(
            values("maximum_stagnation_duration_s").mean()
        ),
        "vecnormalize_applied": normalizer is not None,
        "observation_normalization_enabled": bool(
            normalizer is not None and normalizer.norm_obs
        ),
        "development_seed_start": seed,
        "n_eval_episodes": n_episodes,
    }


def quick_eval(n_intruders: int, n_obstacles: int, reward_cfg: RewardConfig, model: Any, n_episodes: int = 50, seed: int = 1000, vecnormalize: Optional[VecNormalize] = None) -> Tuple[float, float, int]:
    metrics = evaluate_development_policy(
        n_intruders, n_obstacles, reward_cfg, model, vecnormalize=vecnormalize,
        n_episodes=n_episodes, seed=seed)
    print(
        f"  Quick Eval ({n_episodes} eps): Completion={metrics['completion_rate']*100:.1f}% | "
        f"Mean Intrusion={metrics['mean_intrusion_s']:.1f}s | Obstacle Events={metrics['obstacle_events']}"
    )
    return metrics["completion_rate"], metrics["mean_intrusion_s"], metrics["obstacle_events"]


def train_stage(
    stage_cfg: Dict[str, Any],
    timesteps: int,
    n_envs: int,
    algo_name: str,
    reward_cfg: RewardConfig,
    run_dir: Path,
    warmstart_path: Optional[Path] = None,
    device: str = "auto",
    td7_initial_random_steps: Optional[int] = None,
    global_offset: int = 0,
    eval_episodes: int = 30,
    smoke_mode: bool = False,
    training_seed: int = SEED,
    residual_heading_deg: Optional[float] = None,
) -> Tuple[Path, float]:
    name = stage_cfg["name"]
    n_intruders = stage_cfg["n_intruders"]
    n_obstacles = stage_cfg["n_obstacles"]
    label = stage_cfg["label"]
    warmup_steps = resolve_stage_warmup_steps(
        algo_name, name, stage_cfg.get("warmup_steps", 5_000), smoke_mode
    )
    eval_freq = stage_cfg.get("eval_freq", 50_000)
    target_grad_steps = algorithm_gradient_steps(algo_name, n_envs)
    scenario_mix = stage_cfg.get("scenario_mix")

    print(f"\n{'='*70}")
    print(f"  STAGE {name} ({algo_name.upper()}): {label}  ({n_intruders} intruders, {n_obstacles} obstacles)")
    print(f"  Timesteps: {timesteps:,} | n_envs={n_envs} | target gradient_steps={target_grad_steps} | warmstart={warmstart_path or 'None'}")
    print(f"{'='*70}")

    stage_dir = run_dir / name
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Preserved VecNormalize loading from previous stage vecnorm.pkl
    vecnorm_pkl = warmstart_path.parent / "vecnorm.pkl" if warmstart_path else None
    train_env = create_vec_env(
        n_intruders, n_obstacles, n_envs, reward_cfg,
        vecnorm_path=vecnorm_pkl,
        flatten_observation=algo_name == "crossq",
        scenario_mix=scenario_mix,
    )

    if warmstart_path is not None and warmstart_path.exists():
        temp_model = build_algo_instance(
            algo_name, train_env, device, n_envs, reward_cfg,
            seed=training_seed,
            td7_initial_random_steps=td7_initial_random_steps,
        )
        model = transfer_checkpoint_weights(
            temp_model, warmstart_path, train_env, warmup_steps, device,
            n_envs=n_envs, training_seed=training_seed,
            reset_entropy=name != "C2HARD",
        )
    else:
        model = build_algo_instance(
            algo_name, train_env, device, n_envs, reward_cfg,
            seed=training_seed,
            td7_initial_random_steps=td7_initial_random_steps,
        )
    if smoke_mode and isinstance(model, TD7):
        # Short vectorized stages often end before any full episode. Direct updates
        # keep the integration smoke computationally active; full runs use TD7's
        # canonical episode-batched checkpoint training.
        model.use_checkpoints = False

    telemetry_cb = TelemetryCallback(csv_filepath=stage_dir / "telemetry.csv")
    training_metrics_cb = TrainingMetricsCallback(stage_dir / "training_metrics.csv")
    warmup_cb = StageWarmupCallback(warmup_steps=warmup_steps, target_gradient_steps=target_grad_steps)
    if name == "C2HARD":
        best_save_cb = HardeningBestSaveCallback(
            eval_freq=eval_freq, reward_cfg=reward_cfg, stage_dir=stage_dir,
            n_eval_episodes=eval_episodes,
        )
    else:
        best_save_cb = PeriodicBestSaveCallback(
            eval_freq=eval_freq,
            n_intruders=n_intruders,
            n_obstacles=n_obstacles,
            reward_cfg=reward_cfg,
            stage_dir=stage_dir,
            n_eval_episodes=eval_episodes,
        )
    milestone_cb = MilestoneCheckpointCallback(run_dir, global_offset, timesteps)
    callback_items = (
        [telemetry_cb, training_metrics_cb, best_save_cb, milestone_cb] if algo_name == "td7"
        else [telemetry_cb, training_metrics_cb, warmup_cb, best_save_cb, milestone_cb]
    )
    if scenario_mix is not None:
        callback_items.insert(2, ScenarioMixAuditCallback(stage_dir / "scenario_mix.json"))
    callbacks = CallbackList(callback_items)

    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0
    fps = timesteps / max(elapsed, 1e-6)

    # Save final snapshot separately so best vecnorm.pkl is NEVER overwritten
    final_path = stage_dir / "final.zip"
    model.save(str(final_path))
    train_env.save(str(stage_dir / "final_vecnorm.pkl"))
    if isinstance(model, TD7):
        model.save_internal_checkpoint(str(stage_dir / "td7_internal_checkpoint.pt"))
        if name == "C2":
            model.save_replay_buffer(str(stage_dir / "final_replay_buffer.pt"))

    # Ensure best.zip and matched vecnorm.pkl exist (fallback if periodic eval didn't trigger higher score)
    best_path = stage_dir / "best.zip"
    best_vecnorm = stage_dir / "vecnorm.pkl"
    if not best_path.exists():
        model.save(str(best_path))
        train_env.save(str(best_vecnorm))

    print(f"\n  [{name}] Training completed in {elapsed:.0f}s ({fps:.0f} fps) -- final saved to {final_path}")
    print(f"  [{name}] Stage best model checkpoint: {best_path} (paired with {best_vecnorm})")

    # Evaluate best model for meta reporting
    best_model = algo_class_load(algo_name, best_path, device)
    if name == "C2HARD" and best_save_cb.best_meta:
        selected_metrics = best_save_cb.best_meta["normal_metrics"]
    else:
        selected_metrics = evaluate_development_policy(
            n_intruders, n_obstacles, reward_cfg, best_model,
            vecnormalize=train_env, n_episodes=eval_episodes)
    cr = selected_metrics["completion_rate"]
    mean_int = selected_metrics["mean_intrusion_s"]
    obs_events = selected_metrics["obstacle_events"]
    print(
        f"  Quick Eval ({eval_episodes} eps): Completion={cr*100:.1f}% | "
        f"Mean Intrusion={mean_int:.1f}s | Obstacle Events={obs_events}"
    )

    meta = {
        "stage": name, "label": label, "algo": algo_name,
        "n_intruders": n_intruders, "n_obstacles": n_obstacles,
        "timesteps": timesteps, "n_envs": n_envs, "completion_rate": cr,
        "mean_intrusion_s": mean_int, "obstacle_events": obs_events,
        "fps": fps, "wall_time_s": elapsed,
        "warmstart": str(warmstart_path) if warmstart_path else None,
        "best_checkpoint": str(best_path),
        "final_checkpoint": str(final_path),
        "development_metrics": selected_metrics,
        "scenario_mix": scenario_mix,
        "hardening_selection": best_save_cb.best_meta if name == "C2HARD" else None,
    }
    with open(stage_dir / "stage_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    train_env.close()

    return best_path, cr


COMPARISON_FIELDS = [
    "algorithm", "run_dir", "best_checkpoint", "completion_rate",
    "mean_flight_time_s", "median_flight_time_s", "p95_flight_time_s",
    "intrusion_events", "mean_intrusion_s", "p95_intrusion_s", "zero_intrusion_rate",
    "obstacle_events", "mean_obstacle_s", "zero_obstacle_rate", "sector_exit_events",
    "mean_sector_outside_s", "zero_sector_exit_rate", "mean_episode_reward",
    "heading_reversals_per_100", "mean_abs_heading_action_change",
    "mean_abs_speed_action_change", "vecnormalize_applied",
    "observation_normalization_enabled", "development_seed_start", "n_eval_episodes",
]


def write_comparison_summary(algo_name: str, run_dir: Path) -> None:
    """Upsert the selected C2 development result without running seed 42."""
    meta_path = run_dir / "C2" / "stage_meta.json"
    if not meta_path.exists():
        return
    with open(meta_path, encoding="utf-8") as stream:
        meta = json.load(stream)
    row = {field: "" for field in COMPARISON_FIELDS}
    row.update(meta.get("development_metrics", {}))
    row.update({
        "algorithm": algo_name,
        "run_dir": str(run_dir),
        "best_checkpoint": meta["best_checkpoint"],
    })
    comparison_dir = Path("runs/algorithm_comparison")
    comparison_dir.mkdir(parents=True, exist_ok=True)
    with open(comparison_dir / f"{algo_name}_summary.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COMPARISON_FIELDS)
        writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in COMPARISON_FIELDS})

    combined_path = comparison_dir / "algorithm_comparison.csv"
    existing = {}
    if combined_path.exists():
        with open(combined_path, newline="", encoding="utf-8") as stream:
            existing = {item["algorithm"]: item for item in csv.DictReader(stream)}
    existing[algo_name] = row
    with open(combined_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COMPARISON_FIELDS)
        writer.writeheader()
        for name in ("ppo", "sac", "td3", "td7", "crossq", "tqc"):
            if name in existing:
                writer.writerow({field: existing[name].get(field, "") for field in COMPARISON_FIELDS})


def algo_class_load(algo_name: str, path: Path, device: str) -> Any:
    algo_name = algo_name.lower()
    if algo_name == "ppo":
        return PPO.load(str(path), device=device)
    elif algo_name == "sac":
        return SAC.load(str(path), device=device)
    elif algo_name == "td3":
        return TD3.load(str(path), device=device)
    elif algo_name == "td7":
        return TD7.load(str(path), device=device)
    elif algo_name == "crossq":
        return CrossQ.load(str(path), device=device)
    elif algo_name == "tqc":
        return TQC.load(str(path), device=device)
    raise ValueError(f"Unsupported algorithm: {algo_name}")


def parse_algo_list(algo_arg: str) -> List[str]:
    clean = algo_arg.strip().lower()
    if clean == "all":
        return ["ppo", "sac", "td3", "td7", "crossq", "tqc"]
    
    parts = [p.strip() for p in clean.replace(" ", ",").split(",") if p.strip()]
    valid = []
    for p in parts:
        if p in ["ppo", "sac", "td3", "td7", "crossq", "tqc"]:
            if p not in valid:
                valid.append(p)
        else:
            raise argparse.ArgumentTypeError(
                f"Invalid algorithm '{p}'. Choose from 'ppo', 'sac', 'td3', "
                "'td7', 'crossq', 'tqc', 'all', or a comma-separated list."
            )
    return valid if valid else ["ppo"]


def parse_args():
    p = argparse.ArgumentParser(description="Shared 2.1M curriculum pipeline (PPO, SAC, TD3, TD7, CrossQ, TQC)")
    p.add_argument("--algo", type=str, default="ppo", help="RL Algorithm(s): ppo, sac, td3, td7, crossq, tqc, all, or a comma-separated list")
    p.add_argument("--n-envs", type=int, default=12, help="Parallel environments count (Default: 12)")
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--training-seed", type=int, default=DEFAULT_TRAINING_SEED,
        help=f"Training RNG seed (default: {DEFAULT_TRAINING_SEED}; 42 is reserved for final benchmark)",
    )
    p.add_argument("--smoke-test", action="store_true", help="Run short 2,000 step smoke test per stage with active gradient updates")
    p.add_argument("--resume-from-c1",  type=str, default=None, help="Path to run dir containing C0/best.zip")
    p.add_argument("--resume-from-c15", type=str, default=None, help="Path to run dir containing C1/best.zip")
    p.add_argument("--resume-from-c2",  type=str, default=None, help="Path to run dir containing C15/best.zip")
    p.add_argument("--w-action-change", type=float, default=0.0,
                   help="per-step penalty on |delta action|; 0 disables")
    p.add_argument("--w-heading-reversal", type=float, default=0.0,
                   help="per-step penalty when the turn flips sign; 0 disables")
    p.add_argument("--c0-steps",  type=int, default=None)
    p.add_argument("--c1-steps",  type=int, default=None)
    p.add_argument("--c15-steps", type=int, default=None)
    p.add_argument("--c2-steps",  type=int, default=None)
    p.add_argument("--progress-weight", type=float, default=None,
                   help="default 5.0; lower it when directness is free")
    p.add_argument("--heading-alignment-weight", type=float, default=None,
                   help="default 0.1; set 0.0 under the residual mapping, where "
                        "it is a constant with no gradient")
    p.add_argument("--r-los-entry", type=float, default=None,
                   help="default -50.0, per loss-of-separation entry")
    p.add_argument("--r-obstacle-entry", type=float, default=None,
                   help="default -35.0, per restricted-area entry")
    p.add_argument("--w-los-severity", type=float, default=None,
                   help="default 3.0")
    p.add_argument("--w-obstacle-severity", type=float, default=None,
                   help="default 1.0")
    p.add_argument("--residual-heading-deg", type=float, default=None,
                   help="map the heading action relative to the GOAL BEARING "
                        "instead of own heading, so a_hdg=0 flies direct and "
                        "the policy learns only the deviation. Omit for the "
                        "upstream relative mapping.")
    p.add_argument(
        "--tqc-hardening", action="store_true",
        help="Run only the isolated 300k C2-HARD fine-tuning stage from a frozen TQC C2 model",
    )
    p.add_argument(
        "--hard-base-run", type=str, default=None,
        help="Frozen TQC-v1 run directory containing C2/best.zip and C2/vecnorm.pkl",
    )
    p.add_argument(
        "--hard-eval-episodes", type=int, default=100,
        help="Episodes in each normal/hard development panel (default: 100 each)",
    )
    return p.parse_args()


def run_tqc_hardening(args: argparse.Namespace):
    if parse_algo_list(args.algo) != ["tqc"]:
        raise ValueError("--tqc-hardening is intentionally restricted to --algo tqc")
    if not args.hard_base_run:
        raise ValueError("--tqc-hardening requires --hard-base-run")
    if args.hard_eval_episodes < 1:
        raise ValueError("--hard-eval-episodes must be positive")
    training_seed = validate_training_seed(args.training_seed)
    base = Path(args.hard_base_run)
    warmstart = base if base.suffix == ".zip" else base / "C2" / "best.zip"
    if not warmstart.is_file():
        raise FileNotFoundError(f"Frozen TQC-v1 checkpoint not found: {warmstart}")
    vecnorm = warmstart.parent / "vecnorm.pkl"
    if not vecnorm.is_file():
        raise FileNotFoundError(f"Matching frozen TQC-v1 VecNormalize file not found: {vecnorm}")

    stage_cfg = dict(C2_HARD_STAGE)
    timesteps = int(stage_cfg["timesteps"])
    eval_episodes = args.hard_eval_episodes
    if args.smoke_test:
        timesteps = 2_000
        stage_cfg["warmup_steps"] = 300
        stage_cfg["eval_freq"] = 1_000
        eval_episodes = 2

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(f"runs/{timestamp}_tqc_c2_hard")
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "frozen_baseline.json", "w", encoding="utf-8") as stream:
        json.dump({
            "checkpoint": str(warmstart), "vecnormalize": str(vecnorm),
            "training_seed": training_seed, "official_seed_42_used": False,
        }, stream, indent=2)

    print(f"\n{'='*70}")
    print("  STARTING ISOLATED TQC C2-HARD FINE-TUNING")
    print(f"  Frozen baseline: {warmstart}")
    print(f"  Output: {run_dir} | Timesteps: {timesteps:,} | n_envs={args.n_envs}")
    print(f"  Mix: {stage_cfg['scenario_mix']} | seed={training_seed} (42 reserved)")
    print(f"{'='*70}")
    checkpoint, completion = train_stage(
        stage_cfg=stage_cfg, timesteps=timesteps, n_envs=args.n_envs,
        algo_name="tqc", reward_cfg=RewardConfig(), run_dir=run_dir,
        warmstart_path=warmstart, device=args.device,
        global_offset=TOTAL_CURRICULUM_TIMESTEPS,
        eval_episodes=eval_episodes, smoke_mode=args.smoke_test,
        training_seed=training_seed,
    )
    result = {
        "stage": "C2HARD", "best_checkpoint": str(checkpoint),
        "normal_completion_rate": completion, "timesteps": timesteps,
        "official_seed_42_used": False,
    }
    with open(run_dir / "pipeline_results.json", "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(f"\nC2-HARD complete. Selected checkpoint: {checkpoint}")
    return run_dir


def run_pipeline_for_algo(algo_name: str, args: argparse.Namespace):
    training_seed = validate_training_seed(args.training_seed)
    # Action damping is off unless asked for, so the default pipeline is the
    # one that produced the shipped lineage.
    # Reward re-balancing for the residual mapping. Under the upstream mapping
    # flying direct had to be LEARNED, so progress_weight=5.0 was a reward the
    # policy earned by aiming well. Under the residual mapping a_hdg=0 already
    # flies direct, so maximum progress is free from the first step and every
    # avoidance manoeuvre COSTS progress. The first run showed exactly that:
    # ep_rew_mean held ~440 through C0/C1 where there is nothing to avoid, went
    # negative the moment hazards appeared and never recovered, finishing with
    # 346 intrusion and 340 restricted events against the original C2 stage's
    # 132 and 195 -- while beating it on goal, sector and flight time.
    # heading_alignment is also pinned near its maximum under this mapping
    # (the commanded heading IS the goal bearing plus the deviation), so it
    # contributes a constant and no gradient.
    reward_cfg = RewardConfig(
        w_action_change=getattr(args, "w_action_change", 0.0),
        w_heading_reversal=getattr(args, "w_heading_reversal", 0.0),
        progress_weight=getattr(args, "progress_weight", None) or RewardConfig.progress_weight,
        heading_alignment_weight=(args.heading_alignment_weight
                                  if getattr(args, "heading_alignment_weight", None) is not None
                                  else RewardConfig.heading_alignment_weight),
        r_los_entry=getattr(args, "r_los_entry", None) or RewardConfig.r_los_entry,
        r_obstacle_entry=getattr(args, "r_obstacle_entry", None) or RewardConfig.r_obstacle_entry,
        w_los_severity=getattr(args, "w_los_severity", None) or RewardConfig.w_los_severity,
        w_obstacle_severity=getattr(args, "w_obstacle_severity", None) or RewardConfig.w_obstacle_severity,
    )
    print(f"  reward: progress {reward_cfg.progress_weight} | "
          f"heading_align {reward_cfg.heading_alignment_weight} | "
          f"los_entry {reward_cfg.r_los_entry} | "
          f"obs_entry {reward_cfg.r_obstacle_entry} | "
          f"los_sev {reward_cfg.w_los_severity} | "
          f"obs_sev {reward_cfg.w_obstacle_severity}", flush=True)
    if reward_cfg.w_action_change or reward_cfg.w_heading_reversal:
        print(f"  action damping: change {reward_cfg.w_action_change} / "
              f"reversal {reward_cfg.w_heading_reversal}", flush=True)
    n_envs = args.n_envs or 12
    pipeline_stages = [dict(stage) for stage in EXISTING_CURRICULUM_SCHEDULE]

    overrides = {"C0": args.c0_steps, "C1": args.c1_steps,
                 "C15": args.c15_steps, "C2": args.c2_steps}
    requested = {name: value for name, value in overrides.items() if value is not None}
    expected = {stage["name"]: stage["timesteps"] for stage in pipeline_stages}
    if any(requested[name] != expected[name] for name in requested):
        raise ValueError(
            f"The validated curriculum is fixed at {expected} ({TOTAL_CURRICULUM_TIMESTEPS:,} total); "
            f"received incompatible overrides {requested}."
        )

    if args.smoke_test:
        budgets = {stage["name"]: 2000 for stage in pipeline_stages}
        for st in pipeline_stages:
            st["warmup_steps"] = 300
            st["eval_freq"] = 500
    else:
        budgets = expected
        assert sum(budgets.values()) == TOTAL_CURRICULUM_TIMESTEPS == 2_100_000

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(f"runs/{ts}_{algo_name}_fixed_curriculum")
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n======================================================================")
    print(f"  STARTING PIPELINE: {algo_name.upper()} | Run dir: {run_dir}")
    print(f"  Budgets: {budgets} | n_envs={n_envs} | device={args.device}")
    print(f"  Training seed: {training_seed} (final benchmark seed 42 is reserved)")
    print(f"======================================================================\n")

    ckpt = None
    start_stage_idx = 0

    if args.resume_from_c2:
        start_stage_idx = 3
        ckpt = Path(args.resume_from_c2) / "C15" / "best.zip"
        if not ckpt.exists():
            ckpt = Path(args.resume_from_c2) / "best.zip"
        print(f"[Resume] Starting at C2, warmstart: {ckpt}")
    elif args.resume_from_c15:
        start_stage_idx = 2
        ckpt = Path(args.resume_from_c15) / "C1" / "best.zip"
        if not ckpt.exists():
            ckpt = Path(args.resume_from_c15) / "best.zip"
        print(f"[Resume] Starting at C1.5, warmstart: {ckpt}")
    elif args.resume_from_c1:
        start_stage_idx = 1
        ckpt = Path(args.resume_from_c1) / "C0" / "best.zip"
        if not ckpt.exists():
            ckpt = Path(args.resume_from_c1) / "best.zip"
        print(f"[Resume] Starting at C1, warmstart: {ckpt}")

    results = {}
    for stage_idx, stage_cfg in enumerate(pipeline_stages[start_stage_idx:], start=start_stage_idx):
        stage_name = stage_cfg["name"]
        global_offset = sum(stage["timesteps"] for stage in pipeline_stages[:stage_idx])
        ckpt, cr = train_stage(
            stage_cfg=stage_cfg,
            timesteps=budgets[stage_name],
            n_envs=n_envs,
            algo_name=algo_name,
            reward_cfg=reward_cfg,
            run_dir=run_dir,
            warmstart_path=ckpt,
            device=args.device,
            td7_initial_random_steps=256 if args.smoke_test and algo_name == "td7" else None,
            global_offset=global_offset,
            eval_episodes=2 if args.smoke_test else 30,
            smoke_mode=args.smoke_test,
            training_seed=training_seed,
        )
        results[stage_name] = {
            "completion_rate": cr,
            "best_checkpoint": str(ckpt),
        }
        print(f"\n  [{stage_name}] Best Model Completion={cr*100:.1f}%")

    print(f"\n{'='*70}")
    print(f"  MULTI-ALGO FIXED CURRICULUM ({algo_name.upper()}) PIPELINE COMPLETE")
    for sn, r in results.items():
        print(f"  {sn}: Completion={r['completion_rate']*100:.1f}% -> {r['best_checkpoint']}")
    print(f"  Best competition model: {run_dir}/C2/best.zip")
    with open(run_dir / "pipeline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    if not args.smoke_test and "C2" in results:
        write_comparison_summary(algo_name, run_dir)


def main():
    args = parse_args()
    global _RESIDUAL_HEADING_DEG
    _RESIDUAL_HEADING_DEG = args.residual_heading_deg
    if _RESIDUAL_HEADING_DEG is not None:
        print("  ACTION MAPPING: residual -- heading = goal_bearing + "
              f"a * {_RESIDUAL_HEADING_DEG} deg, so a=0 flies direct")
    if args.tqc_hardening:
        run_tqc_hardening(args)
        return
    algos = parse_algo_list(args.algo)

    print(f"\n======================================================================")
    print(f"  AI4REAL-NET Multi-Algo Curriculum Training Launcher")
    print(f"  Algorithms to run sequentially: {[a.upper() for a in algos]}")
    print(f"======================================================================\n")

    for algo in algos:
        run_pipeline_for_algo(algo, args)


if __name__ == "__main__":
    main()
