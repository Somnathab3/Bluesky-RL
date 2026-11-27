"""Clean CSV Telemetry Logger for BlueSky Competition Agent.

Provides non-intrusive logging of step-by-step observations, actions,
rewards (including shaped reward components), and metric flags to CSV files
for post-hoc analysis without altering training loop mechanics.

Two CSV files are written per training run:

  telemetry.csv        — step-level data from worker 0 only (manageable size).
                         Contains raw AND clipped actions, complete reward
                         breakdown, and correct terminated/truncated flags.

  episode_summary.csv  — one row per completed episode, from ALL workers.
                         This is the correct source for completion rate curves,
                         since 11/12 episodes were being silently discarded
                         when logging only worker 0 steps.

BestModelCallback now:
  - evaluates on num_timesteps (not n_calls), fixing the ~12x frequency
    over-run that happened with n_envs=12.
  - selects checkpoints by a completion+safety composite score rather than
    shaped reward (reward improves while completion drops — wrong criterion).
  - saves four checkpoint files: best_completion.zip, best_safety.zip,
    best_overall.zip, latest.zip.
"""

import csv
from pathlib import Path
from typing import Dict, Any, Optional, Union
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


# ---------------------------------------------------------------------------
# Shared field sets
# ---------------------------------------------------------------------------

_STEP_FIELDS = [
    "episode",
    "step",
    "global_step",
    # Actions
    "action_heading_raw",
    "action_speed_raw",
    "action_heading_clipped",
    "action_speed_clipped",
    "reward",  # raw environment reward (kept for dashboard compatibility)
    "normalized_reward",
    "terminated",
    "truncated",
    # 11 Clean Reward Components
    "reward_goal",
    "reward_timeout",
    "reward_progress",
    "reward_time",
    "reward_safety_predictive",
    "reward_los_event",
    "reward_los_severity",
    "reward_obstacle_event",
    "reward_obstacle_severity",
    "reward_sector_event",
    "reward_sector_severity",
    # State / Obs features
    "ownship_speed_ms",
    "ownship_heading_deg",
    "goal_distance_nm",
    # Competition metrics
    "flight_time",
    "waypoint_reached",
    "intrusion_events",
    "intrusion_time",
    "restricted_area_events",
    "time_in_restricted_area",
    "sector_exit_events",
    "time_outside_sector",
]

_EPISODE_SUMMARY_FIELDS = [
    "worker_id",
    "episode",
    "global_step",
    "waypoint_reached",
    "flight_time",
    "intrusion_events",
    "intrusion_time",
    "restricted_area_events",
    "time_in_restricted_area",
    "sector_exit_events",
    "time_outside_sector",
    "total_reward",
    "normalized_total_reward",
    "terminated",
    "truncated",
]


def _open_csv(path: Path, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    f = open(path, mode="a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if not exists:
        writer.writeheader()
    f.flush()
    return f, writer


class CSVTelemetryLogger:
    """Standalone CSV writer for recording step-level trajectory telemetry.

    Accepts both raw policy actions and their clipped equivalents so the
    CSV accurately reflects what the environment actually received.
    """

    FIELDNAMES = _STEP_FIELDS   # kept as class attribute for external reference

    def __init__(self, filepath: Union[str, Path]):
        self.filepath = Path(filepath)
        self._file, self._writer = _open_csv(self.filepath, _STEP_FIELDS)

    def log_step(
        self,
        episode: int,
        step: int,
        global_step: int,
        action_raw: np.ndarray,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Optional[Dict[str, Any]] = None,
        reward_components: Optional[Dict[str, float]] = None,
    ):
        """Record a single timestep to CSV.

        Parameters
        ----------
        action_raw:
            The raw action vector from model.predict() / PPO rollout buffer.
            May contain values outside [-1, 1] if the Gaussian distribution
            was not squashed. The clipped values (what the env actually used)
            are computed here automatically.
        """
        info = info or {}
        reward_components = reward_components or {}
        normalized_reward = float(reward)
        raw_reward = (
            float(sum(float(value) for value in reward_components.values()))
            if reward_components else float(info.get("raw_reward", normalized_reward))
        )

        raw = np.atleast_1d(action_raw)
        raw_h = float(raw[0]) if len(raw) > 0 else 0.0
        raw_s = float(raw[1]) if len(raw) > 1 else 0.0
        clip_h = float(np.clip(raw_h, -1.0, 1.0))
        clip_s = float(np.clip(raw_s, -1.0, 1.0))

        def rc(*keys):
            for k in keys:
                if k and k in reward_components:
                    return round(float(reward_components[k]), 5)
            return 0.0

        row = {
            "episode": episode,
            "step": step,
            "global_step": global_step,
            "action_heading_raw": round(raw_h, 5),
            "action_speed_raw": round(raw_s, 5),
            "action_heading_clipped": round(clip_h, 5),
            "action_speed_clipped": round(clip_s, 5),
            "reward": round(raw_reward, 5),
            "normalized_reward": round(normalized_reward, 5),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            # 11 clean reward subcomponents
            "reward_goal": rc("reward_goal", "goal"),
            "reward_timeout": rc("reward_timeout", "timeout", "terminal"),
            "reward_progress": rc("reward_progress", "progress"),
            "reward_time": rc("reward_time", "time", "time_cost"),
            "reward_safety_predictive": rc("reward_safety_predictive", "safety_predictive", "traffic_predictive"),
            "reward_los_event": rc("reward_los_event", "los_event", "los_entry"),
            "reward_los_severity": rc("reward_los_severity", "los_severity", "los_occupancy", "los_depth"),
            "reward_obstacle_event": rc("reward_obstacle_event", "obstacle_event", "obstacle_entry"),
            "reward_obstacle_severity": rc("reward_obstacle_severity", "obstacle_severity", "obstacle_occupancy"),
            "reward_sector_event": rc("reward_sector_event", "sector_event", "sector_exit"),
            "reward_sector_severity": rc("reward_sector_severity", "sector_severity", "sector_occupancy"),
            # State features
            "ownship_speed_ms": round(float(info.get("ownship_speed_ms", 0.0)), 2),
            "ownship_heading_deg": round(float(info.get("ownship_heading_deg", 0.0)), 2),
            "goal_distance_nm": round(float(info.get("goal_distance_nm", 0.0)), 2),
            # Competition metrics
            "flight_time": round(float(info.get("flight_time", 0.0)), 2),
            "waypoint_reached": int(info.get("waypoint_reached", 0)),
            "intrusion_events": int(info.get("intrusion_events", 0)),
            "intrusion_time": round(float(info.get("intrusion_time", 0.0)), 2),
            "restricted_area_events": int(info.get("restricted_area_events", 0)),
            "time_in_restricted_area": round(float(info.get("time_in_restricted_area", 0.0)), 2),
            "sector_exit_events": int(info.get("sector_exit_events", 0)),
            "time_outside_sector": round(float(info.get("time_outside_sector", 0.0)), 2),
        }
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        if self._file and not self._file.closed:
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class EpisodeSummaryLogger:
    """Writes one row per completed episode from any worker."""

    def __init__(self, filepath: Union[str, Path]):
        self.filepath = Path(filepath)
        self._file, self._writer = _open_csv(self.filepath, _EPISODE_SUMMARY_FIELDS)

    def log_episode(
        self,
        worker_id: int,
        episode: int,
        global_step: int,
        info: Dict[str, Any],
        total_reward: float,
        terminated: bool,
        truncated: bool,
        normalized_total_reward: Optional[float] = None,
    ):
        row = {
            "worker_id": worker_id,
            "episode": episode,
            "global_step": global_step,
            "waypoint_reached": int(info.get("waypoint_reached", 0)),
            "flight_time": round(float(info.get("flight_time", 0.0)), 2),
            "intrusion_events": int(info.get("intrusion_events", 0)),
            "intrusion_time": round(float(info.get("intrusion_time", 0.0)), 2),
            "restricted_area_events": int(info.get("restricted_area_events", 0)),
            "time_in_restricted_area": round(float(info.get("time_in_restricted_area", 0.0)), 2),
            "sector_exit_events": int(info.get("sector_exit_events", 0)),
            "time_outside_sector": round(float(info.get("time_outside_sector", 0.0)), 2),
            "total_reward": round(float(total_reward), 4),
            "normalized_total_reward": round(float(
                total_reward if normalized_total_reward is None else normalized_total_reward
            ), 4),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        if self._file and not self._file.closed:
            self._file.close()


class TelemetryCallback(BaseCallback):
    """SB3 Callback for CSV logging during model.learn().

    Step-level data (worker 0 only) -> telemetry.csv
    Episode-level data (all workers) -> episode_summary.csv

    The truncated flag is derived from SB3's VecEnv info dict:
    SB3 sets info["TimeLimit.truncated"] = True when the episode ended
    due to a time limit rather than true termination. If that key is
    absent (older SB3 or no TimeLimit wrapper), we fall back to inferring
    truncation from done=True and waypoint_reached=0 at max flight time.
    """

    def __init__(self, csv_filepath: Union[str, Path], scheduler=None, telemetry_logger=None, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.csv_filepath = Path(csv_filepath)
        self.summary_filepath = self.csv_filepath.parent / "episode_summary.csv"
        self.scheduler = scheduler
        self.telemetry_logger = telemetry_logger
        self._step_logger: Optional[CSVTelemetryLogger] = None
        self._ep_logger: Optional[EpisodeSummaryLogger] = None
        # per-worker state
        self._episode_counter: list = []
        self._step_counter: list = []
        self._episode_rewards: list = []   # accumulated per-worker episode rewards
        self._episode_raw_rewards: list = []

    def _on_training_start(self) -> None:
        n = self.training_env.num_envs
        self._step_logger = CSVTelemetryLogger(self.csv_filepath)
        self._ep_logger = EpisodeSummaryLogger(self.summary_filepath)
        self._episode_counter = [0] * n
        self._step_counter = [0] * n
        self._episode_rewards = [0.0] * n
        self._episode_raw_rewards = [0.0] * n

    def _on_step(self) -> bool:
        locs = self.locals
        actions = locs.get("actions", np.zeros((self.training_env.num_envs, 2)))
        rewards = locs.get("rewards", np.zeros(self.training_env.num_envs))
        dones = locs.get("dones", np.zeros(self.training_env.num_envs, dtype=bool))
        infos = locs.get("infos", [{} for _ in range(self.training_env.num_envs)])

        n = self.training_env.num_envs
        if self.scheduler is not None:
            self.scheduler.stage_timesteps += n
            self.scheduler.global_timesteps = self.num_timesteps

        for i in range(n):
            done = bool(dones[i]) if i < len(dones) else False
            reward_i = float(rewards[i]) if i < len(rewards) else 0.0
            self._episode_rewards[i] += reward_i
            info_i = infos[i] if i < len(infos) else {}
            components_i = info_i.get("reward_components") or {}
            self._episode_raw_rewards[i] += (
                float(sum(float(value) for value in components_i.values()))
                if components_i else float(info_i.get("raw_reward", reward_i))
            )

        def _is_truncated(i):
            info = infos[i] if i < len(infos) else {}
            if "TimeLimit.truncated" in info:
                return bool(info["TimeLimit.truncated"])
            if "truncated" in info:
                return bool(info["truncated"])
            if bool(dones[i] if i < len(dones) else False):
                return not bool(info.get("waypoint_reached", False))
            return False

        # --- Worker 0: step-level telemetry ---
        if len(actions) > 0:
            action_0 = actions[0]
            reward_0 = float(rewards[0]) if len(rewards) > 0 else 0.0
            done_0 = bool(dones[0]) if len(dones) > 0 else False
            info_0 = infos[0] if len(infos) > 0 else {}
            trunc_0 = _is_truncated(0)
            term_0 = done_0 and not trunc_0

            self._step_counter[0] += 1
            rc = info_0.get("reward_components") or {}
            self._step_logger.log_step(
                episode=self._episode_counter[0],
                step=self._step_counter[0],
                global_step=self.num_timesteps,
                action_raw=action_0,
                reward=reward_0,
                terminated=term_0,
                truncated=trunc_0,
                info=info_0,
                reward_components=rc,
            )

        # --- All workers: episode summary on done ---
        for i in range(n):
            if bool(dones[i] if i < len(dones) else False):
                info_i = infos[i] if i < len(infos) else {}
                trunc_i = _is_truncated(i)
                term_i = not trunc_i
                self._ep_logger.log_episode(
                    worker_id=i,
                    episode=self._episode_counter[i],
                    global_step=self.num_timesteps,
                    info=info_i,
                    total_reward=self._episode_raw_rewards[i],
                    normalized_total_reward=self._episode_rewards[i],
                    terminated=term_i,
                    truncated=trunc_i,
                )
                if self.scheduler is not None:
                    ep_data = {**info_i, "total_reward": self._episode_raw_rewards[i]}
                    promoted = self.scheduler.process_training_episode(ep_data)
                    if promoted and self.telemetry_logger:
                        self.telemetry_logger.log_evaluation(
                            self.scheduler.stage,
                            self.scheduler.current_intruders,
                            self.num_timesteps,
                            ep_data
                        )
                self._episode_counter[i] += 1
                self._episode_rewards[i] = 0.0
                self._episode_raw_rewards[i] = 0.0
                if i == 0:
                    self._step_counter[0] = 0

        return True

    def _on_training_end(self) -> None:
        if self._step_logger:
            self._step_logger.close()
        if self._ep_logger:
            self._ep_logger.close()


# ---------------------------------------------------------------------------
# BestModelCallback
# ---------------------------------------------------------------------------

class BestModelCallback(BaseCallback):
    """Periodic evaluation with multi-criterion checkpoint selection.

    Checkpoints saved:
      best_completion.zip — highest completion rate ever seen
      best_safety.zip     — best safety (fewest violations) given any completion
      best_overall.zip    — best composite score
      latest.zip          — most recent evaluation snapshot

    Selection criterion (composite score, higher = better):
        score = completion_rate * 1000
              - mean_intrusion_time
              - mean_obstacle_time
              - mean_sector_time
              - mean_flight_time * 0.01

    Evaluation frequency is based on num_timesteps (not n_calls) so it stays
    correct regardless of n_envs — with 12 workers n_calls advances 12x
    faster than num_timesteps, inflating the intended frequency by 12x.
    """

    def __init__(
        self,
        eval_env_fn,
        run_dir: Union[str, Path],
        eval_freq: int = 50_000,
        n_eval_episodes: int = 10,
        verbose: int = 1,
    ):
        super().__init__(verbose=verbose)
        self.eval_env_fn = eval_env_fn
        self.run_dir = Path(run_dir)
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes

        self._best_completion = -1.0
        self._best_safety_score = -float("inf")
        self._best_overall_score = -float("inf")
        self._last_eval_timestep = -1

    def _on_step(self) -> bool:
        # Use num_timesteps so frequency is correct regardless of n_envs.
        if self.num_timesteps - self._last_eval_timestep < self.eval_freq:
            return True
        self._last_eval_timestep = self.num_timesteps

        eval_env = self.eval_env_fn()
        records = []
        for ep in range(self.n_eval_episodes):
            # Fix 4: competition-protocol seeding — seed once on first episode,
            # then continue the same RNG stream (None). Using 1000+ep would
            # reseed each episode independently, making the eval non-comparable
            # to the official scoring harness.
            obs, _ = eval_env.reset(seed=1000 if ep == 0 else None)
            done = False
            ep_ret = 0.0
            while not done:
                act, _ = self.model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = eval_env.step(act)
                ep_ret += r
                done = term or trunc
            records.append({**info, "total_reward": ep_ret})
        eval_env.close()

        def mean(key):
            return float(np.mean([r.get(key, 0.0) for r in records]))

        completion_rate = mean("waypoint_reached")
        mean_intrusion_t = mean("intrusion_time")
        mean_obstacle_t = mean("time_in_restricted_area")
        mean_sector_t = mean("time_outside_sector")
        mean_flight_t = mean("flight_time")
        mean_reward = mean("total_reward")

        composite = (
            completion_rate * 1000
            - mean_intrusion_t
            - mean_obstacle_t
            - mean_sector_t
            - mean_flight_t * 0.01
        )
        # Safety score: only meaningful when compared at the same completion level
        safety_score = -(mean_intrusion_t + mean_obstacle_t + mean_sector_t)

        if self.verbose > 0:
            print(
                f"\n[Step {self.num_timesteps}] Eval ({self.n_eval_episodes} eps): "
                f"completion={completion_rate:.2f}  "
                f"composite={composite:.1f}  "
                f"mean_reward={mean_reward:.1f}  "
                f"intrusion_t={mean_intrusion_t:.1f}s  "
                f"obstacle_t={mean_obstacle_t:.1f}s  "
                f"sector_t={mean_sector_t:.1f}s"
            )

        # Always save the latest snapshot
        self.model.save(str(self.run_dir / "latest"))

        # best_completion
        if completion_rate > self._best_completion:
            # Fix 3: reset safety baseline when we reach a new completion tier.
            # Without this, a higher-completion policy can't become best_safety.zip
            # if any older lower-completion policy had a better safety score
            # (because the comparison condition below would never fire).
            self._best_completion = completion_rate
            self._best_safety_score = -float("inf")   # reset so new tier competes fairly
            self.model.save(str(self.run_dir / "best_completion"))
            if self.verbose > 0:
                print(f"  [BEST-COMPLETION] New best completion: {completion_rate:.3f}")

        # best_safety (only compare within same completion tier to avoid
        # rewarding a policy that just hides and never finishes)
        if completion_rate >= self._best_completion and safety_score > self._best_safety_score:
            self._best_safety_score = safety_score
            self.model.save(str(self.run_dir / "best_safety"))
            if self.verbose > 0:
                print(f"  [BEST-SAFETY]     New best safety score: {safety_score:.1f}")

        # best_overall
        if composite > self._best_overall_score:
            self._best_overall_score = composite
            self.model.save(str(self.run_dir / "best_overall"))
            if self.verbose > 0:
                print(f"  [BEST-OVERALL]    New best overall score: {composite:.1f}")

        return True


# ---------------------------------------------------------------------------
# Standalone export utility
# ---------------------------------------------------------------------------

def export_rollout_to_csv(
    env,
    model,
    csv_path: Union[str, Path],
    n_episodes: int = 3,
    seed_start: int = 1000,
) -> Path:
    """Record replay / evaluation rollouts directly to a CSV file."""
    csv_path = Path(csv_path)
    global_step = 0
    with CSVTelemetryLogger(csv_path) as logger:
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=seed_start + ep)
            terminated = truncated = False
            step = 0
            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                step += 1
                global_step += 1

                unwrap = getattr(env, "unwrapped", env)
                components = getattr(unwrap, "_last_reward_components", None) or {}

                logger.log_step(
                    episode=ep,
                    step=step,
                    global_step=global_step,
                    action_raw=action,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    info=info,
                    reward_components=components,
                )
    return csv_path
