"""Curriculum Scheduler owning difficulty progression, gate evaluation, and resume persistence."""

import json
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional

from competition_agent.curriculum.config import CurriculumConfig, StageSpec, RewardConfig


def get_git_commit() -> Optional[str]:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return None


class CurriculumScheduler:
    """Manages continuous PPO policy difficulty progression and gate evaluation."""

    def __init__(self,
                 initial_stage: int = 0,
                 stress_max_intruders: Optional[int] = None,
                 max_intruders: int = CurriculumConfig.MAX_INTRUDERS,
                 eval_seed: int = CurriculumConfig.EVAL_SEED_START):
        self.stage = initial_stage
        self.stress_max_intruders = stress_max_intruders
        self.max_intruders = max_intruders
        self.eval_seed = eval_seed

        self.spec = CurriculumConfig.get_stage_spec(self.stage)
        self.current_intruders = self.spec.n_intruders

        self.global_timesteps = 0
        self.stage_timesteps = 0
        self.consecutive_pass_windows = 0

        self.episode_buffer = []
        self.prev_window_mean_return: Optional[float] = None

        self.current_checkpoint: Optional[str] = None
        self.best_checkpoint: Optional[str] = None
        self.best_metrics: Dict[str, float] = {}
        self.history: list = []

    def get_stage_spec(self) -> StageSpec:
        return CurriculumConfig.get_stage_spec(self.stage)

    def check_gate_pass(self, eval_results: Dict[str, Any]) -> bool:
        spec = self.get_stage_spec()

        completion_pass = eval_results["completion_rate"] >= spec.min_completion_rate
        restricted_pass = (
            eval_results["restricted_area_events"] <= spec.max_restricted_events and
            eval_results["restricted_area_time"] <= spec.max_restricted_time
        )
        sector_pass = (
            eval_results["sector_exit_events"] <= spec.max_sector_events and
            eval_results["sector_exit_time"] <= spec.max_sector_time
        )

        if spec.stage == 0:
            return completion_pass and restricted_pass and sector_pass

        # Traffic stages (1..15, 99)
        n_episodes = eval_results.get("n_episodes", 50)
        max_los_eps = int(spec.max_los_episodes * (n_episodes / 50.0))
        actual_los_eps = int(round(eval_results["frac_episodes_under_5_0_nm"] * n_episodes))

        los_eps_pass = actual_los_eps <= max_los_eps
        mean_intrusion_pass = eval_results["mean_intrusion_time"] <= spec.max_mean_intrusion_time
        single_intrusion_pass = eval_results["max_single_intrusion_time"] <= spec.max_single_intrusion_time

        return (
            completion_pass and
            restricted_pass and
            sector_pass and
            los_eps_pass and
            mean_intrusion_pass and
            single_intrusion_pass
        )

    def process_training_episode(self, episode_data: Dict[str, Any], min_stage_steps: int = 25_000) -> bool:
        """Processes completed training episodes in non-overlapping 50-episode windows.
        
        Evaluates gate pass criteria and reward stability (mean return >= 0.95 * prev_window_return).
        Returns True if a stage promotion occurred.
        """
        import numpy as np
        self.episode_buffer.append(episode_data)
        if len(self.episode_buffer) < 50:
            return False

        window_episodes = self.episode_buffer[:50]
        self.episode_buffer = self.episode_buffer[50:]

        n_episodes = len(window_episodes)
        completion_count = sum(int(ep.get("waypoint_reached", 0)) for ep in window_episodes)
        completion_rate = completion_count / float(n_episodes)

        restricted_events = sum(int(ep.get("restricted_area_events", 0)) for ep in window_episodes)
        restricted_time = sum(float(ep.get("time_in_restricted_area", 0.0)) for ep in window_episodes)

        sector_events = sum(int(ep.get("sector_exit_events", 0)) for ep in window_episodes)
        sector_time = sum(float(ep.get("time_outside_sector", 0.0)) for ep in window_episodes)

        intrusion_events = sum(int(ep.get("intrusion_events", 0)) for ep in window_episodes)
        intrusion_time = sum(float(ep.get("intrusion_time", 0.0)) for ep in window_episodes)

        los_episodes_count = sum(1 for ep in window_episodes if float(ep.get("intrusion_time", 0.0)) > 0.0)
        frac_episodes_under_5_0_nm = los_episodes_count / float(n_episodes)

        mean_intrusion_time = intrusion_time / float(n_episodes)
        max_single_intrusion_time = max((float(ep.get("intrusion_time", 0.0)) for ep in window_episodes), default=0.0)

        mean_return = float(np.mean([float(ep.get("total_reward", 0.0)) for ep in window_episodes]))

        window_metrics = {
            "n_episodes": n_episodes,
            "completion_rate": completion_rate,
            "restricted_area_events": restricted_events,
            "restricted_area_time": restricted_time,
            "sector_exit_events": sector_events,
            "sector_exit_time": sector_time,
            "intrusion_events": intrusion_events,
            "intrusion_time": intrusion_time,
            "frac_episodes_under_5_0_nm": frac_episodes_under_5_0_nm,
            "mean_intrusion_time": mean_intrusion_time,
            "max_single_intrusion_time": max_single_intrusion_time,
            "mean_return": mean_return,
        }

        gate_passed = self.check_gate_pass(window_metrics)

        # Check reward stability
        if self.prev_window_mean_return is not None and self.prev_window_mean_return < 0:
            reward_stable = mean_return >= (self.prev_window_mean_return * 1.05) if mean_return < 0 else True
        elif self.prev_window_mean_return is not None:
            reward_stable = mean_return >= (self.prev_window_mean_return * 0.95)
        else:
            reward_stable = True

        self.prev_window_mean_return = mean_return

        passed = gate_passed and reward_stable
        return self.evaluate_and_update(window_metrics, override_passed=passed, min_stage_steps=min_stage_steps)

    def evaluate_and_update(self, eval_results: Dict[str, Any], override_passed: Optional[bool] = None, min_stage_steps: int = 0) -> bool:
        """Evaluates results against gate requirements.
        Returns True if a stage promotion occurred.
        """
        passed = override_passed if override_passed is not None else self.check_gate_pass(eval_results)
        self.history.append({
            "stage": self.stage,
            "current_intruders": self.current_intruders,
            "global_timesteps": self.global_timesteps,
            "stage_timesteps": self.stage_timesteps,
            "passed": passed,
            "consecutive_pass_windows": self.consecutive_pass_windows + (1 if passed else 0),
            "metrics": eval_results,
        })

        promoted = False
        spec = self.get_stage_spec()
        if passed and self.stage_timesteps >= min_stage_steps:
            self.consecutive_pass_windows += 1
            if self.consecutive_pass_windows >= spec.consecutive_pass_required:
                promoted = True
                print(f"\n[Curriculum] Stage {self.stage} Gate: PASS [{self.consecutive_pass_windows}/{spec.consecutive_pass_required}] -> PROMOTING to Stage {self.stage + 1}!")
                self._advance_stage()
            else:
                print(f"\n[Curriculum] Stage {self.stage} Gate: PASS [{self.consecutive_pass_windows}/{spec.consecutive_pass_required}] -> Confirmation required. Remaining at Stage {self.stage}.")
        else:
            self.consecutive_pass_windows = 0
            if passed and self.stage_timesteps < min_stage_steps:
                print(f"\n[Curriculum] Stage {self.stage} Gate: PASS (Waiting for min stage steps {self.stage_timesteps}/{min_stage_steps}).")
            else:
                print(f"\n[Curriculum] Stage {self.stage} Gate: FAIL -> Remaining at Stage {self.stage}.")

        return promoted

    def _advance_stage(self):
        self.consecutive_pass_windows = 0
        self.stage_timesteps = 0

        if self.stage == 0:
            self.stage = 1
        elif 1 <= self.stage < 10:
            self.stage += 1
        elif self.stage == 10:
            if self.stress_max_intruders and self.stress_max_intruders > 10:
                self.stage = 11
            else:
                self.stage = 99  # FINAL_OFFICIAL stage
        elif 11 <= self.stage < (self.stress_max_intruders or 15):
            self.stage += 1
        elif self.stage == (self.stress_max_intruders or 15):
            self.stage = 99  # stress completed, enter FINAL_OFFICIAL

        self.spec = CurriculumConfig.get_stage_spec(self.stage)
        self.current_intruders = self.spec.n_intruders

    def save_state(self, filepath: Path, reward_cfg: RewardConfig, current_checkpoint: str = None, best_checkpoint: str = None):
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "git_commit": get_git_commit(),
            "current_stage": self.stage,
            "current_intruders": self.current_intruders,
            "global_timesteps": self.global_timesteps,
            "stage_timesteps": self.stage_timesteps,
            "consecutive_pass_windows": self.consecutive_pass_windows,
            "stress_max_intruders": self.stress_max_intruders,
            "current_checkpoint": current_checkpoint or self.current_checkpoint,
            "best_checkpoint": best_checkpoint or self.best_checkpoint,
            "reward_weights": reward_cfg.__dict__,
            "evaluation_seed": self.eval_seed,
            "MAX_INTRUDERS": self.max_intruders,
            "training_history": self.history,
        }
        with open(filepath, "w") as f:
            json.dump(state, f, indent=2)

    @classmethod
    def load_state(cls, filepath: Path) -> tuple["CurriculumScheduler", Dict[str, Any]]:
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            data = json.load(f)

        scheduler = cls(
            initial_stage=data["current_stage"],
            stress_max_intruders=data.get("stress_max_intruders"),
            max_intruders=data.get("MAX_INTRUDERS", CurriculumConfig.MAX_INTRUDERS),
            eval_seed=data.get("evaluation_seed", CurriculumConfig.EVAL_SEED_START),
        )
        scheduler.current_intruders = data["current_intruders"]
        scheduler.global_timesteps = data["global_timesteps"]
        scheduler.stage_timesteps = data["stage_timesteps"]
        scheduler.consecutive_pass_windows = data["consecutive_pass_windows"]
        scheduler.current_checkpoint = data.get("current_checkpoint")
        scheduler.best_checkpoint = data.get("best_checkpoint")
        scheduler.history = data.get("training_history", [])
        return scheduler, data
