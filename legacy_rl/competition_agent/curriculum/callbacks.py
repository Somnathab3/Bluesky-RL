"""Checkpoint selection and SB3 callbacks for adaptive curriculum training."""

from pathlib import Path
from typing import Dict, Any, Optional
import shutil

from stable_baselines3.common.callbacks import BaseCallback
from competition_agent.curriculum.scheduler import CurriculumScheduler
from competition_agent.curriculum.telemetry import CurriculumTelemetryLogger


class CheckpointManager:
    """Manages artifact checkpoint saving according to Section 17 standards:
    - latest.zip
    - best_completion.zip
    - best_safety.zip
    - best_feasible.zip
    - stage_<k>_passed.zip
    """

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.best_completion: float = -1.0
        self.best_safety_tuple: tuple = (float("inf"), float("inf"))  # (intrusion_events, intrusion_time)
        self.best_feasible_tuple: Optional[tuple] = None  # (int_events, int_time, restr_events, restr_time, sec_events, sec_time, flight_time)

    def update(self, model, metrics: Dict[str, Any], scheduler: CurriculumScheduler, stage_promoted: bool, prev_stage: int):
        # 1. Always save latest.zip
        latest_path = self.run_dir / "latest.zip"
        model.save(str(latest_path.with_suffix("")))
        env = model.get_env()
        if env is not None and hasattr(env, "save"):
            try:
                env.save(str(self.run_dir / "vec_normalize.pkl"))
            except Exception:
                pass

        completion = metrics.get("completion_rate", 0.0)
        int_events = metrics.get("intrusion_events", 0)
        int_time = metrics.get("intrusion_time", 0.0)
        restr_events = metrics.get("restricted_area_events", 0)
        restr_time = metrics.get("restricted_area_time", 0.0)
        sec_events = metrics.get("sector_exit_events", 0)
        sec_time = metrics.get("sector_exit_time", 0.0)
        flight_time = metrics.get("mean_flight_time", 0.0)

        # 2. Best completion
        if completion > self.best_completion:
            self.best_completion = completion
            model.save(str((self.run_dir / "best_completion").with_suffix("")))

        # 3. Best safety
        safety_tuple = (int_events, int_time)
        if safety_tuple < self.best_safety_tuple:
            self.best_safety_tuple = safety_tuple
            model.save(str((self.run_dir / "best_safety").with_suffix("")))

        # 4. Best feasible
        target_completion = scheduler.get_stage_spec().min_completion_rate
        if completion >= target_completion:
            feasible_tuple = (int_events, int_time, restr_events, restr_time, sec_events, sec_time, flight_time)
            if self.best_feasible_tuple is None or feasible_tuple < self.best_feasible_tuple:
                self.best_feasible_tuple = feasible_tuple
                model.save(str((self.run_dir / "best_feasible").with_suffix("")))

        # 5. Stage passed checkpoint
        if stage_promoted:
            stage_passed_path = self.run_dir / f"stage_{prev_stage}_passed.zip"
            model.save(str(stage_passed_path.with_suffix("")))


import csv

class TrainingEpisodeCallback(BaseCallback):
    """Logs per-episode training completion metrics to train_telemetry.csv in real time."""

    def __init__(self, log_path: Path, verbose: int = 0):
        super().__init__(verbose)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_header = not self.log_path.exists()
        self.episode_count = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self.episode_count += 1
                ep_info = info["episode"]
                row = {
                    "episode": self.episode_count,
                    "global_timestep": self.num_timesteps,
                    "reward": ep_info.get("r", 0.0),
                    "length": ep_info.get("l", 0),
                }
                with open(self.log_path, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=["episode", "global_timestep", "reward", "length"])
                    if self._write_header:
                        writer.writeheader()
                        self._write_header = False
                    writer.writerow(row)
        return True
