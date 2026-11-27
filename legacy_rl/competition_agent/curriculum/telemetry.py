"""CSV logging and metric telemetry export for adaptive curriculum training."""

import csv
from pathlib import Path
from typing import Dict, Any, List, Optional
from stable_baselines3.common.callbacks import BaseCallback


TELEMETRY_FIELDNAMES = [
    "curriculum_stage", "n_intruders", "global_timestep",
    "waypoint_reached", "flight_time",
    "intrusion_events", "intrusion_time", "minimum_separation_nm",
    "warning_entries_under_6_5_nm", "time_under_6_5_nm", "min_dcpa_nm", "min_tcpa_s",
    "restricted_area_events", "restricted_area_time", "min_obstacle_clearance_nm",
    "sector_exit_events", "sector_exit_time", "min_sector_clearance_nm",
    "reward_goal", "reward_timeout", "reward_progress", "reward_heading", "reward_time", "reward_smooth",
    "reward_traffic_predictive", "reward_traffic_margin", "reward_los_entry", "reward_los_depth", "reward_los_occupancy",
    "reward_obstacle_predictive", "reward_obstacle_margin", "reward_obstacle_entry", "reward_obstacle_occupancy",
    "reward_sector_predictive", "reward_sector_margin", "reward_sector_exit", "reward_sector_occupancy",
    "mean_heading_action", "mean_speed_action", "action_total_variation",
]


class CurriculumTelemetryLogger:
    """Writes evaluation telemetry records to CSV."""

    def __init__(self, log_path: Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_header = not self.log_path.exists()

    def log_evaluation(self, stage: int, n_intruders: int, global_timestep: int, metrics: Dict[str, Any]):
        row = {
            "curriculum_stage": stage,
            "n_intruders": n_intruders,
            "global_timestep": global_timestep,
            "waypoint_reached": metrics.get("completion_rate", 0.0),
            "flight_time": metrics.get("mean_flight_time", 0.0),
            "intrusion_events": metrics.get("intrusion_events", 0),
            "intrusion_time": metrics.get("intrusion_time", 0.0),
            "minimum_separation_nm": metrics.get("mean_min_separation_nm", 0.0),
            "warning_entries_under_6_5_nm": metrics.get("frac_episodes_under_6_5_nm", 0.0),
            "time_under_6_5_nm": metrics.get("mean_time_6_0_to_6_5_s", 0.0) + metrics.get("mean_time_5_5_to_6_0_s", 0.0) + metrics.get("mean_time_5_0_to_5_5_s", 0.0),
            "min_dcpa_nm": metrics.get("min_dcpa_nm", 0.0),
            "min_tcpa_s": metrics.get("min_tcpa_s", 0.0),
            "restricted_area_events": metrics.get("restricted_area_events", 0),
            "restricted_area_time": metrics.get("restricted_area_time", 0.0),
            "min_obstacle_clearance_nm": metrics.get("min_obstacle_clearance_nm", 0.0),
            "sector_exit_events": metrics.get("sector_exit_events", 0),
            "sector_exit_time": metrics.get("sector_exit_time", 0.0),
            "min_sector_clearance_nm": metrics.get("min_sector_clearance_nm", 0.0),
            "reward_goal": 0.0,
            "reward_timeout": 0.0,
            "reward_progress": 0.0,
            "reward_heading": 0.0,
            "reward_time": 0.0,
            "reward_smooth": 0.0,
            "reward_traffic_predictive": 0.0,
            "reward_traffic_margin": 0.0,
            "reward_los_entry": 0.0,
            "reward_los_depth": 0.0,
            "reward_los_occupancy": 0.0,
            "reward_obstacle_predictive": 0.0,
            "reward_obstacle_margin": 0.0,
            "reward_obstacle_entry": 0.0,
            "reward_obstacle_occupancy": 0.0,
            "reward_sector_predictive": 0.0,
            "reward_sector_margin": 0.0,
            "reward_sector_exit": 0.0,
            "reward_sector_occupancy": 0.0,
            "mean_heading_action": metrics.get("mean_heading_action", 0.0),
            "mean_speed_action": metrics.get("mean_speed_action", 0.0),
            "action_total_variation": metrics.get("action_total_variation", 0.0),
        }

        with open(self.log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=TELEMETRY_FIELDNAMES)
            if self._write_header:
                writer.writeheader()
                self._write_header = False
            writer.writerow(row)
