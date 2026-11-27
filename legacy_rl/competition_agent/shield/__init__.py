"""Inference-time safety shield: forward projection, feasibility vetting, hysteresis.

Nothing in this package touches training, the reward, or the scored metrics. The
shield substitutes an action before `_get_action` runs; `_update_metrics` is
never reached by any code here.
"""
from competition_agent.shield.projector import (
    TURN_K,
    ACCEL_MAX_MS,
    DECEL_MAX_MS,
    V_NOMINAL_MS,
    DELTA_V_MAX_MS,
    D_HEADING_DEG,
    turn_ceiling_deg,
    project_step,
    speed_target_symmetric,
    speed_target_asymmetric,
)

__all__ = [
    "TURN_K", "ACCEL_MAX_MS", "DECEL_MAX_MS", "V_NOMINAL_MS", "DELTA_V_MAX_MS",
    "D_HEADING_DEG", "turn_ceiling_deg", "project_step",
    "speed_target_symmetric", "speed_target_asymmetric",
]
