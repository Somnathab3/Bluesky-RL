"""Frozen configuration for the final competition entry.

Every number here was read out of the code that actually produced the frozen
TQC-v1 checkpoint (verified in reports/finalization/01_observation_audit.md and
02_action_audit.md); nothing is copied from prose documentation.

This module also owns the seed-42 protection policy (Gate 11).
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- competition
# Fixed by the organizers. Never change these; they are asserted in
# tests/test_competition_compliance.py against the upstream env classes.
OFFICIAL = {
    "intrusion_distance_nm": 5.0,      # separation criterion
    "distance_margin_km": 5.0,         # waypoint capture radius
    "episode_time_limit_s": 3000.0,    # episode horizon
    "metric_sampling_dt_s": 1.0,       # _update_metrics runs every sim step
    "sa_n_intruders": 10,
    "sa_n_obstacles": 5,
    "ma_n_agents": 10,
    "ma_n_obstacles": 5,
}

# The nine values the official _get_info returns. total_reward is a
# participant-defined training diagnostic, not a competition score.
OFFICIAL_METRIC_KEYS = [
    "waypoint_reached", "flight_time",
    "intrusion_events", "intrusion_time",
    "restricted_area_events", "time_in_restricted_area",
    "sector_exit_events", "time_outside_sector",
]
SCORED_KEYS = OFFICIAL_METRIC_KEYS          # alias, for readability
CSV_KEYS = OFFICIAL_METRIC_KEYS + ["total_reward"]

# ------------------------------------------------------------------ MDP knobs
# Participant-facing tuning surface, frozen at the values the checkpoint used.
MDP = {
    "max_intruders": 10,          # observation traffic slots
    "max_obstacles": 5,
    "n_sector_points": 12,
    "observation_dim": 241,       # flattened; 44 Dict keys. Asserted by
    "observation_keys": 44,       # tests/test_competition_entry.py and by the
                                  # live-env check in train_c3. Was 246/45 for
                                  # an obstacle_cone_margin key that
                                  # hazard_margin reads defensively but no
                                  # observation wrapper ever emits -- only
                                  # traffic_cone_margin is produced.
    "d_heading_deg": 45.0,        # V_hdg = hdg + a_hdg * 45 deg
    "ac_spd_ms": 150.0,           # V_nominal
    "delta_v_max_ms": 15.0,       # V_target = 150 + clip(a_spd,-1,1)*15
    "speed_min_ms": 135.0,
    "speed_max_ms": 165.0,
    "action_frequency": 10,       # sim steps (= seconds) per agent action
    "sim_dt_s": 1.0,
}

# --------------------------------------------------------------------- seeds
OFFICIAL_SEED = 42                # RESERVED: final reporting only
DEV_SEEDS = (1042, 2042, 3042)    # development / model selection
DEV_TRAIN_SEED = 1042
DEV_EVAL_SEED = 2042
MA_DEV_SEED = 3042

_PROTECTED_MODES = {"train", "development", "dev", "tune", "ablation", "debug"}


class SeedProtectionError(RuntimeError):
    """Raised when seed 42 is requested outside official final reporting."""


def assert_seed_allowed(seed: int | None, mode: str) -> None:
    """Gate 11: this legacy pipeline keeps seed 42 for the final official evaluation.

    Training, tuning, debugging or development evaluation that asks for seed 42
    is refused, so that seed stays an independent final check here.
    """
    if seed is None:
        return
    if int(seed) == OFFICIAL_SEED and mode.lower() in _PROTECTED_MODES:
        raise SeedProtectionError(
            f"Seed {OFFICIAL_SEED} is reserved for the final official evaluation "
            f"and must never be used in mode {mode!r} (training / tuning / "
            f"development evaluation / model selection).\n"
            f"Use a development seed instead: {list(DEV_SEEDS)}.\n"
            f"Only mode='official' may use seed {OFFICIAL_SEED}."
        )
