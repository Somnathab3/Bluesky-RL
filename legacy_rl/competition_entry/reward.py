"""The three reward candidates of the finalization ablation (Gate 15).

  A -- protected reference. The exact reward the frozen TQC-v1 checkpoint was
       trained with. Never retrained; this is the experimental control.
  B -- clean reward. Same terms and weights as A, minus the two component
       families the audit shows carry little useful learning signal:
       heading-alignment shaping, and the penetration-depth multipliers on the
       LoS/obstacle severity penalties.
  C -- minimal balanced reward. B, plus rebalanced navigation-vs-anticipation:
       progress_weight 5 -> 2 and the predictive-safety PBRS weights 1 -> 3.

What is NOT in this ablation, and why:
  * There is no control-smoothness term to remove. The prompt's candidate
    sketch assumed one, but MarginRewardEnv (the env that actually trained the
    frozen checkpoint) has none -- the smoothness penalty lives only in the
    older PhysicsRewardEnv, which the checkpoint never used. Verified in
    reports/finalization/05_reward_component_audit.md.
  * There are no duplicated safety-margin terms. Each of the three hazard
    families (traffic / obstacle / sector) contributes exactly one event term
    and one occupancy term, all driven by official metric deltas.

The observation and the action mapping are byte-identical across A, B and C.
Only _get_reward changes.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from competition_agent.curriculum.config import RewardConfig
from competition_agent.curriculum.margin_reward import MarginRewardEnv


# --------------------------------------------------------------------- config
def reward_config_a() -> RewardConfig:
    """Candidate A: the frozen TQC-v1 reward, i.e. RewardConfig defaults."""
    return RewardConfig()


def reward_config_b() -> RewardConfig:
    """Candidate B: A with heading-alignment shaping switched off.

    The penetration-depth multipliers are removed in CleanRewardEnv (they are
    hardcoded in _get_reward rather than being config fields).
    """
    return replace(reward_config_a(), heading_alignment_weight=0.0)


def reward_config_c() -> RewardConfig:
    """Candidate C: B, with navigation dominance reduced and anticipatory
    safety strengthened.

    Rationale from the component audit: `progress` carries ~60% of the total
    absolute reward mass while the predictive safety PBRS carries <1%, so the
    agent's gradient is overwhelmingly navigational. 5 -> 2 and 1 -> 3 shifts
    that balance without touching the terms tied to official metrics.
    """
    return replace(
        reward_config_b(),
        progress_weight=2.0,
        w_traffic_pred=3.0,
        w_obs_pred=3.0,
        w_sec_pred=3.0,
    )


REWARD_CONFIGS = {"A": reward_config_a, "B": reward_config_b, "C": reward_config_c,
                  # "S" is candidate A's reward with a physically-honest speed
                  # envelope -- the reward itself is untouched.
                  "S": reward_config_a}


# ------------------------------------------------------------------------ env
class CleanRewardEnv(MarginRewardEnv):
    """MarginRewardEnv with the penetration-depth severity multipliers removed.

    Candidate A multiplies the LoS and obstacle occupancy penalties by
    (1 + 1.5 * depth), where depth is how far inside the protected zone /
    restricted polygon the aircraft is. That multiplier has no counterpart in
    the official score -- the competition counts occupancy *seconds*, not
    depth -- so it biases the agent toward shallow-but-long violations over
    deep-but-brief ones. B and C penalise occupancy linearly, exactly matching
    the shape of the scored metric.

    Everything else -- observation, action mapping, PBRS structure, event
    penalties, mission terms -- is inherited unchanged.
    """

    #: Set on the class so the ablation runner can label checkpoints.
    reward_variant = "B"

    def _get_reward(self, ac_id):
        # Reuse the parent implementation, then correct the two severity terms
        # in place. This keeps exactly one definition of every other component
        # and guarantees B/C cannot drift away from A on the shared terms.
        total = super()._get_reward(ac_id)
        comps = self._last_reward_components

        m = self.metrics[ac_id]
        base = self._reward_baseline
        d_intrusion_time = m["intrusion_time"] - base["intrusion_time"]
        d_obs_time = m["time_in_restricted_area"] - base["time_in_restricted_area"]

        linear_los = -self.reward_cfg.w_los_severity * d_intrusion_time
        linear_obs = -self.reward_cfg.w_obstacle_severity * d_obs_time

        total += (linear_los - comps["los_severity"])
        total += (linear_obs - comps["obstacle_severity"])
        comps["los_severity"] = linear_los
        comps["obstacle_severity"] = linear_obs
        return float(total)


class MinimalBalancedRewardEnv(CleanRewardEnv):
    """Candidate C. Identical code to B; the difference is entirely in the
    RewardConfig weights (progress 2.0, predictive PBRS 3.0)."""

    reward_variant = "C"


class AsymmetricSpeedRewardEnv(MarginRewardEnv):
    """Candidate A's reward with an asymmetric, physically-honest speed envelope.

    The frozen mapping is symmetric about the 150 m/s nominal:
        V_target = 150 + a * delta_v_max
    Widening it symmetrically to [100, 200] is misleading, because the A320 in
    these scenarios is capped by the OpenAP performance model at
    vmax = 163 m/s CAS: commanding 200 yields exactly the same aircraft state as
    commanding 165, so ~37% of the speed action range is physically inert.

    This class maps the action piecewise about the nominal, so both ends of the
    range correspond to states the aircraft can actually reach:

        a >= 0 :  V_target = 150 + a * (v_max - 150)
        a <  0 :  V_target = 150 + a * (150 - v_min)

    a = 0 still means "hold the nominal 150 m/s", exactly as before.
    """

    def __init__(self, *, v_min_ms: float = 100.0, v_max_ms: float = 163.0, **kwargs):
        self.v_min_ms = float(v_min_ms)
        self.v_max_ms = float(v_max_ms)
        # delta_v_max is unused by this class but several call sites pass it.
        kwargs.pop("delta_v_max", None)
        super().__init__(**kwargs)

    def normalized_speed_to_target_mps(self, action) -> float:
        sanitized = float(np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0))
        a = float(np.clip(sanitized, -1.0, 1.0))
        nominal = float(self.ac_spd)
        if a >= 0.0:
            return nominal + a * (self.v_max_ms - nominal)
        return nominal + a * (nominal - self.v_min_ms)


REWARD_ENVS = {
    "A": MarginRewardEnv,
    "B": CleanRewardEnv,
    "C": MinimalBalancedRewardEnv,
    "S": AsymmetricSpeedRewardEnv,
}


def describe(variant: str) -> dict:
    """Machine-readable definition of one candidate, for the frozen manifest."""
    variant = variant.upper()
    cfg = REWARD_CONFIGS[variant]()
    return {
        "variant": variant,
        "env_class": f"{REWARD_ENVS[variant].__module__}.{REWARD_ENVS[variant].__name__}",
        "heading_alignment_weight": cfg.heading_alignment_weight,
        "progress_weight": cfg.progress_weight,
        "time_cost_per_s": cfg.time_cost_per_s,
        "goal_reward": cfg.goal_reward,
        "timeout_penalty": cfg.timeout_penalty,
        "w_traffic_pred": cfg.w_traffic_pred,
        "w_obs_pred": cfg.w_obs_pred,
        "w_sec_pred": cfg.w_sec_pred,
        "r_los_entry": cfg.r_los_entry,
        "w_los_severity": cfg.w_los_severity,
        "r_obstacle_entry": cfg.r_obstacle_entry,
        "w_obstacle_severity": cfg.w_obstacle_severity,
        "r_sector_exit": cfg.r_sector_exit,
        "w_sector_severity": cfg.w_sector_severity,
        "gamma": cfg.gamma,
        "penetration_depth_multiplier": (variant == "A"),
        "components": [
            "goal", "terminal", "progress", "time", "safety_predictive",
            "los_event", "los_severity", "obstacle_event", "obstacle_severity",
            "sector_event", "sector_severity",
        ] + (["heading_alignment"] if cfg.heading_alignment_weight > 0.0 else []),
    }


def make_variant_env(variant: str, **kwargs):
    """Build the training/eval env for candidate 'A', 'B' or 'C'."""
    variant = variant.upper()
    if variant not in REWARD_ENVS:
        raise ValueError(f"unknown reward variant {variant!r}, expected one of {sorted(REWARD_ENVS)}")
    return REWARD_ENVS[variant](
        reward_config=REWARD_CONFIGS[variant](),
        max_intruders=10,
        **kwargs,
    )
