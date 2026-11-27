"""The v2 training reward. Purely a training signal; the scored metrics are
read from the untouched scoring layer and never modified.

    R = goal + timeout
      + progress * d(goal distance)            [potential difference]
      + time cost
      + gamma * Phi(s') - Phi(s)               [straight-ahead clearance potential, off by default]
      - w_margin * max_channel(buffer penetration fraction)
      + first-violation penalty (once per episode: the clean/unclean cliff)
      + event penalties (equal across channels, spawn-grace on traffic)
      + severity * seconds in violation * (1 + 1.5 * depth)

Design notes relative to v1: equalised event penalties close
the "cheapest rule to break" valve; the margin band moves the optimum off the
hazard surface; the spawn grace stops the policy being punished for geometry
it cannot change.
"""

from __future__ import annotations

import numpy as np

from .config import RewardConfig


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class RewardTracker:
    def __init__(self, cfg: RewardConfig):
        self.cfg = cfg
        self.prev_goal_dist = None
        self.prev_potential = 0.0
        self.components = {}

    def potential(self, ctx):
        c = self.cfg
        risk_obs = _sigmoid((c.potential_warning_nm - ctx.ahead["obstacle"]) / c.potential_sigma_nm)
        risk_sec = _sigmoid((c.potential_warning_nm - ctx.ahead["sector"]) / c.potential_sigma_nm)
        risk_traf = _sigmoid((c.traffic_buffer_nm - ctx.ahead["traffic"]) / 0.75)
        return -c.w_potential * float(max(risk_obs, risk_sec, risk_traf))

    def margin_fraction(self, ctx):
        c = self.cfg

        def frac(clear, buf):
            if not np.isfinite(clear):
                return 0.0
            return float(np.clip(1.0 - clear / buf, 0.0, 1.0))

        obstacle = float(ctx.obstacle_clear_each.min()) if ctx.obstacle_clear_each.size else np.inf
        return max(frac(obstacle, c.obstacle_buffer_nm),
                   frac(ctx.sector_clear, c.sector_buffer_nm),
                   frac(ctx.traffic_sep_min, c.traffic_buffer_nm))

    def reset(self, ctx):
        self.prev_goal_dist = ctx.goal_dist_nm
        self.prev_potential = self.potential(ctx)
        self.components = {}
        self.episode_violated = False

    def step(self, metrics, baseline, ctx, time_limit_s, dt_s, offset_fraction=0.0):
        c = self.cfg
        reached = bool(metrics["waypoint_reached"] - baseline["waypoint_reached"])
        truncated_now = metrics["flight_time"] >= time_limit_s
        terminal = reached or truncated_now

        r_goal = c.goal_reward if reached else 0.0
        r_timeout = c.timeout_penalty if (truncated_now and not reached) else 0.0

        r_progress = c.progress_weight * (self.prev_goal_dist - ctx.goal_dist_nm)
        self.prev_goal_dist = ctx.goal_dist_nm
        r_time = c.time_cost_per_s * dt_s
        r_offset = -c.w_offset * float(abs(offset_fraction))

        phi = 0.0 if terminal else self.potential(ctx)
        r_potential = c.gamma * phi - self.prev_potential
        self.prev_potential = phi

        r_margin = -c.w_margin * self.margin_fraction(ctx)

        d_los_ev = metrics["intrusion_events"] - baseline["intrusion_events"]
        d_los_t = metrics["intrusion_time"] - baseline["intrusion_time"]
        d_obs_ev = metrics["restricted_area_events"] - baseline["restricted_area_events"]
        d_obs_t = metrics["time_in_restricted_area"] - baseline["time_in_restricted_area"]
        d_sec_ev = metrics["sector_exit_events"] - baseline["sector_exit_events"]
        d_sec_t = metrics["time_outside_sector"] - baseline["time_outside_sector"]

        spawn = metrics["flight_time"] <= c.spawn_grace_s
        r_los_event = 0.0 if spawn else c.r_los_entry * float(d_los_ev)
        los_depth = max(0.0, -ctx.traffic_sep_min / 5.0) if np.isfinite(ctx.traffic_sep_min) else 0.0
        r_los_sev = -c.w_los_severity * d_los_t * (1.0 + 1.5 * los_depth)

        r_obs_event = c.r_obstacle_entry * float(d_obs_ev)
        obs_depth = min(c.depth_clip_nm, max(0.0, -float(ctx.obstacle_clear_each.min()))) if ctx.obstacle_clear_each.size else 0.0
        r_obs_sev = -c.w_obstacle_severity * d_obs_t * (1.0 + 1.5 * obs_depth)

        r_sec_event = c.r_sector_exit * float(d_sec_ev)
        r_sec_sev = -c.w_sector_severity * d_sec_t

        # first violation of the episode (spawn-grace intrusions excluded)
        new_violation = (d_obs_ev + d_sec_ev) > 0 or (d_los_ev > 0 and not spawn)
        r_first = 0.0
        if new_violation and not self.episode_violated:
            r_first = c.r_first_violation
            self.episode_violated = True

        self.components = {
            "first_violation": r_first,
            "goal": r_goal, "timeout": r_timeout, "progress": r_progress, "time": r_time,
            "offset": r_offset, "potential": r_potential, "margin": r_margin,
            "los_event": r_los_event, "los_severity": r_los_sev,
            "obstacle_event": r_obs_event, "obstacle_severity": r_obs_sev,
            "sector_event": r_sec_event, "sector_severity": r_sec_sev,
        }
        violated = (d_los_ev + d_obs_ev + d_sec_ev) > 0 or (d_los_t + d_obs_t + d_sec_t) > 0
        return float(sum(self.components.values())) * c.reward_scale, violated
