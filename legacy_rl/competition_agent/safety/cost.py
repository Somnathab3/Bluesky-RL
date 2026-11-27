"""The constraint signal for Lagrangian training.

WHY A MARGIN BAND
-----------------
The obvious cost -- "seconds actually in violation" -- has a degenerate
optimum: skim the boundary at zero clearance and collect zero cost. That is
precisely the behaviour the SWA screen exposed. Across 29 pinned checkpoints,
50-59 episodes flip clean/unsafe under a mean action perturbation of 0.0005,
and they flip symmetrically. Those episodes sit ON the constraint surface.

So cost accrues in two parts:

    cost = violation_seconds + margin_weight * margin_seconds

where ``margin_seconds`` counts time spent inside a buffer around each hazard
but not yet in violation. Driving that to zero requires standing OFF the
surface, which is what moves the decision boundary away from the knife-edge
scenarios rather than jittering the policy on top of them.

WHAT IS MEASURED
----------------
``violation_seconds`` comes straight from the official metric deltas the env
already maintains (``intrusion_time``, ``time_in_restricted_area``,
``time_outside_sector``), so the hard term is exactly the scored quantity --
never a proxy for it.

``margin_seconds`` is computed from the same true polygon geometry the shield
work validated (competition_agent/shield/geometry.py), evaluated on committed
sim state at the step boundary. It is a per-step sample, not an integral: the
env advances 10 one-second sim steps per control step and only the boundary is
observable from a wrapper, so margin occupancy is approximated as
``step_seconds * (fraction of buffer penetrated)``.

This module never touches ``_update_metrics``, ``_get_info``, termination, or
the action. It reads state and emits a scalar into ``info``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from competition_agent.shield.geometry import HazardField, latlong_to_nm


@dataclass
class CostConfig:
    """Buffer widths are in NM; the 5 NM separation minimum is the env's own."""

    obstacle_buffer_nm: float = 0.75
    sector_buffer_nm: float = 0.75
    traffic_buffer_nm: float = 1.00

    #: Weight on buffer occupancy relative to true violation seconds. Below 1.0
    #: so a real violation always costs more than approaching one.
    margin_weight: float = 0.35

    #: Divides the raw per-step cost. 10.0 maps "one full control step entirely
    #: in violation" to 1.0, keeping the cost critic's targets O(1).
    normalizer: float = 10.0

    step_seconds: float = 10.0


class CostTracker:
    """Per-episode cost accounting for one aircraft.

    Usage per control step, AFTER ``env.step`` has committed the sim state:

        tracker.reset(env)              # once per episode, after env.reset
        cost = tracker.step_cost(env)   # once per control step
    """

    def __init__(self, config: CostConfig | None = None):
        self.cfg = config or CostConfig()
        self.hz: HazardField | None = None
        self._prev = None
        self.episode_violation_s = 0.0
        self.episode_margin_s = 0.0
        self.episode_cost = 0.0

    # ------------------------------------------------------------------ setup
    def reset(self, env):
        env = getattr(env, "unwrapped", env)
        self.hz = HazardField.from_env(env)
        self._prev = self._metric_snapshot(env)
        self.episode_violation_s = 0.0
        self.episode_margin_s = 0.0
        self.episode_cost = 0.0

    @staticmethod
    def _metric_snapshot(env):
        m = env.metrics[env.agent]
        return (float(m["intrusion_time"]),
                float(m["time_in_restricted_area"]),
                float(m["time_outside_sector"]))

    # ------------------------------------------------------------------- cost
    def _margin_fraction(self, env):
        """How deep into the buffer the aircraft sits, in [0, 1] per channel.

        1.0 means at or past the hazard boundary; 0.0 means at least a full
        buffer width clear. Returns the max across channels, so the binding
        constraint drives the cost.
        """
        import bluesky as bs

        cfg = self.cfg
        idx = bs.traf.id2idx(env.agent)
        center = self.hz.center
        x, y = latlong_to_nm(center, bs.traf.lat[idx], bs.traf.lon[idx])
        px, py = np.array([float(x)]), np.array([float(y)])

        obstacle = float(self.hz.obstacle_clearance_nm(px, py)[0])
        sector = float(self.hz.sector_clearance_nm(px, py)[0])

        ids = [bs.traf.id2idx(i) for i in env.intruder_ids]
        ids = [j for j in ids if j >= 0]
        if ids:
            ix, iy = latlong_to_nm(center, bs.traf.lat[ids], bs.traf.lon[ids])
            traffic = float(self.hz.traffic_clearance_nm(
                px, py, np.asarray(ix)[None, :], np.asarray(iy)[None, :])[0])
        else:
            traffic = np.inf

        def frac(clearance, buffer_nm):
            if not np.isfinite(clearance):
                return 0.0
            return float(np.clip(1.0 - clearance / buffer_nm, 0.0, 1.0))

        return max(frac(obstacle, cfg.obstacle_buffer_nm),
                   frac(sector, cfg.sector_buffer_nm),
                   frac(traffic, cfg.traffic_buffer_nm))

    def step_cost(self, env):
        """Cost for the control step that just completed. Non-negative."""
        env = getattr(env, "unwrapped", env)
        cfg = self.cfg

        now = self._metric_snapshot(env)
        violation_s = sum(max(0.0, n - p) for n, p in zip(now, self._prev))
        self._prev = now

        margin_s = cfg.step_seconds * self._margin_fraction(env)

        raw = violation_s + cfg.margin_weight * margin_s
        cost = raw / cfg.normalizer

        self.episode_violation_s += violation_s
        self.episode_margin_s += margin_s
        self.episode_cost += cost
        return float(cost)
