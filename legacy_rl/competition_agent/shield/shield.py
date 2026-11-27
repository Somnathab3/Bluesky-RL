"""Three-step feasibility shield with side-commitment latch.

Inference-time only. Substitutes an action before ``_get_action`` runs; the
policy weights and ``_update_metrics`` are never touched, so removing the
wrapper restores the unshielded result exactly.

WHY THREE STEPS
---------------
Lateral displacement under a max-rate turn grows as t^2, so lookahead depth is
the dominant design parameter:

    10 s ->   236 m      30 s -> 1986 m
    20 s ->   921 m      40 s -> 3325 m

The feasibility census over the 352 recorded violation windows
(reports/finalization/sa_v1_parquet_forensics/) gives a median obstacle deficit
of 304 m and a p90 of 956 m, against a p90 required lead of 30 s. One step buys
236 m and would miss over half of obstacle violations before any tuning. Three
steps covers p90 on every channel.

WHY THE LATCH
-------------
That t^2 accumulation only happens if the turn direction is held. Failing
episodes show 41-148 heading reversals, which collapses the integral to nearly
zero. Only 5.2 percent of sampled moments in violation windows have two hazards
simultaneously tight, so there is almost always free space to commit to.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from competition_agent.shield.geometry import HazardField, latlong_to_nm
from competition_agent.shield.projector import project_step, speed_target_symmetric

NM2M = 1852.0


@dataclass
class ShieldConfig:
    """Every threshold here is a tunable. Fit them on the pooled dev seeds
    (2042/3042/5042) under the PINNED scenario harness (evaluate_parallel), then
    freeze before any seed-42 run."""

    horizon_steps: int = 3
    samples_per_step: int = 10          # 1 s, matching the metric's sampling rate

    obstacle_margin_nm: float = 0.30
    sector_margin_nm: float = 0.30
    traffic_margin_nm: float = 0.25

    n_heading_candidates: int = 13
    n_speed_candidates: int = 5

    latch_release_nm: float = 1.50
    latch_max_steps: int = 12

    decel_bonus: float = 0.15           # prefers slowing: it buys ~22% more turn rate
    deviation_weight: float = 1.0       # stay close to the policy's intent


@dataclass
class ShieldStats:
    steps: int = 0
    interventions: int = 0
    infeasible: int = 0
    latch_engaged: int = 0
    per_channel: dict = field(
        default_factory=lambda: {"obstacle": 0, "sector": 0, "traffic": 0})

    def as_dict(self):
        d = {"steps": self.steps, "interventions": self.interventions,
             "infeasible": self.infeasible, "latch_engaged": self.latch_engaged,
             "intervention_rate": self.interventions / max(self.steps, 1)}
        d.update({f"trigger_{k}": v for k, v in self.per_channel.items()})
        return d


class Shield:
    """Vets one action per control step against the projected hazard field."""

    def __init__(self, hazards: HazardField, config: ShieldConfig | None = None,
                 speed_target=speed_target_symmetric):
        self.hz = hazards
        self.cfg = config or ShieldConfig()
        self.speed_target = speed_target
        self.stats = ShieldStats()
        self._latch_sign = 0
        self._latch_age = 0

    # -------------------------------------------------------------- rollout
    def _rollout(self, state, a_heading, a_speed):
        """Ownship track in the NM frame, one sample per second over the horizon.

        The action is held across the whole horizon: the shield can only vouch
        for what it would itself keep commanding, and holding is exactly the
        committed-evasion assumption the t^2 argument depends on.
        """
        cfg = self.cfg
        x, y = state["x"], state["y"]
        hdg, cas, tas = state["hdg"], state["cas"], state["tas"]
        xs, ys = [], []
        for _ in range(cfg.horizon_steps):
            h, c, t = project_step(hdg, cas, tas, a_heading, a_speed,
                                   dt_s=1.0, n=cfg.samples_per_step,
                                   speed_target=self.speed_target)
            for i in range(cfg.samples_per_step):
                step_nm = t[i] / NM2M
                x += step_nm * np.cos(np.radians(h[i]))
                y += step_nm * np.sin(np.radians(h[i]))
                xs.append(x)
                ys.append(y)
            hdg, cas, tas = h[-1], c[-1], t[-1]
        return np.asarray(xs), np.asarray(ys)

    def _intruder_tracks(self, state):
        """Intruders propagated at constant heading and speed.

        They actually fly ADDWPT routes and can turn, so this is exact only
        between waypoints. Over a 30 s horizon (about 2.4 NM) that holds for
        most legs, but it is the least-validated assumption in the shield.
        """
        n = self.cfg.horizon_steps * self.cfg.samples_per_step
        ix, iy = state["int_x"], state["int_y"]
        if ix.size == 0:
            return np.empty((n, 0)), np.empty((n, 0))
        t = np.arange(1, n + 1)[:, None]
        step_nm = state["int_tas"][None, :] / NM2M
        hx = np.cos(np.radians(state["int_hdg"]))[None, :]
        hy = np.sin(np.radians(state["int_hdg"]))[None, :]
        return ix[None, :] + step_nm * t * hx, iy[None, :] + step_nm * t * hy

    # ------------------------------------------------------------ evaluation
    def _margins(self, state, a_heading, a_speed, int_x, int_y):
        px, py = self._rollout(state, a_heading, a_speed)
        return {
            "obstacle": float(self.hz.obstacle_clearance_nm(px, py).min()),
            "sector": float(self.hz.sector_clearance_nm(px, py).min()),
            "traffic": float(self.hz.traffic_clearance_nm(px, py, int_x, int_y).min()),
        }

    def _safe(self, m):
        c = self.cfg
        return (m["obstacle"] >= c.obstacle_margin_nm
                and m["sector"] >= c.sector_margin_nm
                and m["traffic"] >= c.traffic_margin_nm)

    def _worst(self, m):
        c = self.cfg
        return min(m["obstacle"] - c.obstacle_margin_nm,
                   m["sector"] - c.sector_margin_nm,
                   m["traffic"] - c.traffic_margin_nm)

    # ----------------------------------------------------------------- main
    def filter(self, state, action):
        """Return (action, info). ``state`` comes from ``snapshot_state``."""
        cfg = self.cfg
        self.stats.steps += 1
        a_raw = np.clip(np.nan_to_num(np.asarray(action, dtype=float)), -1.0, 1.0)

        int_x, int_y = self._intruder_tracks(state)
        m_raw = self._margins(state, a_raw[0], a_raw[1], int_x, int_y)

        if self._safe(m_raw):
            if self._latch_sign and m_raw["obstacle"] >= cfg.latch_release_nm:
                self._latch_sign, self._latch_age = 0, 0
            return a_raw.astype(np.float32), {"intervened": False, "margins": m_raw}

        for key, value in m_raw.items():
            if value < getattr(cfg, f"{key}_margin_nm"):
                self.stats.per_channel[key] += 1

        headings = np.linspace(-1.0, 1.0, cfg.n_heading_candidates)
        speeds = np.linspace(-1.0, 1.0, cfg.n_speed_candidates)

        best, best_score, best_m = None, -np.inf, None
        best_feasible = False
        for ah in headings:
            if self._latch_sign and np.sign(ah) == -self._latch_sign and ah != 0.0:
                continue                      # hold the committed side
            for asp in speeds:
                m = self._margins(state, ah, asp, int_x, int_y)
                feasible = self._safe(m)
                dev = abs(ah - a_raw[0]) + abs(asp - a_raw[1])
                score = ((1000.0 if feasible else 0.0)
                         + self._worst(m)
                         - cfg.deviation_weight * dev
                         + cfg.decel_bonus * (-asp))
                if score > best_score:
                    best = (ah, asp)
                    best_score, best_m, best_feasible = score, m, feasible

        if best is None:                      # latch blocked every candidate
            self._latch_sign = 0
            return a_raw.astype(np.float32), {"intervened": False, "margins": m_raw}

        self.stats.interventions += 1
        if not best_feasible:
            self.stats.infeasible += 1

        if self._latch_sign == 0 and best[0] != 0.0:
            self._latch_sign = int(np.sign(best[0]))
            self._latch_age = 0
            self.stats.latch_engaged += 1
        else:
            self._latch_age += 1
            if self._latch_age > cfg.latch_max_steps:
                self._latch_sign, self._latch_age = 0, 0

        return (np.asarray(best, dtype=np.float32),
                {"intervened": True, "margins": best_m, "margins_raw": m_raw,
                 "feasible": best_feasible, "latch": self._latch_sign})

    def reset(self):
        self._latch_sign = 0
        self._latch_age = 0


def snapshot_state(env, hazards: HazardField):
    """Read committed sim state. Read-only: touches no metric and no RNG."""
    import bluesky as bs

    env = getattr(env, "unwrapped", env)
    idx = bs.traf.id2idx(env.agent)
    center = hazards.center
    x, y = latlong_to_nm(center, bs.traf.lat[idx], bs.traf.lon[idx])

    ids = [bs.traf.id2idx(i) for i in env.intruder_ids]
    ids = [j for j in ids if j >= 0]
    if ids:
        ix, iy = latlong_to_nm(center, bs.traf.lat[ids], bs.traf.lon[ids])
        ihdg, itas = bs.traf.hdg[ids], bs.traf.tas[ids]
    else:
        ix = iy = ihdg = itas = np.empty(0)

    return {"x": float(x), "y": float(y),
            "hdg": float(bs.traf.hdg[idx]),
            "cas": float(bs.traf.cas[idx]),
            "tas": float(bs.traf.tas[idx]),
            "int_x": np.asarray(ix), "int_y": np.asarray(iy),
            "int_hdg": np.asarray(ihdg), "int_tas": np.asarray(itas)}
