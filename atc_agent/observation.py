"""The v2 observation.

What the v1 audit found: the masks were dead
inputs, raw intruder positions carried 30% of the actor's sensitivity while
the predictive features it was built around carried under 10%, the twelve
sector boundary points took 22% of the input for 8% of the sensitivity, and
the policy's own previous action had a 0.3% share -- it could not see that it
was oscillating. This layout keeps what was used, drops what was not, and
adds the two things the failure analysis asked for: a short action history
and an action-conditioned clearance fan.

Keys (all float32):
    own           (14,)        goal, speed, time, action history, straight-ahead clearances
    traffic       (N, 15)      body-frame relative state + CPA + route turn preview + route-walked position at +60/+120 s
    traffic_mask  (N,)
    obstacle      (M, 8)       body-frame geometry of the true polygons
    obstacle_mask (M,)
    sector        (5,)
    fan           (K, 3 * W)   per candidate heading: obstacle / sector / traffic clearance per window
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from gymnasium import spaces

from .config import ObsConfig
from .geometry import NM2M, bearing_deg, heading_to_velocity, to_body, wrap180

HORIZON_S = 300.0
AHEAD_S = 60.0


@dataclass
class StepContext:
    """Everything the observation and reward need, computed once per decision."""
    x: float
    y: float
    hdg: float
    tas: float
    goal_x: float
    goal_y: float
    goal_bearing: float
    goal_dist_nm: float
    flight_time: float
    intr_x: np.ndarray
    intr_y: np.ndarray
    intr_hdg: np.ndarray
    intr_gs: np.ndarray
    intr_routes: list
    intr_tracks: np.ndarray
    fan: dict
    ahead: dict               # straight-ahead (current heading) min clearance per channel over AHEAD_S
    obstacle_clear_each: np.ndarray
    sector_clear: float
    traffic_sep_min: float    # min separation to any intruder minus 5 NM (inf if none)
    rich: dict | None = None  # {speed_action: fan dict with obstacle/sector/traffic (K,W) and d_end (K,)}
    path: np.ndarray | None = None  # 45 route features (pathfield.features_np), when ObsConfig.path_fan


class ObservationBuilder:
    def __init__(self, cfg: ObsConfig):
        self.cfg = cfg
        self.K = len(cfg.fan_offsets_deg)
        self.W = len(cfg.fan_windows_s)
        self.hist_hdg = deque([0.0] * cfg.history_len, maxlen=cfg.history_len)
        self.prev_spd = 0.0
        self.cmd_offset_deg = 0.0

    # ----------------------------------------------------------------- state
    def reset(self):
        self.hist_hdg = deque([0.0] * self.cfg.history_len, maxlen=self.cfg.history_len)
        self.prev_spd = 0.0
        self.cmd_offset_deg = 0.0

    def record_action(self, a_hdg, a_spd, cmd_offset_deg):
        self.hist_hdg.appendleft(float(a_hdg))
        self.prev_spd = float(a_spd)
        self.cmd_offset_deg = float(cmd_offset_deg)

    # ----------------------------------------------------------------- space
    def space(self):
        c = self.cfg
        inf = np.inf
        return spaces.Dict({
            "own": spaces.Box(-inf, inf, shape=(11 + c.history_len,), dtype=np.float32),
            "traffic": spaces.Box(-inf, inf, shape=(c.max_intruders, 15), dtype=np.float32),
            "traffic_mask": spaces.Box(0.0, 1.0, shape=(c.max_intruders,), dtype=np.float32),
            "obstacle": spaces.Box(-inf, inf, shape=(c.max_obstacles, 8), dtype=np.float32),
            "obstacle_mask": spaces.Box(0.0, 1.0, shape=(c.max_obstacles,), dtype=np.float32),
            "sector": spaces.Box(-inf, inf, shape=(5,), dtype=np.float32),
            "fan": spaces.Box(-inf, inf, shape=(self.K, 3 * self.W), dtype=np.float32),
            **({"mpc_fan": spaces.Box(-inf, inf, shape=(3 * len(c.rich_offsets_deg), 3 * len(c.rich_windows_s) + 1), dtype=np.float32)}
               if c.rich_fan else {}),
            **({"path": spaces.Box(-inf, inf, shape=(45,), dtype=np.float32)} if c.path_fan else {}),
        })

    # ----------------------------------------------------------------- build
    def build(self, ctx: StepContext, hz, time_limit_s, tas_turn_ceiling_deg):
        c = self.cfg
        f32 = np.float32
        cn = c.clear_norm_nm

        def nclear(v, norm=cn):
            return np.clip(np.asarray(v, dtype=float) / norm, -1.0, 3.0)

        rel_goal = np.radians(wrap180(ctx.goal_bearing - ctx.hdg))
        own = np.array([
            ctx.goal_dist_nm / c.goal_norm_nm,
            np.cos(rel_goal), np.sin(rel_goal),
            (ctx.tas - 150.0) / 20.0,
            1.0 - min(ctx.flight_time / time_limit_s, 1.0),
            *list(self.hist_hdg),
            self.prev_spd,
            self.cmd_offset_deg / 90.0,
            tas_turn_ceiling_deg / 20.0,
            nclear(ctx.ahead["obstacle"]), nclear(ctx.ahead["sector"]), nclear(ctx.ahead["traffic"]),
        ], dtype=f32)

        traffic, traffic_mask = self._traffic(ctx)
        obstacle, obstacle_mask = self._obstacles(ctx, hz)
        sector = self._sector(ctx, hz)
        fan = np.concatenate([
            nclear(ctx.fan["obstacle"]), nclear(ctx.fan["sector"]), nclear(ctx.fan["traffic"])
        ], axis=1).astype(f32)

        out = {
            "own": own,
            "traffic": traffic.astype(f32),
            "traffic_mask": traffic_mask.astype(f32),
            "obstacle": obstacle.astype(f32),
            "obstacle_mask": obstacle_mask.astype(f32),
            "sector": sector.astype(f32),
            "fan": fan,
        }
        if c.path_fan:
            out["path"] = (ctx.path if ctx.path is not None else np.zeros(45)).astype(f32)
        if c.rich_fan and ctx.rich is not None:
            rows = []
            for s_key in (-1.0, 0.0, 1.0):
                f = ctx.rich[s_key]
                rows.append(np.concatenate([nclear(f["obstacle"]), nclear(f["sector"]), nclear(f["traffic"]),
                                            (f["d_end"] / c.goal_norm_nm)[:, None]], axis=1))
            out["mpc_fan"] = np.concatenate(rows, axis=0).astype(f32)
        return out

    def _traffic(self, ctx):
        c = self.cfg
        N = c.max_intruders
        feats = np.zeros((N, 15))
        mask = np.zeros(N)
        n = ctx.intr_x.shape[0]
        if n == 0:
            return feats, mask
        # route-walked future positions relative to the ownship NOW, body frame
        dt = c.fan_dt_s
        i60 = min(int(round(60.0 / dt)) - 1, ctx.intr_tracks.shape[1] - 1)
        i120 = min(int(round(120.0 / dt)) - 1, ctx.intr_tracks.shape[1] - 1)
        fx60, fy60 = to_body(ctx.hdg, ctx.intr_tracks[:, i60, 0] - ctx.x, ctx.intr_tracks[:, i60, 1] - ctx.y)
        fx120, fy120 = to_body(ctx.hdg, ctx.intr_tracks[:, i120, 0] - ctx.x, ctx.intr_tracks[:, i120, 1] - ctx.y)
        dn = ctx.intr_x - ctx.x
        de = ctx.intr_y - ctx.y
        rng_nm = np.hypot(dn, de)
        xb, yb = to_body(ctx.hdg, dn, de)                              # NM
        vn_o, ve_o = heading_to_velocity(ctx.hdg, ctx.tas)
        vn_i, ve_i = heading_to_velocity(ctx.intr_hdg, ctx.intr_gs)
        rvn, rve = vn_i - vn_o, ve_i - ve_o                             # m/s, intruder relative to own
        vxb, vyb = to_body(ctx.hdg, rvn, rve)
        r_m = np.stack([dn, de], axis=1) * NM2M
        v = np.stack([rvn, rve], axis=1)
        vv = (v * v).sum(axis=1)
        tcpa = np.where(vv > 1e-9, -(r_m * v).sum(axis=1) / np.maximum(vv, 1e-9), 0.0)
        tcpa = np.clip(tcpa, 0.0, HORIZON_S)
        dcpa = np.hypot(*(r_m + v * tcpa[:, None]).T) / NM2M
        closing = -(r_m * v).sum(axis=1) / np.maximum(rng_nm * NM2M, 1.0)   # m/s, > 0 closing
        # collision cone: own motion relative to the intruder is -v; conflict if it points inside
        # the cone of half-angle asin(R / d) around the line of sight.
        own_rel = -v
        cos_a = (own_rel * r_m).sum(axis=1) / np.maximum(np.linalg.norm(own_rel, axis=1) * np.linalg.norm(r_m, axis=1), 1e-9)
        angle = np.arccos(np.clip(cos_a, -1.0, 1.0))
        half = np.arcsin(np.clip(5.0 / np.maximum(rng_nm, 1e-6), 0.0, 1.0))
        cone_margin = angle - half
        from .forecast import next_turn_features
        t_next, d_next = next_turn_features(ctx.intr_x, ctx.intr_y, ctx.intr_gs, ctx.intr_routes)

        order = np.argsort(rng_nm)[:N]
        k = len(order)
        feats[:k] = np.stack([
            np.clip(xb[order] / c.range_norm_nm, -3, 3),
            np.clip(yb[order] / c.range_norm_nm, -3, 3),
            vxb[order] / 150.0,
            vyb[order] / 150.0,
            np.clip(rng_nm[order] / c.range_norm_nm, 0, 3),
            closing[order] / 150.0,
            np.clip(dcpa[order] / 10.0, 0, 3),
            tcpa[order] / HORIZON_S,
            cone_margin[order] / np.pi,
            t_next[order] / HORIZON_S,
            d_next[order] / 180.0,
            np.clip(fx60[order] / c.range_norm_nm, -3, 3),
            np.clip(fy60[order] / c.range_norm_nm, -3, 3),
            np.clip(fx120[order] / c.range_norm_nm, -3, 3),
            np.clip(fy120[order] / c.range_norm_nm, -3, 3),
        ], axis=1)
        mask[:k] = 1.0
        return feats, mask

    def _obstacles(self, ctx, hz):
        c = self.cfg
        M = c.max_obstacles
        feats = np.zeros((M, 8))
        mask = np.zeros(M)
        polys = hz.obstacles[:M]
        if not polys:
            return feats, mask
        for i, p in enumerate(polys):
            qx, qy = p.nearest_boundary_point(ctx.x, ctx.y)
            dn, de = qx - ctx.x, qy - ctx.y
            rel_b = np.radians(wrap180(bearing_deg(dn, de) - ctx.hdg))
            cxb, cyb = to_body(ctx.hdg, p.cx - ctx.x, p.cy - ctx.y)
            feats[i] = [
                np.clip(cxb / c.range_norm_nm, -3, 3),
                np.clip(cyb / c.range_norm_nm, -3, 3),
                np.clip(np.hypot(p.cx - ctx.x, p.cy - ctx.y) / c.range_norm_nm, 0, 3),
                p.circumradius / 20.0,
                np.clip(ctx.obstacle_clear_each[i] / 20.0, -3, 3),
                np.cos(rel_b), np.sin(rel_b),
                np.clip(self._ahead_each(ctx, i) / 20.0, -3, 3),
            ]
            mask[i] = 1.0
        return feats, mask

    def _ahead_each(self, ctx, i):
        """Straight-ahead clearance to obstacle i over AHEAD_S, from the cached ahead track."""
        return float(ctx.ahead["obstacle_each"][i])

    def _sector(self, ctx, hz):
        qx, qy = hz.sector.nearest_boundary_point(ctx.x, ctx.y)
        rel_b = np.radians(wrap180(bearing_deg(qx - ctx.x, qy - ctx.y) - ctx.hdg))
        return np.array([
            1.0 if ctx.sector_clear > 0 else 0.0,
            np.clip(ctx.sector_clear / 30.0, -3, 3),
            np.cos(rel_b), np.sin(rel_b),
            np.clip(ctx.ahead["sector"] / 30.0, -3, 3),
        ])
