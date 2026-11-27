"""Multi-agent competition environment with the v2 observation and action mapping per aircraft.

CompetitionZooEnv has ten controlled aircraft, five restricted areas and no scripted intruders. For each
aircraft the other live aircraft are its traffic. They have no scripted routes, so the forecast falls back
to straight-line extrapolation (use_intruder_routes is forced off); replacing that with shared-policy
roll-outs is the multi-agent teacher's job (see docs). One ObservationBuilder per aircraft keeps its own
action history. Everything the single-agent build_context needs (goal_lat/lon, intruder_ids, scenario,
metrics) is set per call.
"""

from __future__ import annotations

import dataclasses

import bluesky as bs
import numpy as np
from bluesky.tools.geo import kwikqdrdist

from bluesky_zoo.competition.competition import CompetitionZooEnv

from .config import ActionConfig, ObsConfig, RewardConfig
from .dynamics import turn_ceiling_deg_per_s
from .reward import RewardTracker
from .env import build_context, residual_offset_deg, speed_target_ms
from .forecast import ClearanceFan
from .geometry import HazardField, wrap180
from .observation import AHEAD_S, ObservationBuilder

MpS2Kt = 1.0 / 0.514444


class AtcZooEnv(CompetitionZooEnv):
    def __init__(self, obs_cfg: ObsConfig | None = None, action_cfg: ActionConfig | None = None,
                 reward_cfg: RewardConfig | None = None, **kwargs):
        super().__init__(**kwargs)
        self.reward_cfg = reward_cfg or RewardConfig()
        self._trackers = {}; self._offset_frac = {}
        base = obs_cfg or ObsConfig()
        self.obs_cfg = dataclasses.replace(base, use_intruder_routes=False)
        self.action_cfg = action_cfg or ActionConfig()
        self.fan = ClearanceFan(self.obs_cfg.fan_windows_s, self.obs_cfg.fan_dt_s)
        self.ahead_fan = ClearanceFan(((0.0, AHEAD_S),), self.obs_cfg.fan_dt_s)
        self._builders = {}
        self._space = ObservationBuilder(self.obs_cfg).space()
        self._hz = None; self._hz_scenario = None
        self._fixed_scenario = None
        self._ctx_by = {}
        self.goal_lat = self.goal_lon = 0.0
        self.intruder_ids = []

    # ------------------------------------------------------------ spaces
    def observation_space(self, agent):
        return self._space

    # ------------------------------------------------------------ helpers
    def _hazards(self):
        if self._hz_scenario is not self.scenario:
            self._hz = HazardField.from_env(self)
            self._hz_scenario = self.scenario
        return self._hz

    def _builder(self, ac_id):
        b = self._builders.get(ac_id)
        if b is None:
            b = self._builders[ac_id] = ObservationBuilder(self.obs_cfg)
        return b

    def reset(self, seed=None, options=None):
        for b in self._builders.values():
            b.reset()
        self._ctx_by = {}
        self._path_fields = {}
        self._n_decisions = {}; self._open_ok = {}
        self._trackers = {}; self._offset_frac = {}
        out = super().reset(seed=seed, options=options)
        for ac_id, ctx in self._ctx_by.items():           # one Table II tracker per aircraft, as in SA
            t = self._trackers[ac_id] = RewardTracker(self.reward_cfg)
            t.reset(ctx)
        return out

    # ------------------------------------------------------------ MDP hooks
    def _get_obs(self, ac_id):
        self.goal_lat, self.goal_lon = self._goal[ac_id]
        self.intruder_ids = [a for a in self.agents if a != ac_id and bs.traf.id2idx(a) >= 0]
        hz = self._hazards()
        ctx = build_context(self, hz, self.obs_cfg, self.fan, self.ahead_fan, ac_id)
        if self.obs_cfg.path_fan:
            from .pathfield import FIELD_KW, features_np
            from .planner import DistanceField
            pf = getattr(self, "_path_fields", None)
            if pf is None:
                pf = self._path_fields = {}
            df = pf.get(ac_id)
            if df is None:
                df = pf[ac_id] = DistanceField(hz, (float(ctx.goal_x), float(ctx.goal_y)), **FIELD_KW,
                                               clear_weight=float(getattr(self.obs_cfg, "path_clear_weight", 0.0)), clear_sigma_nm=2.0)
                df.dist = df.dist.astype(np.float16).astype(np.float32)   # the replica's cache stores fp16: identical features
            ctx.path = features_np(df.dist, df.x0, df.y0, df.cell, ctx.x, ctx.y, ctx.goal_bearing, ctx.tas, ctx.goal_dist_nm)
        self._ctx_by[ac_id] = ctx
        ceiling = float(turn_ceiling_deg_per_s(ctx.tas)) * self.action_frequency
        obs = self._builder(ac_id).build(ctx, hz, self.episode_time_limit, ceiling)
        return {k: np.nan_to_num(v, nan=0.0, posinf=3.0, neginf=-3.0) for k, v in obs.items()}

    def _get_action(self, ac_id, action):
        raw = np.nan_to_num(np.asarray(action, dtype=float), nan=0.0, posinf=1.0, neginf=-1.0)
        a_hdg = float(np.clip(raw[0], -1.0, 1.0)); a_spd = float(np.clip(raw[1], -1.0, 1.0))
        ac_idx = bs.traf.id2idx(ac_id)
        if ac_idx < 0:
            return
        glat, glon = self._goal[ac_id]
        qdr, _ = kwikqdrdist(bs.traf.lat[ac_idx], bs.traf.lon[ac_idx], glat, glon)
        goal_brg = float(qdr) % 360.0
        target = (goal_brg + residual_offset_deg(a_hdg, self.action_cfg)) % 360.0
        if not np.isfinite(target):
            current = float(bs.traf.hdg[ac_idx]); target = current % 360.0 if np.isfinite(current) else 0.0
        bs.stack.stack(f"HDG {ac_id} {target}")
        f = float(wrap180(target - goal_brg)) / self.action_cfg.residual_deg
        self._offset_frac[ac_id] = f if np.isfinite(f) else 0.0
        n = self._n_decisions.get(ac_id, 0); self._n_decisions[ac_id] = n + 1
        cfg = self.action_cfg
        if n == 0:                                    # eligible for the opening floor: spawned just outside an area
            ctx = self._ctx_by.get(ac_id); lim = getattr(cfg, "open_clearance_nm", 0.0)
            clr = float(self._hazards().obstacle_clearance(np.array([ctx.x]), np.array([ctx.y]))[0]) if ctx is not None else -1.0
            self._open_ok = getattr(self, "_open_ok", {}); self._open_ok[ac_id] = lim <= 0.0 or 0.0 < clr < lim
        if (n < getattr(cfg, "open_decisions", 0) and getattr(cfg, "v_min_open_ms", 0.0) > 0.0
                and self._open_ok.get(ac_id, False)):
            cfg = dataclasses.replace(cfg, v_min_ms=cfg.v_min_open_ms)   # slower floor right after spawn only
        bs.stack.stack(f"SPD {ac_id} {speed_target_ms(a_spd, cfg) * MpS2Kt}")
        self._builder(ac_id).record_action(a_hdg, a_spd, float(wrap180(target - goal_brg)))

    def _get_reward(self, ac_id):
        """Table II reward of this aircraft (the others are its traffic); training signal only, never a metric."""
        t, ctx = self._trackers.get(ac_id), self._ctx_by.get(ac_id)
        if t is None or ctx is None:
            return 0.0
        reward, _ = t.step(self.metrics[ac_id], self._reward_baseline[ac_id], ctx, self.episode_time_limit,
                           self.action_frequency * self.sim_dt, offset_fraction=self._offset_frac.get(ac_id, 0.0))
        return reward if np.isfinite(reward) else 0.0
