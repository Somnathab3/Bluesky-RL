"""Lattice planner: a deterministic teacher that fixes the measured failure modes of the one-segment MPC.

Diagnosis (scripts/diagnose_mpc.py, 2026-10-16, 139 avoidable failures on seed 42):
  * 87 of 98 violations were search exhaustion: every "one heading held for 90 s" candidate violated,
    68 of them first at the horizon edge; the aircraft then slid into the hazard for ~80 s.
  * 54 timeouts were potential-field loitering: goal pull against margin push, 14 side flips per episode,
    hovering 2.7 NM from a wall with the goal 44 NM away.
  * ownship roll-out error was negligible (0.017 NM / 10 s); intruder forecasts are exact once the
    end-of-route bug was fixed.

So the planner changes the hypothesis class and the goal term, not the forecasts:
  * plans are two segments: heading A for tau in {20, 40, 60} s then heading B to the horizon (120 s),
    plus the one-segment plans, at three speeds with the autothrottle acceleration limit applied;
  * the goal term is a cost-to-go from a per-scenario shortest-path field that routes around the
    inflated obstacles and inside the sector, so detours are rewarded for the ground they gain;
  * the margin term is a non-saturating exponential, so 4 NM beats 2.5 NM;
  * the previous plan (shifted by 10 s) is always a candidate with a small bonus, giving commitment
    without a reversal tax.
Decision = first 10 s of the best plan, mapped to the competition action exactly as the MPC does.
"""

from __future__ import annotations

import heapq
import gymnasium as gym
import numpy as np

from .config import ActionConfig, ObsConfig
from .dynamics import ACCEL_MAX_MS_PER_S, DECEL_MAX_MS_PER_S, turn_ceiling_deg_per_s
from .forecast import live_intruders, predict_intruder_tracks, remaining_route_nm
from .geometry import NM2M, HazardField, wrap180

CH = ("obstacle", "sector", "traffic")


class DistanceField:
    """Shortest feasible path length (NM) from every grid cell to the goal through the space the aircraft may
    legally fly (outside the obstacles, inside the sector), 8-connected Dijkstra on a fine grid via scipy.
    Cells that are not flyable take the value of the nearest flyable cell, so the field has no jumps that a
    plan could exploit (dev scenario 11: a 1 NM gap between two obstacles was walled off at 0.5 NM cells)."""

    def __init__(self, hz: HazardField, goal_xy, cell_nm=0.25, inflate_nm=0.0, sector_margin_nm=0.0, pad_nm=6.0,
                 clear_weight=0.0, clear_sigma_nm=2.0):
        """clear_weight > 0: clearance-weighted path length. Crossing a cell costs
        1 + clear_weight * exp(-clearance / clear_sigma_nm) times its length, so the shortest path keeps away from
        obstacles and the sector edge where there is room, but narrow corridors stay open (they only cost more)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        from scipy.ndimage import distance_transform_edt
        self.cell = float(cell_nm)
        sx, sy = hz.sector.vx, hz.sector.vy
        self.x0, self.y0 = float(sx.min() - pad_nm), float(sy.min() - pad_nm)
        self.nx = int(np.ceil((sx.max() + pad_nm - self.x0) / self.cell)) + 1
        self.ny = int(np.ceil((sy.max() + pad_nm - self.y0) / self.cell)) + 1
        gx = self.x0 + self.cell * np.arange(self.nx)
        gy = self.y0 + self.cell * np.arange(self.ny)
        X, Y = np.meshgrid(gx, gy, indexing="ij")
        px, py = X.ravel(), Y.ravel()
        sec_c = hz.sector_clearance(px, py); obs_c = hz.obstacle_clearance(px, py)
        passable = (sec_c > sector_margin_nm) & (obs_c > inflate_nm)
        margin_c = np.clip(np.minimum(sec_c - sector_margin_nm, obs_c - inflate_nm), 0.0, None)
        mult = 1.0 + clear_weight * np.exp(-margin_c / clear_sigma_nm) if clear_weight > 0 else np.ones(px.shape[0])
        passable = passable.reshape(self.nx, self.ny)
        gi, gj = self._cell(*goal_xy)
        passable[max(gi - 1, 0): gi + 2, max(gj - 1, 0): gj + 2] = True
        self.passable = passable
        # sparse 8-neighbour graph over passable cells
        nx, ny = self.nx, self.ny
        node = np.arange(nx * ny).reshape(nx, ny)
        rows, cols, w = [], [], []
        for di, dj, wt in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.41421356), (1, -1, 1.41421356)):
            a = node[max(0, -di): nx - max(0, di), max(0, -dj): ny - max(0, dj)]
            b = node[max(0, di): nx - max(0, -di), max(0, dj): ny - max(0, -dj)]
            ok = passable.ravel()[a.ravel()] & passable.ravel()[b.ravel()]
            ai, bi = a.ravel()[ok], b.ravel()[ok]
            rows.append(ai); cols.append(bi); w.append(wt * 0.5 * (mult[ai] + mult[bi]))
        g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(nx * ny, nx * ny)).tocsr()
        d = dijkstra(g, directed=False, indices=int(node[gi, gj]))
        dist = d.reshape(nx, ny) * self.cell
        bad = ~np.isfinite(dist)
        if bad.any() and (~bad).any():
            _, (ii, jj) = distance_transform_edt(bad, return_indices=True)
            dist = dist[ii, jj] + self.cell * np.hypot(ii - np.arange(nx)[:, None], jj - np.arange(ny)[None, :]) * bad
        self.dist = dist
        self.goal = np.asarray(goal_xy, dtype=float)

    def _cell(self, x, y):
        i = int(np.clip(round((x - self.x0) / self.cell), 0, self.nx - 1))
        j = int(np.clip(round((y - self.y0) / self.cell), 0, self.ny - 1))
        return i, j

    def __call__(self, x, y):
        """Cost-to-go in NM for arrays of points (nearest cell)."""
        x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
        i = np.clip(np.round((x - self.x0) / self.cell).astype(int), 0, self.nx - 1)
        j = np.clip(np.round((y - self.y0) / self.cell).astype(int), 0, self.ny - 1)
        return self.dist[i, j]


class StaticClearanceGrid:
    """Signed obstacle / sector clearance sampled on a fine grid with bilinear interpolation: the planner
    evaluates ~250k track points per decision and exact polygon distances were 80% of its 330 ms."""

    def __init__(self, hz: HazardField, cell_nm=0.25, pad_nm=8.0):
        self.cell = float(cell_nm)
        sx, sy = hz.sector.vx, hz.sector.vy
        self.x0, self.y0 = float(sx.min() - pad_nm), float(sy.min() - pad_nm)
        self.nx = int(np.ceil((sx.max() + pad_nm - self.x0) / self.cell)) + 2
        self.ny = int(np.ceil((sy.max() + pad_nm - self.y0) / self.cell)) + 2
        gx = self.x0 + self.cell * np.arange(self.nx); gy = self.y0 + self.cell * np.arange(self.ny)
        X, Y = np.meshgrid(gx, gy, indexing="ij")
        self.obs = hz.obstacle_clearance(X.ravel(), Y.ravel()).reshape(self.nx, self.ny)
        self.sec = hz.sector_clearance(X.ravel(), Y.ravel()).reshape(self.nx, self.ny)

    def _interp(self, grid, x, y):
        fx = np.clip((x - self.x0) / self.cell, 0, self.nx - 1.001); fy = np.clip((y - self.y0) / self.cell, 0, self.ny - 1.001)
        i = fx.astype(int); j = fy.astype(int); u = fx - i; v = fy - j
        return ((1 - u) * (1 - v) * grid[i, j] + u * (1 - v) * grid[i + 1, j] + (1 - u) * v * grid[i, j + 1] + u * v * grid[i + 1, j + 1])

    def obstacle(self, x, y):
        return self._interp(self.obs, x, y)

    def sector(self, x, y):
        return self._interp(self.sec, x, y)


class LatticePlanner:
    def __init__(self, obs_cfg: ObsConfig | None = None, action_cfg: ActionConfig | None = None,
                 offsets_deg=None, taus_s=(20.0, 40.0, 60.0), horizon_s=120.0, dt_s=2.0, speeds=(-1.0, 0.0, 1.0),
                 w_violation=100.0, w_margin=2.0, margin_sigma_nm=0.75, w_goal=2.0, w_speed=0.15, commit_bonus=0.4,
                 buffers_nm=(1.5, 1.5, 2.0), field_inflate_nm=0.5, field_sector_margin_nm=0.5, field_cell_nm=0.25,
                 reach_nm=2.5, clear_floor_nm=0.2, near_horizon_s=None, far_weight=0.1, margin_near_only=False):          # BlueSky captures the goal at 5 km = 2.7 NM
        self.obs_cfg = obs_cfg or ObsConfig()
        self.action_cfg = action_cfg or ActionConfig()
        self.offsets = np.asarray(offsets_deg if offsets_deg is not None else np.arange(-150.0, 151.0, 15.0), dtype=float)
        self.taus = tuple(taus_s); self.H = float(horizon_s); self.dt = float(dt_s)
        self.T = int(round(self.H / self.dt))
        self.speeds = tuple(speeds)
        self.w_violation, self.w_margin, self.sigma, self.w_goal, self.w_speed = w_violation, w_margin, margin_sigma_nm, w_goal, w_speed
        self.commit_bonus = commit_bonus
        self.reach_nm = reach_nm
        self.clear_floor_nm = clear_floor_nm
        nh = self.H if near_horizon_s is None else min(float(near_horizon_s), self.H)
        self._near_mask = ((np.arange(self.T) + 1) * self.dt) <= nh + 1e-9
        self.far_weight = float(far_weight)
        self.margin_near_only = bool(margin_near_only)
        self.buffers = buffers_nm
        # the field must describe the space the aircraft may legally fly, otherwise it walls off corridors the
        # plans can use and its value jumps across those walls (dev scenario 7: 181 NM here, 86 NM one plan away)
        self.field_inflate, self.field_sector_margin, self.field_cell = field_inflate_nm, field_sector_margin_nm, field_cell_nm
        # plan table: (A offset index, tau index or -1 for single segment, B offset index)
        K = len(self.offsets)
        plans = [(a, -1, a) for a in range(K)]
        for ti in range(len(self.taus)):
            for a in range(K):
                for b in range(K):
                    if a != b:
                        plans.append((a, ti, b))
        self.plans = np.asarray(plans, dtype=int)                       # (P, 3)
        times = (np.arange(self.T) + 1) * self.dt
        self.time_weight = np.linspace(3.0, 1.0, self.T)                 # earlier hazards count more
        tau_of = np.array([self.taus[t] if t >= 0 else self.H for t in self.plans[:, 1]])
        self.seg_b = times[None, :] > tau_of[:, None]                    # (P, T) True once on segment B
        self.field = None; self.field_goal = None; self.grid = None
        self.prev_plan = None                                            # (hdgA_abs, tau_remaining, hdgB_abs, speed)

    def reset(self):
        self.prev_plan = None; self.field = None; self.grid = None

    def _speed_ms(self, s):
        ac = self.action_cfg
        return ac.v_nominal_ms + s * ((ac.v_max_ms - ac.v_nominal_ms) if s >= 0 else (ac.v_nominal_ms - ac.v_min_ms))

    def _rollout(self, x0, y0, hdg0, tas0, tgt_a, tgt_b, seg_b, tas_cmd):
        """(P, T) tracks under segment targets with the measured turn ceiling and acceleration limit."""
        P = tgt_a.shape[0]
        hdg = np.full(P, float(hdg0)); tas = np.full(P, float(tas0))
        x = np.full(P, float(x0)); y = np.full(P, float(y0))
        xs = np.empty((P, self.T)); ys = np.empty((P, self.T)); dls = np.empty((P, self.T)); dl = np.zeros(P)
        for i in range(self.T):
            tgt = np.where(seg_b[:, i], tgt_b, tgt_a)
            ceil = turn_ceiling_deg_per_s(tas) * self.dt
            hdg = (hdg + np.clip(wrap180(tgt - hdg), -ceil, ceil)) % 360.0
            tas = tas + np.clip(tas_cmd - tas, -DECEL_MAX_MS_PER_S * self.dt, ACCEL_MAX_MS_PER_S * self.dt)
            step = tas * self.dt / NM2M
            h = np.radians(hdg)
            x = x + step * np.cos(h); y = y + step * np.sin(h); dl += step
            xs[:, i] = x; ys[:, i] = y; dls[:, i] = dl
        return xs, ys, dls

    def _ensure_field(self, hz, goal_xy):
        if self.field is None or self.field_goal is None or np.any(np.abs(self.field_goal - goal_xy) > 1e-6):
            self.field = DistanceField(hz, goal_xy, cell_nm=self.field_cell, inflate_nm=self.field_inflate,
                                       sector_margin_nm=self.field_sector_margin)
            self.field_goal = np.asarray(goal_xy, dtype=float)
            self.grid = StaticClearanceGrid(hz)

    def plan(self, hz, x, y, hdg, tas, goal_xy, goal_bearing, tracks):
        """Returns (hdg_cmd_abs, speed_action, info)."""
        self._ensure_field(hz, goal_xy)
        gx, gy = goal_xy
        K = len(self.offsets); P = len(self.plans)
        abs_targets = (goal_bearing + self.offsets) % 360.0
        tgt_a = abs_targets[self.plans[:, 0]]; tgt_b = abs_targets[self.plans[:, 2]]; seg_b = self.seg_b
        # carry the previous plan forward as an extra candidate
        extra = None
        if self.prev_plan is not None:
            ha, tau_r, hb, sp = self.prev_plan
            tau_r -= 10.0
            if tau_r <= 0.0:
                ha, tau_r = hb, self.H
            extra = (ha, tau_r, hb, sp)
        best = (np.inf, None)
        table = np.full((K, len(self.speeds)), np.inf)          # best plan cost per (first heading, speed): the label
        for s in self.speeds:
            tas_cmd = self._speed_ms(s)
            ta, tb, sb = tgt_a, tgt_b, seg_b
            if extra is not None and extra[3] == s:
                ta = np.append(ta, extra[0]); tb = np.append(tb, extra[2])
                sb = np.vstack([sb, ((np.arange(self.T) + 1) * self.dt > extra[1])[None, :]])
            xs, ys, dl = self._rollout(x, y, hdg, tas, ta, tb, sb, tas_cmd)
            fx, fy = xs.ravel(), ys.ravel()
            Pn = ta.shape[0]
            c_obs = self.grid.obstacle(fx, fy).reshape(Pn, self.T)
            c_sec = self.grid.sector(fx, fy).reshape(Pn, self.T)
            if tracks.shape[0] > 0:
                d = np.hypot(xs[:, None, :] - tracks[None, :, :, 0], ys[:, None, :] - tracks[None, :, :, 1])
                c_traf = d.min(axis=1) - hz.intrusion_distance_nm
            else:
                c_traf = np.full((Pn, self.T), np.inf)
            cost = np.zeros(Pn)
            for c, buf in zip((c_obs, c_sec, c_traf), self.buffers):
                viol = c < self.clear_floor_nm      # the static grid is accurate to ~0.1 NM: a 0.01 NM pass is a clip
                # any violation within the near horizon costs the full weight (a short clip must never trade against a
                # detour), plus a graded term for how early and how long; the margin term penalises the closest
                # approach of the plan, not its average (scenario 25: a 0.08 NM pass was chosen while 21 safe plans
                # existed). Beyond the near horizon a predicted violation costs far_weight of that: at 300 s the full
                # weight made the planner flee distant conflicts and time out (scenarios 137, 390, 412, 827)
                near = self._near_mask
                cost += self.w_violation * (viol[:, near].any(axis=1) + self.far_weight * viol[:, ~near].any(axis=1)
                                            + (viol * self.time_weight).sum(axis=1) / self.time_weight.sum())
                cm = c[:, near] if self.margin_near_only else c
                tw = self.time_weight[near] if self.margin_near_only else self.time_weight
                cost += self.w_margin * np.exp(-np.clip(cm.min(axis=1), 0.0, None) / self.sigma)
                cost += 0.5 * self.w_margin * (np.exp(-np.clip(cm, 0.0, None) / self.sigma) * tw).sum(axis=1) / tw.sum()
            # time-to-goal proxy: the best point along the plan, not its end (a 120 s plan overshoots a goal
            # 5 NM away, which made every plan score alike and the aircraft circle at 4.4 NM: dev scenarios 7, 41)
            ctg = self.field(fx, fy).reshape(Pn, self.T)
            reach = ctg <= self.reach_nm                                   # the episode ends when the goal is reached
            any_reach = reach.any(axis=1)
            t_reach = np.where(any_reach, reach.argmax(axis=1), self.T - 1)
            at_reach = dl[np.arange(Pn), t_reach]
            cost += self.w_goal * np.where(any_reach, at_reach, dl[:, -1] + ctg[:, -1]) / 10.0
            cost += self.w_speed * (-s)          # mild preference for speed: the exposure term alone always picks slow
            if extra is not None and extra[3] == s:
                cost[-1] -= self.commit_bonus
            si = self.speeds.index(s)
            np.minimum.at(table[:, si], self.plans[:, 0], cost[:P])
            k = int(np.argmin(cost))
            if cost[k] < best[0]:
                if k < P:
                    a_i, t_i, b_i = self.plans[k]
                    tau = self.taus[t_i] if t_i >= 0 else self.H
                    chosen = (float(abs_targets[a_i]), float(tau), float(abs_targets[b_i]), float(s))
                else:
                    chosen = extra
                best = (float(cost[k]), dict(plan=chosen, speed=s, cost=float(cost[k]), k=k,
                                             viol=float(((c_obs[k] < 0) | (c_sec[k] < 0) | (c_traf[k] < 0)).any()),
                                             min_clear=float(min(c_obs[k].min(), c_sec[k].min(), c_traf[k].min())),
                                             n_safe=int((((c_obs < 0) | (c_sec < 0) | (c_traf < 0)).sum(axis=1) == 0).sum())))
        info = best[1]
        info["table"] = table
        self.prev_plan = info["plan"]
        return info["plan"][0], info["speed"], info

    def act(self, env):
        env = getattr(env, "unwrapped", env)
        ctx = env._ctx; hz = env._hazards()
        if ctx.intr_tracks.shape[1] >= self.T:
            tracks = ctx.intr_tracks[:, :self.T]
        else:
            tracks = predict_intruder_tracks(ctx.intr_x, ctx.intr_y, ctx.intr_hdg, ctx.intr_gs, ctx.intr_routes, self.T, self.dt)
        hdg_cmd, s, info = self.plan(hz, ctx.x, ctx.y, ctx.hdg, ctx.tas, (ctx.goal_x, ctx.goal_y), ctx.goal_bearing, tracks)
        off = float(wrap180(hdg_cmd - ctx.goal_bearing))
        frac = np.clip(off / self.action_cfg.residual_deg, -1.0, 1.0)
        a_hdg = float(np.sign(frac) * abs(frac) ** (1.0 / self.action_cfg.residual_exponent))
        return np.array([a_hdg, s], dtype=np.float32), info


class LatticeActionEnv(gym.Wrapper):
    """Replaces whatever action is passed to step() with the planner's choice (as MPCActionEnv)."""

    def __init__(self, env, planner: LatticePlanner | None = None):
        super().__init__(env)
        self.planner = planner or LatticePlanner(env.unwrapped.obs_cfg, env.unwrapped.action_cfg)

    def reset(self, **kwargs):
        self.planner.reset()
        return self.env.reset(**kwargs)

    def step(self, action):
        a, _ = self.planner.act(self.env)
        return self.env.step(a)


class LatticePolicyShim:
    """Looks like atc_agent.policy.Policy to the evaluation harness."""

    def __init__(self, obs_cfg=None, action_cfg=None, params=None):
        self.obs_cfg = obs_cfg or ObsConfig()
        self.action_cfg = action_cfg or ActionConfig()
        self.params = dict(params or {})

    def make_env(self, **kwargs):
        from .env import make_env
        kwargs.setdefault("obs_cfg", self.obs_cfg)
        kwargs.setdefault("action_cfg", self.action_cfg)
        env = make_env(**kwargs)
        return LatticeActionEnv(env, LatticePlanner(env.obs_cfg, env.action_cfg, **self.params))

    def act(self, obs):
        n = obs["own"].shape[0] if obs["own"].ndim == 2 else 1
        return np.zeros((n, 2), dtype=np.float32)
