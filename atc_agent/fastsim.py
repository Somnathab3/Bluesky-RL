"""GPU-batched replica of the competition environment for training.

Everything BlueSky contributes to this task is reproduced here with torch
tensors over an environment axis, so hundreds of episodes advance in one
call on the GPU:

  * ownship kinematics: bank-limited turn (TURN_K / TAS deg per 10 s),
    autothrottle CAS rate limits, TAS = CAS * 1.016 at the 350 m altitude;
  * scripted intruders flying waypoint routes with fly-by turns that start
    at R * tan(dpsi / 2) with R = V^2 / (g tan 25 deg);
  * the scored metrics sampled every simulated second with the same
    rising-edge event logic as competition_env._update_metrics;
  * the v2 observation (356 floats), action mapping and reward, bit-for-bit
    in definition with atc_agent.env.AtcEnv.

Scenario generation stays on the CPU (core.scenario is pure numpy), so the
training distribution is identical by construction. This simulator is for
TRAINING ONLY: every reported number comes from BlueSky through the same
evaluation code as before (the gap to BlueSky was measured on 60 pinned scenarios).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .config import ActionConfig, ObsConfig, ReplayConfig, RewardConfig
from .dynamics import TURN_K
from .geometry import NM2M, latlon_to_nm
from .scenarios import C2HardScenarioGenerator, FeasibleScenarioGenerator
from core.scenario import ScenarioGenerator

TAS_OVER_CAS = 1.01602
REARTH = 6371000.0        # BlueSky traffic.update_pos uses Rearth with a lat/lon Euler step
ACCEL = 1.087          # m/s per second (CAS), from the fitted autothrottle limits
DECEL = 1.077
G = 9.81
BANK = math.radians(25.0)
GOAL_CAPTURE_NM = 5.0 / 1.852
NM_DEG = math.radians(1.0) * REARTH / 1852.0     # NM per degree in kwikqdrdist (60.0405)
TURN = math.degrees(9.80665 * math.tan(BANK))   # deg/s * m/s of the 25 deg bank turn (traffic.py); TURN_K only feeds observations
# BlueSky (update_airspeed): true airspeed changes first, by OpenAP's axmax(TAS) per second, then turn and position use the new speed.
# Polynomials in TAS - 145 (axmax, CAS) and CAS - 143 (TAS) at 350 m; measured on recorded flights (runs/ma42 drift tests).
_AX = (-1.168219319168566e-13, 1.3551789065471061e-11, -1.4957300465369674e-09, 1.5763536989206782e-07, -3.1910010545994224e-05, -0.009710576591889864, 1.0767288048861685)
_CAS = (-5.525361807463551e-11, 2.4158003006298687e-08, 1.597944345843943e-05, 0.9857990343149837, 142.7006753781406)
_TAS = (6.16725882805231e-11, -2.4961239836838073e-08, -1.670269548780437e-05, 1.0143955465233352, 145.3036350837402)


def _poly(c, u):
    y = c[0]
    for k in c[1:]:
        y = y * u + k
    return y


def tas_of(cas):
    return _poly(_TAS, cas - 143.0)


def step_speed(cas, tgt_cas):
    """One second of BlueSky's speed change -> (new CAS, new TAS)."""
    tas, tgt = tas_of(cas), tas_of(tgt_cas); ax = _poly(_AX, tas - 145.0); d = tgt - tas
    reach = d.abs() <= ax; new = torch.where(reach, tgt, tas + torch.sign(d) * ax)
    return torch.where(reach, tgt_cas, _poly(_CAS, new - 145.0)), new
INTRUSION_NM = 5.0
TIME_LIMIT = 3000.0
HORIZON_S = 300.0
AHEAD_S = 60.0
INF = 1e6


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def kwik_qdr_dist(lat1, lon1, lat2, lon2):
    """core.tools.kwikqdrdist in torch: bearing (deg) and distance (NM) with the mean-latitude cosine.
    BlueSky's autopilot, the capture test and the 5 NM separation test all use this formula."""
    dlat = lat2 - lat1
    dlon = (lon2 - lon1) * torch.cos(torch.deg2rad(0.5 * (lat1 + lat2)))
    qdr = torch.rad2deg(torch.atan2(dlon, dlat)) % 360.0
    dist = NM_DEG * torch.hypot(dlat, dlon)
    return qdr, dist


class FastSim:
    def __init__(self, n_envs, obs_cfg=None, action_cfg=None, reward_cfg=None, replay_cfg=None,
                 n_intruders=10, n_obstacles=5, scenario_mix=None, device="cuda", seed=0,
                 max_obs_vertices=16, max_sector_vertices=32, max_waypoints=6, rehearsal_min_intruders=None,
                 pool=None, pool_prob=0.0, pool_keep_doomed=False):
        #: optional fixed training pool (e.g. the official seed-42 scenarios): with probability pool_prob a
        #: reset draws from it (with replacement) instead of generating a fresh scenario. Doomed pool entries
        #: are dropped because they can never be clean.
        self.pool = None
        self.pool_prob = float(pool_prob)
        if pool:
            from .scenarios import is_doomed
            # doomed scenarios are dropped by default (no clean outcome exists); pool_keep_doomed keeps them so the
            # policy learns to recover after a spawn violation (86% of the 880 student's restricted-area events
            # came from the 96 doomed official scenarios it had never trained on)
            self.pool = list(pool) if pool_keep_doomed else [s for s in pool if not is_doomed(s)]
        # doomed pool entries always "fail": they keep weight 1 instead of accumulating a failure score, so they
        # stay at their natural share of resets rather than flooding the failure-weighted sampler
        self.pool_doomed = np.array([bool(is_doomed(s)) for s in self.pool]) if (pool and pool_keep_doomed) else None
        #: failure-weighted pool sampling (user decision 2026-10-16): each pool scenario carries a failure
        #: score; a reset draws scenario j with probability proportional to 1 + score_j. A failed episode
        #: (not reached, or any intrusion / restricted-area / sector event) adds 1, a clean one halves the
        #: score, so recently failing scenarios are drawn several times more often and none is dropped.
        self.pool_fail = np.zeros(len(self.pool)) if self.pool else None
        #: the score is capped so a scenario that never clears is drawn at most (1 + cap) times as often as a
        #: clean one (uncapped, the worst scenario reached a score of 189 after 1.5M steps and the pool began
        #: to collapse onto a few unlearnable scenarios)
        self.pool_fail_cap = 10.0
        self.pool_slot = np.full(int(n_envs), -1, dtype=int)      # pool index of the scenario in each env
        #: if set, each scenario keeps a uniformly random number of intruders in
        #: [rehearsal_min_intruders, n_intruders], so earlier curriculum skills keep being exercised
        self.rehearsal_min = rehearsal_min_intruders
        self.N = int(n_envs)
        self.dev = torch.device(device)
        self.oc = obs_cfg or ObsConfig()
        self.ac = action_cfg or ActionConfig()
        self.rc = reward_cfg or RewardConfig()
        self.replay = replay_cfg or ReplayConfig(enabled=True, prob=0.0)
        self.n_intr = n_intruders
        self.n_obs = n_obstacles
        self.I = max(self.oc.max_intruders, n_intruders, 1)
        self.M = max(self.oc.max_obstacles, n_obstacles, 1)
        self.V = max_obs_vertices
        self.S = max_sector_vertices
        self.W = max_waypoints
        self.rng = np.random.default_rng(seed)
        base = ScenarioGenerator(n_obstacles=n_obstacles, n_intruders=n_intruders, agent_speed=150.0, center=(52.0, 4.0))
        gen = C2HardScenarioGenerator(scenario_mix) if scenario_mix else base
        if scenario_mix:
            gen.base = base
        self.gen = FeasibleScenarioGenerator(gen) if self.replay.skip_doomed else gen
        self.fixed = None          # optional list of scenarios to cycle through (evaluation)
        self.fixed_cursor = 0
        self.fan_offsets = torch.tensor(self.oc.fan_offsets_deg, device=self.dev)
        self.K = len(self.oc.fan_offsets_deg)
        self.fan_dt = float(self.oc.fan_dt_s)
        self.fan_T = int(round(max(b for _, b in self.oc.fan_windows_s) / self.fan_dt))
        self.ahead_T = int(round(AHEAD_S / self.fan_dt))
        self.track_T = max(self.fan_T, self.ahead_T, int(round(120.0 / self.fan_dt)))
        times = (torch.arange(self.fan_T, device=self.dev) + 1) * self.fan_dt
        self.win_masks = [((times > a) & (times <= b)) for a, b in self.oc.fan_windows_s]
        self.W_n = len(self.oc.fan_windows_s)
        self._alloc()

    # ------------------------------------------------------------------ state
    def _alloc(self):
        N, I, M, V, S, W = self.N, self.I, self.M, self.V, self.S, self.W
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=self.dev)
        self.obs_v = z(N, M, V, 2); self.obs_vmask = z(N, M, V, dtype=torch.bool); self.obs_mask = z(N, M, dtype=torch.bool)
        self.sec_v = z(N, S, 2); self.sec_vmask = z(N, S, dtype=torch.bool)
        self.goal = z(N, 2); self.goal_ll = z(N, 2)
        self.routes_ll = z(N, I, W, 2)
        self.routes = z(N, I, W, 2); self.route_n = z(N, I, dtype=torch.long); self.intr_cas = z(N, I); self.intr_mask = z(N, I, dtype=torch.bool)
        self.x = z(N); self.y = z(N); self.hdg = z(N); self.cas = z(N); self.tgt_hdg = z(N); self.tgt_cas = z(N)
        self.ix = z(N, I); self.iy = z(N, I); self.ihdg = z(N, I); self.iwp = z(N, I, dtype=torch.long)
        # geographic state (deg) integrated exactly like BlueSky; x/y are derived from it each substep
        self.lat = z(N); self.lon = z(N); self.ilat = z(N, I); self.ilon = z(N, I)
        self.clat0 = z(N); self.clon0 = z(N); self.cosc = z(N)
        self.ileg_dir = z(N, I)   # current leg direction (deg) for the "passed" test
        self.t = z(N); self.reached = z(N, dtype=torch.bool)
        self.m_intr_ev = z(N); self.m_intr_t = z(N); self.m_rest_ev = z(N); self.m_rest_t = z(N); self.m_sec_ev = z(N); self.m_sec_t = z(N)
        self.in_los = z(N, I, dtype=torch.bool); self.in_obs = z(N, M, dtype=torch.bool); self.outside = z(N, dtype=torch.bool)
        self.hist = z(N, self.oc.history_len); self.prev_spd = z(N); self.cmd_off = z(N); self.off_frac = z(N)
        self.prev_goal_d = z(N); self.prev_phi = z(N); self.ep_viol = z(N, dtype=torch.bool)
        self.scen = [None] * N

    def set_scenarios(self, scenarios):
        """Evaluate on a fixed list; each reset of a slot takes the next one (None once exhausted)."""
        self.fixed = list(scenarios); self.fixed_cursor = 0

    def _next_scenario(self):
        if self.fixed is not None:
            if self.fixed_cursor >= len(self.fixed):
                return None
            s = self.fixed[self.fixed_cursor]; self.fixed_cursor += 1
            return s
        if self.pool and self.rng.random() < self.pool_prob:
            w = 1.0 + self.pool_fail
            j = int(self.rng.choice(len(self.pool), p=w / w.sum()))
            self._last_pool_idx = j
            return self.pool[j]
        return self.gen.generate(self.rng)

    def _record_pool_outcome(self, i):
        j = int(self.pool_slot[i])
        if j < 0:
            return
        if self.pool_doomed is not None and self.pool_doomed[j]:
            return
        clean = bool(self.reached[i]) and float(self.m_intr_ev[i]) == 0 and float(self.m_rest_ev[i]) == 0             and float(self.m_sec_ev[i]) == 0
        if clean:
            self.pool_fail[j] *= 0.5
        else:
            self.pool_fail[j] = min(self.pool_fail[j] + 1.0, self.pool_fail_cap)

    def pool_stats(self):
        if self.pool_fail is None:
            return None
        f = self.pool_fail
        return {"pool": int(len(f)), "failing": int((f >= 1.0).sum()), "hard": int((f >= 3.0).sum()),
                "mean_weight": float(1.0 + f.mean()), "max_score": float(f.max())}

    def _load(self, idx, s):
        c = s.center
        dev = self.dev
        ag = s.agents[0]
        sx, sy = latlon_to_nm(c, *ag.start); gx, gy = latlon_to_nm(c, *ag.goal)
        self.x[idx], self.y[idx] = float(sx), float(sy)
        self.clat0[idx], self.clon0[idx], self.cosc[idx] = float(c[0]), float(c[1]), math.cos(math.radians(c[0]))
        self.lat[idx], self.lon[idx] = float(ag.start[0]), float(ag.start[1])
        self.goal[idx, 0], self.goal[idx, 1] = float(gx), float(gy)
        self.goal_ll[idx, 0], self.goal_ll[idx, 1] = float(ag.goal[0]), float(ag.goal[1])
        _q, _ = kwik_qdr_dist(torch.tensor([ag.start[0]]), torch.tensor([ag.start[1]]), torch.tensor([ag.goal[0]]), torch.tensor([ag.goal[1]]))
        hdg0 = float(_q[0])
        self.hdg[idx] = hdg0; self.cas[idx] = ag.speed; self.tgt_hdg[idx] = hdg0; self.tgt_cas[idx] = ag.speed
        self.obs_v[idx] = 0; self.obs_vmask[idx] = False; self.obs_mask[idx] = False
        for m, o in enumerate(s.obstacles[: self.M]):
            v = np.asarray(o.vertices, dtype=float)
            vx, vy = latlon_to_nm(c, v[:, 0], v[:, 1])
            assert len(vx) <= self.V, f"obstacle has {len(vx)} vertices, replica holds {self.V}"
            n = min(len(vx), self.V)
            pts = torch.tensor(np.stack([vx[:n], vy[:n]], 1), dtype=torch.float32, device=dev)
            self.obs_v[idx, m, :n] = pts
            self.obs_v[idx, m, n:] = pts[-1]           # repeat last vertex: zero-length edges
            self.obs_vmask[idx, m, :n] = True; self.obs_mask[idx, m] = True
        sv = np.asarray(s.sector, dtype=float); svx, svy = latlon_to_nm(c, sv[:, 0], sv[:, 1])
        assert len(svx) <= self.S, f"sector has {len(svx)} vertices, replica holds {self.S}"
        n = min(len(svx), self.S)
        pts = torch.tensor(np.stack([svx[:n], svy[:n]], 1), dtype=torch.float32, device=dev)
        self.sec_v[idx, :n] = pts; self.sec_v[idx, n:] = pts[-1]; self.sec_vmask[idx] = False; self.sec_vmask[idx, :n] = True
        self.routes[idx] = 0; self.route_n[idx] = 0; self.intr_mask[idx] = False
        routes_here = list(s.intruder_routes[: self.I])
        if self.rehearsal_min is not None and self.fixed is None and len(routes_here) > self.rehearsal_min:
            keep = int(self.rng.integers(self.rehearsal_min, len(routes_here) + 1))
            routes_here = routes_here[:keep]
        for k, r in enumerate(routes_here):
            w = np.asarray(r.waypoints, dtype=float); wx, wy = latlon_to_nm(c, w[:, 0], w[:, 1])
            n = min(len(wx), self.W)
            self.routes[idx, k, :n] = torch.tensor(np.stack([wx[:n], wy[:n]], 1), dtype=torch.float32, device=dev)
            self.routes[idx, k, n:] = self.routes[idx, k, n - 1]
            self.routes_ll[idx, k, :n] = torch.tensor(w[:n], dtype=torch.float32, device=dev)
            self.routes_ll[idx, k, n:] = self.routes_ll[idx, k, n - 1]
            self.route_n[idx, k] = n
            self.ix[idx, k], self.iy[idx, k] = float(wx[0]), float(wy[0])
            self.ilat[idx, k], self.ilon[idx, k] = float(w[0, 0]), float(w[0, 1])
            _q, _ = kwik_qdr_dist(torch.tensor([w[0, 0]]), torch.tensor([w[0, 1]]), torch.tensor([w[1, 0]]), torch.tensor([w[1, 1]]))
            self.ihdg[idx, k] = float(_q[0])
            self.ileg_dir[idx, k] = self.ihdg[idx, k]
            self.intr_cas[idx, k] = r.speed; self.iwp[idx, k] = 1; self.intr_mask[idx, k] = True
        self.t[idx] = 0; self.reached[idx] = False
        for m_ in (self.m_intr_ev, self.m_intr_t, self.m_rest_ev, self.m_rest_t, self.m_sec_ev, self.m_sec_t):
            m_[idx] = 0
        self.in_los[idx] = False; self.in_obs[idx] = False; self.outside[idx] = False
        self.hist[idx] = 0; self.prev_spd[idx] = 0; self.cmd_off[idx] = 0; self.off_frac[idx] = 0; self.ep_viol[idx] = False
        self.scen[idx] = s

    def reset_envs(self, idx_list):
        for i in idx_list:
            if self.pool_fail is not None and self.fixed is None:
                self._record_pool_outcome(int(i))      # outcome of the episode that just ended in this slot
            self._last_pool_idx = -1
            s = self._next_scenario()
            if s is None:
                continue
            self._load(int(i), s)
            self.pool_slot[int(i)] = self._last_pool_idx
        self._update_edges_initial(idx_list)

    def _update_edges_initial(self, idx_list):
        """competition_env calls _update_metrics(dt=0) at reset: edge states and spawn events."""
        if not len(idx_list):
            return
        idx = torch.as_tensor(list(idx_list), device=self.dev, dtype=torch.long)
        self._metrics_substep(idx, dt=0.0)

    # ------------------------------------------------------------- geometry
    def _poly_query(self, px, py, vx, vy, vmask):
        """px, py: (N, P). vx, vy: (N, M, V). Returns inside (N, P, M) bool and boundary distance (N, P, M)."""
        ax, ay = vx, vy                                           # (N, M, V)
        bx, by = torch.roll(vx, -1, dims=2), torch.roll(vy, -1, dims=2)
        # padded vertices repeat the last valid one, so the wrap edge (last -> first) is the real closing edge
        px_ = px[:, :, None, None]; py_ = py[:, :, None, None]     # (N, P, 1, 1)
        ax_, ay_, bx_, by_ = ax[:, None], ay[:, None], bx[:, None], by[:, None]   # (N, 1, M, V)
        ex, ey = bx_ - ax_, by_ - ay_
        seg2 = (ex * ex + ey * ey).clamp_min(1e-12)
        tt = (((px_ - ax_) * ex + (py_ - ay_) * ey) / seg2).clamp(0.0, 1.0)
        dx = px_ - (ax_ + tt * ex); dy = py_ - (ay_ + tt * ey)
        dist = torch.sqrt(dx * dx + dy * dy).amin(dim=3)         # (N, P, M)
        cond = (ay_ > py_) != (by_ > py_)
        xint = ex * (py_ - ay_) / torch.where((by_ - ay_).abs() < 1e-12, torch.full_like(ey, 1e-12), by_ - ay_) + ax_
        cross = cond & (px_ < xint)
        inside = (cross.sum(dim=3) % 2) == 1                      # (N, P, M)
        return inside, dist

    def obstacle_clear(self, px, py):
        """(N, P, M) signed clearance (+ outside), INF for padded obstacles."""
        inside, dist = self._poly_query(px, py, self.obs_v[..., 0], self.obs_v[..., 1], self.obs_vmask)
        c = torch.where(inside, -dist, dist)
        return torch.where(self.obs_mask[:, None, :], c, torch.full_like(c, INF))

    def sector_clear(self, px, py):
        inside, dist = self._poly_query(px, py, self.sec_v[None, ..., 0].squeeze(0)[:, None, :], self.sec_v[..., 1][:, None, :], None)
        c = torch.where(inside, dist, -dist)
        return c[..., 0]                                          # (N, P)

    def nearest_boundary(self, px, py, vx, vy):
        """Single point per env (N,), polygon (N, V): nearest boundary point (N, 2)."""
        ax, ay = vx, vy; bx, by = torch.roll(vx, -1, 1), torch.roll(vy, -1, 1)
        ex, ey = bx - ax, by - ay
        seg2 = (ex * ex + ey * ey).clamp_min(1e-12)
        tt = (((px[:, None] - ax) * ex + (py[:, None] - ay) * ey) / seg2).clamp(0, 1)
        qx, qy = ax + tt * ex, ay + tt * ey
        d = torch.hypot(qx - px[:, None], qy - py[:, None])
        k = d.argmin(dim=1)
        return qx.gather(1, k[:, None])[:, 0], qy.gather(1, k[:, None])[:, 0]

    # --------------------------------------------------------- intruder walk
    def intruder_tracks(self, T, dt):
        """Route-walked positions (N, I, T, 2): arc-length parametrisation of the remaining
        route (current position, then the remaining waypoints), straight on past the end."""
        N, I, W = self.N, self.I, self.W
        gs = self.intr_cas * TAS_OVER_CAS
        # node list: current position followed by waypoints wp, wp+1, ..., W-1 (padded ones repeat the last)
        ar = torch.arange(W, device=self.dev)
        order = (self.iwp[..., None] + ar[None, None, :]).clamp(max=W - 1)             # (N, I, W)
        nodes = self.routes.gather(2, order[..., None].expand(-1, -1, -1, 2))        # (N, I, W, 2)
        valid = (self.iwp[..., None] + ar[None, None, :]) < self.route_n[..., None]  # real remaining waypoints
        cur = torch.stack([self.ix, self.iy], -1)[:, :, None, :]
        pts = torch.cat([cur, nodes], dim=2)                                        # (N, I, W+1, 2)
        vmask = torch.cat([torch.ones_like(valid[..., :1]), valid], dim=2)
        seg = pts[:, :, 1:] - pts[:, :, :-1]
        seglen = torch.hypot(seg[..., 0], seg[..., 1]) * valid.float()              # invalid segments have zero length
        cum = torch.cumsum(seglen, dim=2)                                           # (N, I, W) arc length at node k+1
        cum0 = torch.cat([torch.zeros_like(cum[..., :1]), cum], dim=2)              # (N, I, W+1)
        total = cum0[..., -1]
        # heading to continue past the route end: last valid leg direction, else current heading
        h = torch.deg2rad(self.ihdg)
        ex_dir = torch.stack([torch.cos(h), torch.sin(h)], -1)                      # (N, I, 2)
        any_valid = valid.any(dim=2)
        last_k = (valid.long() * (ar[None, None, :] + 1)).amax(dim=2).clamp_min(1) - 1   # index of last valid segment
        last_seg = seg.gather(2, last_k[..., None, None].expand(-1, -1, 1, 2))[:, :, 0, :]
        last_dir = last_seg / torch.hypot(last_seg[..., 0], last_seg[..., 1]).clamp_min(1e-9)[..., None]
        end_dir = torch.where(any_valid[..., None], last_dir, ex_dir)
        s = (gs * dt / NM2M)[..., None] * (torch.arange(T, device=self.dev) + 1).float()[None, None, :]   # (N, I, T)
        # locate segment: k = number of cum entries <= s, clamped to valid segments
        k = torch.searchsorted(cum0.contiguous(), s.contiguous(), right=True) - 1
        k = k.clamp(min=0, max=W - 1)
        base = pts.gather(2, k[..., None].expand(-1, -1, -1, 2))                  # node k
        sl = seglen.gather(2, k)
        along = (s - cum0.gather(2, k)).clamp_min(0.0)
        dirk = seg.gather(2, k[..., None].expand(-1, -1, -1, 2)) / sl.clamp_min(1e-9)[..., None]
        on_route = s <= total[..., None]
        pos_route = base + dirk * torch.minimum(along, sl)[..., None]
        end_pt = pts.gather(2, (last_k + 1)[..., None, None].expand(-1, -1, 1, 2))   # route end node
        end_pt = torch.where(any_valid[..., None, None], end_pt, cur)
        pos_beyond = end_pt + end_dir[:, :, None, :] * (s - total[..., None]).clamp_min(0.0)[..., None]
        return torch.where(on_route[..., None], pos_route, pos_beyond)

    # ------------------------------------------------------------- projector
    def project(self, targets, tas, T, dt):
        """Own tracks under held heading targets. targets (N, K). Returns xs, ys (N, K, T)."""
        K = targets.shape[1]
        hdg = self.hdg[:, None].expand(-1, K).clone()
        x = self.x[:, None].expand(-1, K).clone(); y = self.y[:, None].expand(-1, K).clone()
        ceil = (TURN_K / tas.clamp_min(1.0) / 10.0 * dt)[:, None]
        step = (tas * dt / NM2M)[:, None]
        xs = torch.empty(self.N, K, T, device=self.dev); ys = torch.empty_like(xs)
        for s in range(T):
            hdg = (hdg + torch.clamp(_wrap180(targets - hdg), -ceil, ceil)) % 360.0
            h = torch.deg2rad(hdg)
            x = x + step * torch.cos(h); y = y + step * torch.sin(h)
            xs[:, :, s], ys[:, :, s] = x, y
        return xs, ys

    def fan_clearances(self, xs, ys, tracks):
        """xs, ys (N, K, T); tracks (N, I, T, 2) -> obstacle, sector, traffic (N, K, T)."""
        N, K, T = xs.shape
        fx, fy = xs.reshape(N, K * T), ys.reshape(N, K * T)
        obs_c = self.obstacle_clear(fx, fy).amin(dim=2).reshape(N, K, T)
        sec_c = self.sector_clear(fx, fy).reshape(N, K, T)
        d = torch.hypot(xs[:, :, None, :] - tracks[:, None, :, :, 0], ys[:, :, None, :] - tracks[:, None, :, :, 1])  # (N,K,I,T)
        d = torch.where(self.intr_mask[:, None, :, None], d, torch.full_like(d, INF))
        traf_c = d.amin(dim=2) - INTRUSION_NM
        return obs_c, sec_c, traf_c

    # ---------------------------------------------------------------- step
    def _goal_bearing_dist(self):
        return kwik_qdr_dist(self.lat, self.lon, self.goal_ll[:, 0], self.goal_ll[:, 1])

    def apply_action(self, a):
        a = torch.nan_to_num(torch.as_tensor(a, device=self.dev, dtype=torch.float32), nan=0.0).clamp(-1, 1)
        a_h, a_s = a[:, 0], a[:, 1]
        gb, _ = self._goal_bearing_dist()
        off = self.ac.residual_deg * torch.sign(a_h) * a_h.abs() ** self.ac.residual_exponent
        self.tgt_hdg = (gb + off) % 360.0
        up = self.ac.v_nominal_ms + a_s * (self.ac.v_max_ms - self.ac.v_nominal_ms)
        dn = self.ac.v_nominal_ms + a_s * (self.ac.v_nominal_ms - self.ac.v_min_ms)
        self.tgt_cas = torch.where(a_s >= 0, up, dn)
        self.off_frac = off / self.ac.residual_deg
        self.hist = torch.cat([a_h[:, None], self.hist[:, :-1]], dim=1)
        self.prev_spd = a_s
        self.cmd_off = off

    def _metrics_substep(self, idx, dt=1.0):
        """Scored metrics for envs idx after a 1 s move (dt=0 at reset): same edge logic as the official env."""
        px, py = self.x[idx], self.y[idx]
        _, d = kwik_qdr_dist(self.lat[idx][:, None], self.lon[idx][:, None], self.ilat[idx], self.ilon[idx])
        now_los = (d < INTRUSION_NM) & self.intr_mask[idx]
        new = now_los & ~self.in_los[idx]
        self.m_intr_ev[idx] += new.sum(1).float()
        self.m_intr_t[idx] += now_los.sum(1).float() * dt
        self.in_los[idx] = now_los
        inside, _ = self._poly_query(px[:, None], py[:, None], self.obs_v[idx, ..., 0], self.obs_v[idx, ..., 1], None)
        now_obs = inside[:, 0, :] & self.obs_mask[idx]
        self.m_rest_ev[idx] += (now_obs & ~self.in_obs[idx]).sum(1).float()
        self.m_rest_t[idx] += now_obs.any(1).float() * dt
        self.in_obs[idx] = now_obs
        sin_, _ = self._poly_query(px[:, None], py[:, None], self.sec_v[idx, None, :, 0], self.sec_v[idx, None, :, 1], None)
        outside = ~sin_[:, 0, 0]
        self.m_sec_ev[idx] += (outside & ~self.outside[idx]).float()
        self.m_sec_t[idx] += outside.float() * dt
        self.outside[idx] = outside
        _, dg = kwik_qdr_dist(self.lat[idx], self.lon[idx], self.goal_ll[idx, 0], self.goal_ll[idx, 1])
        self.reached[idx] = self.reached[idx] | (dg < GOAL_CAPTURE_NM)

    def _geo_step(self, lat, lon, hdg_deg, gs, dt=1.0):
        """BlueSky traffic.update_pos: lat += gs_n dt / R; lon += gs_e dt / (cos lat R)."""
        h = torch.deg2rad(hdg_deg)
        lat2 = lat + torch.rad2deg(dt * gs * torch.cos(h) / REARTH)
        lon2 = lon + torch.rad2deg(dt * gs * torch.sin(h) / (torch.cos(torch.deg2rad(lat2)) * REARTH))
        return lat2, lon2

    def _to_nm(self, lat, lon, idx):
        """Same projection as the BlueSky env's observation (cosine of the sector centre)."""
        c0 = self.clat0[idx]; c1 = self.clon0[idx]; cc = self.cosc[idx]
        if lat.dim() == 2:
            c0, c1, cc = c0[:, None], c1[:, None], cc[:, None]
        return (lat - c0) * 60.0, (lon - c1) * 60.0 * cc

    def _move_substep(self, active):
        """One simulated second for envs in `active` (bool mask), with BlueSky's own rules."""
        idx = active.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            return
        self.cas[idx], tas = step_speed(self.cas[idx], self.tgt_cas[idx])
        ceil = TURN / tas.clamp_min(1.0)
        self.hdg[idx] = (self.hdg[idx] + torch.clamp(_wrap180(self.tgt_hdg[idx] - self.hdg[idx]), -ceil, ceil)) % 360.0
        self.lat[idx], self.lon[idx] = self._geo_step(self.lat[idx], self.lon[idx], self.hdg[idx], tas)
        self.x[idx], self.y[idx] = self._to_nm(self.lat[idx], self.lon[idx], idx)
        # intruders: fly-by waypoint switching, bank-limited turn toward the active waypoint
        itas = tas_of(self.intr_cas[idx])
        wp = self.iwp[idx]; rn = self.route_n[idx]
        has = wp < rn
        wi = wp.clamp(max=self.W - 1)
        tll = self.routes_ll[idx].gather(2, wi[..., None, None].expand(-1, -1, 1, 2))[:, :, 0, :]
        brg, dist = kwik_qdr_dist(self.ilat[idx], self.ilon[idx], tll[..., 0], tll[..., 1])
        nxt_i = (wp + 1).clamp(max=self.W - 1)
        has_next = (wp + 1) < rn
        nll = self.routes_ll[idx].gather(2, nxt_i[..., None, None].expand(-1, -1, 1, 2))[:, :, 0, :]
        brg_next, _ = kwik_qdr_dist(tll[..., 0], tll[..., 1], nll[..., 0], nll[..., 1])
        dpsi = _wrap180(brg_next - brg).abs()
        R = itas ** 2 / (G * math.tan(BANK)) / NM2M
        turn_dist = torch.where(has_next, torch.minimum(R * torch.tan(torch.deg2rad(dpsi / 2.0)), 4.0 * R), torch.full_like(R, 1.0 / NM2M))
        leg = self.ileg_dir[idx]
        trk = self.ihdg[idx]
        close2wp = dist * NM2M / itas.clamp_min(1e-4) < 4.0
        tooclose2turn = close2wp & (_wrap180(trk - brg).abs() > 90.0)
        passed = tooclose2turn | (_wrap180(brg - leg).abs() > 90.0)
        switch = has & ((dist < turn_dist) | passed)
        self.iwp[idx] = wp + switch.long()
        # the new leg direction is the bearing from the passed waypoint to the new active one
        self.ileg_dir[idx] = torch.where(switch, brg_next, leg)
        # re-aim after a switch
        wp2 = self.iwp[idx]; has2 = wp2 < rn
        wi2 = wp2.clamp(max=self.W - 1)
        tll2 = self.routes_ll[idx].gather(2, wi2[..., None, None].expand(-1, -1, 1, 2))[:, :, 0, :]
        brg2, _ = kwik_qdr_dist(self.ilat[idx], self.ilon[idx], tll2[..., 0], tll2[..., 1])
        target = torch.where(has2, brg2, self.ihdg[idx])
        iceil = TURN / itas.clamp_min(1.0)
        self.ihdg[idx] = (self.ihdg[idx] + torch.clamp(_wrap180(target - self.ihdg[idx]), -iceil, iceil)) % 360.0
        self.ilat[idx], self.ilon[idx] = self._geo_step(self.ilat[idx], self.ilon[idx], self.ihdg[idx], itas)
        self.ix[idx], self.iy[idx] = self._to_nm(self.ilat[idx], self.ilon[idx], idx)
        self.t[idx] += 1.0
        self._metrics_substep(idx, dt=1.0)

    def step(self, actions):
        """Advance all envs one decision (10 s). Returns (reward, terminated, truncated) tensors."""
        base = self._snapshot()
        self.apply_action(actions)
        for _ in range(self.ac.action_frequency):
            active = ~self.reached & (self.t < TIME_LIMIT)
            self._move_substep(active)
        terminated = self.reached.clone()
        truncated = (~terminated) & (self.t >= TIME_LIMIT)
        self._ctx = self.compute_context()
        reward, violated = self.reward(base)
        self.ep_viol |= violated
        return reward, terminated, truncated

    def _snapshot(self):
        return dict(intr_ev=self.m_intr_ev.clone(), intr_t=self.m_intr_t.clone(), rest_ev=self.m_rest_ev.clone(),
                    rest_t=self.m_rest_t.clone(), sec_ev=self.m_sec_ev.clone(), sec_t=self.m_sec_t.clone(),
                    reached=self.reached.clone())

    # -------------------------------------------------------------- context
    def compute_context(self):
        N = self.N
        gb, gd = self._goal_bearing_dist()
        tas = self.cas * TAS_OVER_CAS
        tracks = self.intruder_tracks(self.track_T, self.fan_dt)                         # (N, I, T, 2)
        targets = (gb[:, None] + self.fan_offsets[None, :]) % 360.0
        xs, ys = self.project(targets, tas, self.fan_T, self.fan_dt)
        obs_c, sec_c, traf_c = self.fan_clearances(xs, ys, tracks[:, :, :self.fan_T])
        fan = {"obstacle": torch.stack([obs_c[:, :, m].amin(2) for m in self.win_masks], 2),
               "sector": torch.stack([sec_c[:, :, m].amin(2) for m in self.win_masks], 2),
               "traffic": torch.stack([traf_c[:, :, m].amin(2) for m in self.win_masks], 2)}
        axs, ays = self.project(self.hdg[:, None], tas, self.ahead_T, self.fan_dt)
        afx, afy = axs.reshape(N, -1), ays.reshape(N, -1)
        a_obs_each = self.obstacle_clear(afx, afy).amin(dim=1)                              # (N, M)
        a_obs = a_obs_each.amin(1)
        a_sec = self.sector_clear(afx, afy).amin(1)
        d = torch.hypot(axs[:, 0, :, None] - tracks[:, :, :self.ahead_T, 0].transpose(1, 2),
                        ays[:, 0, :, None] - tracks[:, :, :self.ahead_T, 1].transpose(1, 2))   # (N, T, I)
        d = torch.where(self.intr_mask[:, None, :], d, torch.full_like(d, INF))
        a_traf = d.amin(dim=(1, 2)) - INTRUSION_NM
        obs_now = self.obstacle_clear(self.x[:, None], self.y[:, None])[:, 0, :]              # (N, M)
        sec_now = self.sector_clear(self.x[:, None], self.y[:, None])[:, 0]
        dnow = torch.hypot(self.ix - self.x[:, None], self.iy - self.y[:, None])
        dnow = torch.where(self.intr_mask, dnow, torch.full_like(dnow, INF))
        sep_min = dnow.amin(1) - INTRUSION_NM
        return dict(gb=gb, gd=gd, tas=tas, tracks=tracks, fan=fan, a_obs=a_obs, a_sec=a_sec, a_traf=a_traf,
                    a_obs_each=a_obs_each, obs_now=obs_now, sec_now=sec_now, sep_min=sep_min, dnow=dnow)

    # ---------------------------------------------------------- observation
    def observe(self):
        c = self._ctx; oc = self.oc; N = self.N
        cn = oc.clear_norm_nm
        ncl = lambda v, norm=cn: torch.clamp(v / norm, -1.0, 3.0)
        rel = torch.deg2rad(_wrap180(c["gb"] - self.hdg))
        own = torch.stack([
            c["gd"] / oc.goal_norm_nm, torch.cos(rel), torch.sin(rel), (c["tas"] - 150.0) / 20.0,
            1.0 - torch.clamp(self.t / TIME_LIMIT, max=1.0),
            *[self.hist[:, i] for i in range(oc.history_len)],
            self.prev_spd, self.cmd_off / 90.0, (TURN_K / c["tas"].clamp_min(1.0)) / 20.0,
            ncl(c["a_obs"]), ncl(c["a_sec"]), ncl(c["a_traf"]),
        ], dim=1)
        # traffic rows
        dn, de = self.ix - self.x[:, None], self.iy - self.y[:, None]
        h = torch.deg2rad(self.hdg)[:, None]
        xb, yb = dn * torch.cos(h) + de * torch.sin(h), -dn * torch.sin(h) + de * torch.cos(h)
        ovn, ove = c["tas"] * torch.cos(torch.deg2rad(self.hdg)), c["tas"] * torch.sin(torch.deg2rad(self.hdg))
        ig = self.intr_cas * TAS_OVER_CAS
        ivn, ive = ig * torch.cos(torch.deg2rad(self.ihdg)), ig * torch.sin(torch.deg2rad(self.ihdg))
        rvn, rve = ivn - ovn[:, None], ive - ove[:, None]
        vxb, vyb = rvn * torch.cos(h) + rve * torch.sin(h), -rvn * torch.sin(h) + rve * torch.cos(h)
        rng = torch.hypot(dn, de)
        rmx, rmy = dn * NM2M, de * NM2M
        vv = rvn * rvn + rve * rve
        tcpa = torch.where(vv > 1e-9, -(rmx * rvn + rmy * rve) / vv.clamp_min(1e-9), torch.zeros_like(vv)).clamp(0, HORIZON_S)
        dcpa = torch.hypot(rmx + rvn * tcpa, rmy + rve * tcpa) / NM2M
        closing = -(rmx * rvn + rmy * rve) / (rng * NM2M).clamp_min(1.0)
        own_rel_n, own_rel_e = -rvn, -rve
        cos_a = (own_rel_n * rmx + own_rel_e * rmy) / (torch.hypot(own_rel_n, own_rel_e) * torch.hypot(rmx, rmy)).clamp_min(1e-9)
        angle = torch.arccos(cos_a.clamp(-1, 1))
        half = torch.arcsin((5.0 / rng.clamp_min(1e-6)).clamp(0, 1))
        cone = angle - half
        # next waypoint preview
        wp = self.iwp; has = wp < self.route_n
        wi = wp.clamp(max=self.W - 1)
        tx = self.routes.gather(2, wi[..., None, None].expand(-1, -1, 1, 2))[:, :, 0, :]
        dwx, dwy = tx[..., 0] - self.ix, tx[..., 1] - self.iy
        dwp = torch.hypot(dwx, dwy)
        t_next = torch.where(has, torch.clamp(dwp * NM2M / ig.clamp_min(1.0), max=HORIZON_S), torch.full_like(dwp, HORIZON_S))
        has_next = (wp + 1) < self.route_n
        nxi = (wp + 1).clamp(max=self.W - 1)
        nx = self.routes.gather(2, nxi[..., None, None].expand(-1, -1, 1, 2))[:, :, 0, :]
        b_now = torch.rad2deg(torch.atan2(dwy, dwx)) % 360.0
        b_next = torch.rad2deg(torch.atan2(nx[..., 1] - tx[..., 1], nx[..., 0] - tx[..., 0])) % 360.0
        d_next = torch.where(has_next, _wrap180(b_next - b_now), torch.zeros_like(b_now))
        tr = c["tracks"]
        i60 = min(int(round(60.0 / self.fan_dt)) - 1, tr.shape[2] - 1); i120 = min(int(round(120.0 / self.fan_dt)) - 1, tr.shape[2] - 1)
        f60n, f60e = tr[:, :, i60, 0] - self.x[:, None], tr[:, :, i60, 1] - self.y[:, None]
        f120n, f120e = tr[:, :, i120, 0] - self.x[:, None], tr[:, :, i120, 1] - self.y[:, None]
        fx60, fy60 = f60n * torch.cos(h) + f60e * torch.sin(h), -f60n * torch.sin(h) + f60e * torch.cos(h)
        fx120, fy120 = f120n * torch.cos(h) + f120e * torch.sin(h), -f120n * torch.sin(h) + f120e * torch.cos(h)
        rn_ = oc.range_norm_nm
        feats = torch.stack([
            torch.clamp(xb / rn_, -3, 3), torch.clamp(yb / rn_, -3, 3), vxb / 150.0, vyb / 150.0,
            torch.clamp(rng / rn_, 0, 3), closing / 150.0, torch.clamp(dcpa / 10.0, 0, 3), tcpa / HORIZON_S,
            cone / math.pi, t_next / HORIZON_S, d_next / 180.0,
            torch.clamp(fx60 / rn_, -3, 3), torch.clamp(fy60 / rn_, -3, 3), torch.clamp(fx120 / rn_, -3, 3), torch.clamp(fy120 / rn_, -3, 3),
        ], dim=2)                                                                           # (N, I, 15)
        # sort by range, masked to the back
        key = torch.where(self.intr_mask, rng, torch.full_like(rng, INF))
        order = key.argsort(dim=1)
        feats = feats.gather(1, order[..., None].expand(-1, -1, 15))
        tmask = self.intr_mask.gather(1, order).float()
        feats = feats * tmask[..., None]
        feats = feats[:, :oc.max_intruders]; tmask = tmask[:, :oc.max_intruders]
        # obstacles
        cx, cy = self.obs_v[..., 0].mean(2), self.obs_v[..., 1].mean(2)          # padded repeats bias the mean slightly; use masked mean
        vm = self.obs_vmask.float()
        cx = (self.obs_v[..., 0] * vm).sum(2) / vm.sum(2).clamp_min(1); cy = (self.obs_v[..., 1] * vm).sum(2) / vm.sum(2).clamp_min(1)
        circ = (torch.hypot(self.obs_v[..., 0] - cx[..., None], self.obs_v[..., 1] - cy[..., None]) * vm).amax(2)
        orows = []
        for m in range(self.M):
            qx, qy = self.nearest_boundary(self.x, self.y, self.obs_v[:, m, :, 0], self.obs_v[:, m, :, 1])
            relb = torch.deg2rad(_wrap180(torch.rad2deg(torch.atan2(qy - self.y, qx - self.x)) % 360.0 - self.hdg))
            dnc, dec = cx[:, m] - self.x, cy[:, m] - self.y
            cxb, cyb = dnc * torch.cos(h[:, 0]) + dec * torch.sin(h[:, 0]), -dnc * torch.sin(h[:, 0]) + dec * torch.cos(h[:, 0])
            row = torch.stack([
                torch.clamp(cxb / rn_, -3, 3), torch.clamp(cyb / rn_, -3, 3), torch.clamp(torch.hypot(dnc, dec) / rn_, 0, 3),
                circ[:, m] / 20.0, torch.clamp(c["obs_now"][:, m] / 20.0, -3, 3), torch.cos(relb), torch.sin(relb),
                torch.clamp(c["a_obs_each"][:, m] / 20.0, -3, 3)], dim=1)
            orows.append(row)
        obst = torch.stack(orows, 1) * self.obs_mask[..., None].float()
        obst = obst[:, :oc.max_obstacles]; omask = self.obs_mask[:, :oc.max_obstacles].float()
        # sector
        qx, qy = self.nearest_boundary(self.x, self.y, self.sec_v[..., 0], self.sec_v[..., 1])
        relb = torch.deg2rad(_wrap180(torch.rad2deg(torch.atan2(qy - self.y, qx - self.x)) % 360.0 - self.hdg))
        sector = torch.stack([(c["sec_now"] > 0).float(), torch.clamp(c["sec_now"] / 30.0, -3, 3), torch.cos(relb), torch.sin(relb),
                              torch.clamp(c["a_sec"] / 30.0, -3, 3)], dim=1)
        fan = torch.cat([ncl(c["fan"]["obstacle"]), ncl(c["fan"]["sector"]), ncl(c["fan"]["traffic"])], dim=2)
        out = {"own": own, "traffic": feats, "traffic_mask": tmask, "obstacle": obst, "obstacle_mask": omask,
               "sector": sector, "fan": fan}
        if getattr(oc, "path_fan", False):
            out["path"] = self._path_features(c)
        return {k: torch.nan_to_num(v, nan=0.0, posinf=3.0, neginf=-3.0) for k, v in out.items()}

    # --------------------------------------------------------------- reward
    def reward(self, base):
        rc = self.rc; c = self._ctx
        reached_now = self.reached & ~base["reached"]
        trunc_now = (self.t >= TIME_LIMIT) & ~self.reached
        terminal = reached_now | trunc_now
        r_goal = reached_now.float() * rc.goal_reward
        r_timeout = trunc_now.float() * rc.timeout_penalty
        r_prog = rc.progress_weight * (self.prev_goal_d - c["gd"])
        self.prev_goal_d = c["gd"].clone()
        dt = float(self.ac.action_frequency)
        r_time = torch.full_like(r_goal, rc.time_cost_per_s * dt)
        r_off = -rc.w_offset * self.off_frac.abs()
        sig = torch.sigmoid
        risk = torch.maximum(torch.maximum(sig((rc.potential_warning_nm - c["a_obs"]) / rc.potential_sigma_nm),
                                           sig((rc.potential_warning_nm - c["a_sec"]) / rc.potential_sigma_nm)),
                             sig((rc.traffic_buffer_nm - c["a_traf"]) / 0.75))
        phi = torch.where(terminal, torch.zeros_like(risk), -rc.w_potential * risk)
        r_pot = rc.gamma * phi - self.prev_phi
        self.prev_phi = phi
        obs_min = c["obs_now"].amin(1)
        frac = lambda clear, buf: torch.clamp(1.0 - clear / buf, 0.0, 1.0) * (clear < INF / 2).float()
        r_margin = -rc.w_margin * torch.maximum(torch.maximum(frac(obs_min, rc.obstacle_buffer_nm), frac(c["sec_now"], rc.sector_buffer_nm)),
                                                frac(c["sep_min"], rc.traffic_buffer_nm))
        d_los_ev = self.m_intr_ev - base["intr_ev"]; d_los_t = self.m_intr_t - base["intr_t"]
        d_obs_ev = self.m_rest_ev - base["rest_ev"]; d_obs_t = self.m_rest_t - base["rest_t"]
        d_sec_ev = self.m_sec_ev - base["sec_ev"]; d_sec_t = self.m_sec_t - base["sec_t"]
        spawn = self.t <= rc.spawn_grace_s
        r_los_ev = torch.where(spawn, torch.zeros_like(d_los_ev), rc.r_los_entry * d_los_ev)
        los_depth = torch.clamp(-c["sep_min"] / 5.0, min=0.0) * (c["sep_min"] < INF / 2).float()
        r_los_sev = -rc.w_los_severity * d_los_t * (1.0 + 1.5 * los_depth)
        r_obs_ev = rc.r_obstacle_entry * d_obs_ev
        obs_depth = torch.clamp(-obs_min, min=0.0, max=rc.depth_clip_nm)
        r_obs_sev = -rc.w_obstacle_severity * d_obs_t * (1.0 + 1.5 * obs_depth)
        r_sec_ev = rc.r_sector_exit * d_sec_ev
        r_sec_sev = -rc.w_sector_severity * d_sec_t
        new_viol = ((d_obs_ev + d_sec_ev) > 0) | ((d_los_ev > 0) & ~spawn)
        r_first = torch.where(new_viol & ~self.ep_viol, torch.full_like(r_goal, rc.r_first_violation), torch.zeros_like(r_goal))
        total = (r_goal + r_timeout + r_prog + r_time + r_off + r_pot + r_margin + r_first +
                 r_los_ev + r_los_sev + r_obs_ev + r_obs_sev + r_sec_ev + r_sec_sev) * rc.reward_scale
        violated = ((d_los_ev + d_obs_ev + d_sec_ev) > 0) | ((d_los_t + d_obs_t + d_sec_t) > 0)
        return torch.nan_to_num(total), violated

    def reset_reward_state(self, idx):
        c = self._ctx
        self.prev_goal_d[idx] = c["gd"][idx]
        risk = torch.maximum(torch.maximum(torch.sigmoid((self.rc.potential_warning_nm - c["a_obs"][idx]) / self.rc.potential_sigma_nm),
                                           torch.sigmoid((self.rc.potential_warning_nm - c["a_sec"][idx]) / self.rc.potential_sigma_nm)),
                             torch.sigmoid((self.rc.traffic_buffer_nm - c["a_traf"][idx]) / 0.75))
        self.prev_phi[idx] = -self.rc.w_potential * risk
        self.ep_viol[idx] = False

    def metrics(self, i):
        return {"waypoint_reached": float(self.reached[i]), "flight_time": float(self.t[i]),
                "intrusion_events": float(self.m_intr_ev[i]), "intrusion_time": float(self.m_intr_t[i]),
                "restricted_area_events": float(self.m_rest_ev[i]), "time_in_restricted_area": float(self.m_rest_t[i]),
                "sector_exit_events": float(self.m_sec_ev[i]), "time_outside_sector": float(self.m_sec_t[i]),
                "total_reward": 0.0}
