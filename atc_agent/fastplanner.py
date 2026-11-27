"""GPU port of the lattice planner (atc_agent/planner.py v5) for teacher labels inside FastSim.

Static geometry (obstacle clearance, sector clearance, shortest-path cost-to-go) is sampled once per
scenario on a 0.5 NM grid and kept on the GPU as fp16 tensors (~0.65 GB for 1000 scenarios); every
decision is then a batched roll-out of the plan lattice plus bilinear grid lookups. Exact polygon
queries (FastSim._poly_query) would need N x P x T x V elements, billions at 2048 environments.

Differences from the CPU planner, chosen for the batch: sample step 4 s instead of 2 s, grid cells
0.5 NM instead of 0.25, and plan commitment is a bonus for keeping the previous first heading and
speed instead of carrying the exact previous plan. scripts/validate_fastplanner.py measures the
agreement with the CPU planner.

Output per environment: the full cost table over (first heading, speed) candidates, which is the
distillation target for the candidate-scoring student, plus the best action in competition form.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from .dynamics import ACCEL_MAX_MS_PER_S, DECEL_MAX_MS_PER_S, TURN_K
from .fastsim import FastSim, NM2M, TAS_OVER_CAS
from .geometry import HazardField, Polygon2D
from .planner import DistanceField, StaticClearanceGrid


def scenario_id(s):
    from .evaluation import scenario_id as _sid
    return _sid(s)

CELL_NM = 0.5


def build_grid_cache(scenarios, path, cell_nm=CELL_NM, inflate_nm=0.5, sector_margin_nm=0.5, verbose=True):
    """Per-scenario obstacle / sector clearance and cost-to-go grids on a common (NX, NY) raster.
    Saved as a torch file: grids (S, 3, NX, NY) fp16 [obs, sec, ctg], origin (S, 2), cell, ids."""
    import time
    fields = []
    nx = ny = 0
    t0 = time.time()
    for k, s in enumerate(scenarios):
        center = np.asarray(s.center, dtype=float)
        hz = HazardField(center, [Polygon2D.from_latlon(center, o.vertices) for o in s.obstacles],
                         Polygon2D.from_latlon(center, s.sector), 5.0)
        ag = s.agents[0]
        from .geometry import latlon_to_nm
        gx, gy = latlon_to_nm(center, *ag.goal)
        df = DistanceField(hz, (float(gx), float(gy)), cell_nm=cell_nm, inflate_nm=inflate_nm, sector_margin_nm=sector_margin_nm)
        cg = StaticClearanceGrid(hz, cell_nm=cell_nm, pad_nm=6.0)
        # the two grids share the origin convention (sector bbox - pad); align on the field's raster
        assert abs(cg.x0 - df.x0) < 1e-6 and abs(cg.y0 - df.y0) < 1e-6, "grid origins differ"
        n1 = min(df.nx, cg.nx); n2 = min(df.ny, cg.ny)
        fields.append((np.stack([cg.obs[:n1, :n2], cg.sec[:n1, :n2], df.dist[:n1, :n2]]), (df.x0, df.y0)))
        nx = max(nx, n1); ny = max(ny, n2)
        if verbose and (k + 1) % 50 == 0:
            print(f"  grids {k + 1}/{len(scenarios)}  {time.time() - t0:.0f}s", flush=True)
    S = len(scenarios)
    grids = torch.full((S, 3, nx, ny), float("nan"), dtype=torch.float16)
    origin = torch.zeros(S, 2)
    for k, (g, (x0, y0)) in enumerate(fields):
        a, b = g.shape[1], g.shape[2]
        gg = torch.from_numpy(np.nan_to_num(g, posinf=1e4, neginf=-1e4)).to(torch.float16)
        grids[k, :, :a, :b] = gg
        # pad by edge replication so lookups just outside the raster stay sane
        grids[k, :, a:, :b] = gg[:, a - 1:a, :]; grids[k, :, :a, b:] = gg[:, :, b - 1:b]; grids[k, :, a:, b:] = gg[:, a - 1:a, b - 1:b]
        origin[k, 0], origin[k, 1] = x0, y0
    out = dict(grids=grids, origin=origin, cell=float(cell_nm), ids=[scenario_id(s) for s in scenarios])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    if verbose:
        print(f"  saved {path}: {S} scenarios, raster {nx}x{ny}, {grids.numel() * 2 / 1e6:.0f} MB", flush=True)
    return out


class FastPlanner:
    def __init__(self, sim: FastSim, cache_path, offsets_deg=None, taus_s=(20.0, 40.0, 60.0), horizon_s=120.0, dt_s=4.0,
                 speeds=(-1.0, 0.0, 1.0), w_violation=100.0, w_margin=2.0, margin_sigma_nm=0.75, w_goal=2.0, w_speed=0.15,
                 commit_bonus=0.4, reach_nm=2.5, clear_floor_nm=0.2, env_chunk=128, goal_time=False):
        """goal_time: score the goal by time instead of path length. The default goal term is
        (distance flown + cost-to-go at the end) / 10, which is the same for a slow and a fast plan along the
        same path, so only w_speed rewards speed. With goal_time the term is (time used x nominal speed +
        cost-to-go at the end) / 10, so the plan that gets further in the same time is cheaper. Used by the
        multi-agent teacher, whose aircraft drifted slowly around traffic and timed out."""
        self.sim = sim; dev = sim.dev; self.dev = dev
        self.goal_time = bool(goal_time)
        cache = torch.load(cache_path) if isinstance(cache_path, (str, Path)) else cache_path
        self.grids = cache["grids"].to(dev)                      # (S, 3, NX, NY) fp16
        self.origin = cache["origin"].to(dev)                    # (S, 2)
        self.cell = float(cache["cell"])
        self.NX, self.NY = self.grids.shape[2], self.grids.shape[3]
        self.id_to_idx = {sid: k for k, sid in enumerate(cache["ids"])}
        self.offsets = torch.tensor(offsets_deg if offsets_deg is not None else np.arange(-150.0, 150.1, 15.0), dtype=torch.float32, device=dev)
        self.K = int(self.offsets.shape[0]); self.speeds = tuple(speeds); self.S = len(speeds)
        self.taus = tuple(taus_s); self.H = float(horizon_s); self.dt = float(dt_s); self.T = int(round(self.H / self.dt))
        self.w_violation, self.w_margin, self.sigma, self.w_goal, self.w_speed = w_violation, w_margin, margin_sigma_nm, w_goal, w_speed
        self.commit_bonus, self.reach_nm, self.floor = commit_bonus, reach_nm, clear_floor_nm
        K = self.K
        plans = [(a, -1, a) for a in range(K)] + [(a, t, b) for t in range(len(self.taus)) for a in range(K) for b in range(K) if a != b]
        self.plans = torch.tensor(plans, dtype=torch.long, device=dev)                       # (P, 3)
        self.P = int(self.plans.shape[0])
        times = (torch.arange(self.T, device=dev) + 1.0) * self.dt
        tau_of = torch.tensor([self.taus[t] if t >= 0 else self.H for (_, t, _) in plans], device=dev)
        self.seg_b = times[None, :] > tau_of[:, None]                                        # (P, T)
        self.time_w = torch.linspace(3.0, 1.0, self.T, device=dev)
        self.tas_cmd = torch.tensor([self._speed_ms(s) * TAS_OVER_CAS for s in self.speeds], device=dev)  # TAS m/s per speed action
        self.env_chunk = int(env_chunk)
        self.prev_a = torch.full((sim.N,), -1, dtype=torch.long, device=dev)                 # previous first-heading index
        self.prev_s = torch.full((sim.N,), -1, dtype=torch.long, device=dev)
        self._scen_idx = torch.full((sim.N,), -1, dtype=torch.long, device=dev)
        self._scen_ptr = [None] * sim.N

    def _speed_ms(self, s):
        ac = self.sim.ac
        return ac.v_nominal_ms + s * ((ac.v_max_ms - ac.v_nominal_ms) if s >= 0 else (ac.v_nominal_ms - ac.v_min_ms))

    def reset_envs(self, idx):
        self.prev_a[idx] = -1; self.prev_s[idx] = -1
        for i in (idx.tolist() if torch.is_tensor(idx) else list(idx)):
            self._scen_ptr[i] = None

    def _scenario_indices(self):
        """Grid index of each environment's scenario (resolved lazily by scenario id)."""
        for i in range(self.sim.N):
            s = self.sim.scen[i]
            if s is not None and self._scen_ptr[i] is not s:
                self._scen_ptr[i] = s
                self._scen_idx[i] = self.id_to_idx[scenario_id(s)]
        return self._scen_idx

    def _lookup(self, sidx, ch, x, y):
        """Bilinear lookup of grid channel ch at points x, y (n, Q) for scenario indices sidx (n,)."""
        ox = self.origin[sidx, 0][:, None]; oy = self.origin[sidx, 1][:, None]
        fx = ((x - ox) / self.cell).clamp(0, self.NX - 1.001); fy = ((y - oy) / self.cell).clamp(0, self.NY - 1.001)
        i0 = fx.floor().long(); j0 = fy.floor().long(); u = (fx - i0.float()); v = (fy - j0.float())
        g = self.grids[sidx, ch]                                                             # (n, NX, NY) fp16
        n = g.shape[0]
        flat = g.reshape(n, -1).float()
        def at(i, j):
            return flat.gather(1, (i * self.NY + j).reshape(n, -1)).reshape(x.shape)
        return (1 - u) * (1 - v) * at(i0, j0) + u * (1 - v) * at(i0 + 1, j0) + (1 - u) * v * at(i0, j0 + 1) + u * v * at(i0 + 1, j0 + 1)

    @torch.no_grad()
    def cost_table(self, tracks_override=None, export_best=False, env_idx=None):
        """Returns cost (N, K, S): best plan cost per (first heading, speed); the teacher's full ranking.
        tracks_override: (N, I, T, 2) traffic tracks to plan against instead of the replica's forecast.
        export_best: also keep the overall best plan's own track in self.best_xy (N, T, 2)."""
        sim = self.sim; N = sim.N; dev = self.dev
        gb, _ = sim._goal_bearing_dist()
        tas0 = sim.cas * TAS_OVER_CAS
        tracks = tracks_override if tracks_override is not None else sim.intruder_tracks(self.T, self.dt)   # (N, I, T, 2)
        if export_best:
            best_c = torch.full((N,), float("inf"), device=dev)
            self.best_xy = torch.zeros(N, self.T, 2, device=dev)
        sidx_all = self._scenario_indices()
        out = torch.full((N, self.K, self.S), float("inf"), device=dev)
        all_idx = torch.arange(N, device=dev) if env_idx is None else env_idx.to(dev)
        abs_t_all = (gb[:, None] + self.offsets[None, :]) % 360.0                              # (N, K)
        A = self.plans[:, 0]; B = self.plans[:, 2]
        for c0 in range(0, all_idx.shape[0], self.env_chunk):
            sl = all_idx[c0: c0 + self.env_chunk]; n = sl.shape[0]
            sidx = sidx_all[sl]
            tgt_a = abs_t_all[sl][:, A]; tgt_b = abs_t_all[sl][:, B]                          # (n, P)
            tr = tracks[sl]; imask = sim.intr_mask[sl]
            x0 = sim.x[sl]; y0 = sim.y[sl]; h0 = sim.hdg[sl]; t0 = tas0[sl]
            for si in range(self.S):
                # roll-out with turn ceiling and acceleration limit toward the commanded TAS
                hdg = h0[:, None].expand(-1, self.P).clone(); tas = t0[:, None].expand(-1, self.P).clone()
                x = x0[:, None].expand(-1, self.P).clone(); y = y0[:, None].expand(-1, self.P).clone()
                xs = torch.empty(n, self.P, self.T, device=dev); ys = torch.empty_like(xs); dls = torch.empty_like(xs)
                dl = torch.zeros(n, self.P, device=dev)
                for ti in range(self.T):
                    tgt = torch.where(self.seg_b[:, ti][None, :], tgt_b, tgt_a)
                    ceil = TURN_K / tas.clamp_min(1.0) / 10.0 * self.dt
                    d = (tgt - hdg + 180.0) % 360.0 - 180.0
                    hdg = (hdg + torch.clamp(d, -ceil, ceil)) % 360.0
                    tas = tas + torch.clamp(self.tas_cmd[si] - tas, -DECEL_MAX_MS_PER_S * self.dt, ACCEL_MAX_MS_PER_S * self.dt)
                    step = tas * self.dt / NM2M
                    h = torch.deg2rad(hdg)
                    x = x + step * torch.cos(h); y = y + step * torch.sin(h); dl = dl + step
                    xs[:, :, ti] = x; ys[:, :, ti] = y; dls[:, :, ti] = dl
                fx = xs.reshape(n, -1); fy = ys.reshape(n, -1)
                c_obs = self._lookup(sidx, 0, fx, fy).reshape(n, self.P, self.T)
                c_sec = self._lookup(sidx, 1, fx, fy).reshape(n, self.P, self.T)
                ctg = self._lookup(sidx, 2, fx, fy).reshape(n, self.P, self.T)
                c_traf = torch.full((n, self.P, self.T), 1e4, device=dev)
                for ii in range(tr.shape[1]):
                    dd = torch.hypot(xs - tr[:, ii, None, :, 0], ys - tr[:, ii, None, :, 1]) - 5.0
                    dd = torch.where(imask[:, ii][:, None, None], dd, torch.full_like(dd, 1e4))
                    c_traf = torch.minimum(c_traf, dd)
                cost = torch.zeros(n, self.P, device=dev)
                for c in (c_obs, c_sec, c_traf):
                    viol = c < self.floor
                    cost += self.w_violation * (viol.any(dim=2).float() + (viol.float() * self.time_w).sum(2) / self.time_w.sum())
                    cost += self.w_margin * torch.exp(-c.amin(dim=2).clamp_min(0.0) / self.sigma)
                    cost += 0.5 * self.w_margin * (torch.exp(-c.clamp_min(0.0) / self.sigma) * self.time_w).sum(2) / self.time_w.sum()
                reach = ctg <= self.reach_nm
                any_reach = reach.any(dim=2)
                t_reach = torch.where(any_reach, reach.float().argmax(dim=2), torch.full_like(any_reach, self.T - 1, dtype=torch.long))
                if self.goal_time:
                    v_ref = float(self.tas_cmd[self.speeds.index(0.0)] if 0.0 in self.speeds else self.tas_cmd.mean()) / NM2M
                    t_used = (t_reach.float() + 1.0) * self.dt
                    cost += self.w_goal * torch.where(any_reach, t_used * v_ref, self.T * self.dt * v_ref + ctg[:, :, -1]) / 10.0
                else:
                    at_reach = dls.gather(2, t_reach[..., None])[..., 0]
                    cost += self.w_goal * torch.where(any_reach, at_reach, dls[:, :, -1] + ctg[:, :, -1]) / 10.0
                cost += self.w_speed * (-self.speeds[si])
                # commitment: bonus for plans that keep the previous first heading and speed
                keep = (A[None, :] == self.prev_a[sl][:, None]) & (self.prev_s[sl][:, None] == si)
                cost = cost - self.commit_bonus * keep.float()
                # reduce to the best plan per first heading
                tbl = torch.full((n, self.K), float("inf"), device=dev)
                tbl.scatter_reduce_(1, A[None, :].expand(n, -1), cost, reduce="amin", include_self=True)
                out[sl, :, si] = tbl
                if export_best:
                    cmin, arg = cost.min(dim=1)
                    better = cmin < best_c[sl]
                    ii = torch.arange(n, device=dev)
                    bxy = torch.stack([xs[ii, arg], ys[ii, arg]], dim=-1)                       # (n, T, 2)
                    best_c[sl] = torch.where(better, cmin, best_c[sl])
                    self.best_xy[sl] = torch.where(better[:, None, None], bxy, self.best_xy[sl])
        return out

    @torch.no_grad()
    def act(self):
        """Teacher action (N, 2) in competition form plus the cost table (N, K, S)."""
        tbl = self.cost_table()
        flat = tbl.reshape(self.sim.N, -1).argmin(dim=1)
        a_idx = flat // self.S; s_idx = flat % self.S
        self.prev_a = a_idx; self.prev_s = s_idx
        off = self.offsets[a_idx]
        frac = torch.clamp(off / self.sim.ac.residual_deg, -1.0, 1.0)
        a_hdg = torch.sign(frac) * frac.abs() ** (1.0 / self.sim.ac.residual_exponent)
        spd = torch.tensor(self.speeds, device=self.dev)[s_idx]
        return torch.stack([a_hdg, spd], dim=1), tbl
