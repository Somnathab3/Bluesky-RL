"""Many beam searches in one GPU batch (exact BlueSky motion): one job = one aircraft against given traffic tracks.

A GPU call costs about the same for 60 thousand and 600 thousand values, so the searches of all ten aircraft (or of many
placing orders) run together. Same search as sa_beam_exact.py for clean flights: every 10 s all 63 actions, states ranked by
time flown + shortest-path distance around the areas at the fastest speed, best per cell kept, areas / sector / 5 NM as walls.
Clearance to areas and sector is read from a 0.05 NM grid (margin 0.02 NM); the caller checks the chosen flight exactly.
"""
from __future__ import annotations
import math
import numpy as np
import torch

from sa_beam_exact import NM_DEG, OFFS, TAS0, TURN, TV, TV_OPEN, Clear, axmax

CELL, FCELL = 0.05, 0.25


class Episode:
    """Everything of a scenario that all searches share: clearance grid and one cost-to-go field per aircraft (built on demand)."""

    def __init__(self, s, dev="cuda", cache=None):
        """cache: .npz path; the maps (step 1) are built once and read from it afterwards."""
        import os
        self.s, self.dev = s, dev; self._f = {}; self.cache = cache
        if cache and os.path.exists(cache):
            z = np.load(cache); self.c = z["c"]; self.cosc = float(z["cosc"]); self.gx, self.gy, self.fx0, self.fy0 = (float(v) for v in z["o"]); self.FN, self.FM = (int(v) for v in z["n"])
            self.grid = torch.as_tensor(z["grid"].astype(np.float32), device=dev); self._f = {k: torch.as_tensor(z["field"][k], device=dev) for k in range(len(s.agents))}; return
        import shapely
        from scipy.sparse import coo_matrix
        from ma_joint_plan import polys_nm
        from planner_bench_ma import Geometry
        g = self.g = Geometry(s); self.c = np.asarray(g.c, float); self.cosc = math.cos(math.radians(self.c[0]))
        obst, sec = polys_nm(g); x0, y0, x1, y1 = g.sector.bounds; pad = 1.0
        self.gx, self.gy = x0 - pad, y0 - pad; nx, ny = int((x1 - x0 + 2 * pad) / CELL) + 2, int((y1 - y0 + 2 * pad) / CELL) + 2
        X = self.gx + CELL * torch.arange(nx, device=dev); Y = self.gy + CELL * torch.arange(ny, device=dev); ca, cs = Clear(list(obst), dev), Clear([sec], dev)
        self.grid = torch.empty(nx, ny, device=dev)
        for i in range(0, nx, 64):
            p, q = torch.meshgrid(X[i: i + 64], Y, indexing="ij"); p, q = p.reshape(-1), q.reshape(-1)
            self.grid[i: i + 64] = torch.minimum(ca(p, q).min(1).values, -cs(p, q)[:, 0]).view(-1, ny)
        # grid graph around the areas for the cost-to-go (shared by all aircraft)
        xs = np.arange(x0 - 2, x1 + 2, FCELL); ys = np.arange(y0 - 2, y1 + 2, FCELL); self.fx0, self.fy0, self.FN, self.FM = xs[0], ys[0], len(xs), len(ys)
        FX, FY = np.meshgrid(xs, ys, indexing="ij"); self.fxy = (FX.ravel(), FY.ravel()); pts = shapely.points(*self.fxy); blocked = ~shapely.covers(g.sector, pts)
        for o in g.obst:
            blocked |= shapely.covers(o, pts)
        self.blocked = blocked; idx = np.arange(self.FN * self.FM).reshape(self.FN, self.FM); rows, cols, w = [], [], []
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            a = idx[max(0, -di): self.FN - max(0, di), max(0, -dj): self.FM - max(0, dj)].ravel()
            ii, jj = np.meshgrid(np.arange(self.FN), np.arange(self.FM), indexing="ij"); m = (ii + di < self.FN) & (jj + dj >= 0) & (jj + dj < self.FM)
            a, b = idx[m], idx[(ii + di)[m], (jj + dj)[m]]; ok = ~blocked[a] & ~blocked[b]
            rows += [a[ok], b[ok]]; cols += [b[ok], a[ok]]; w += [np.full(ok.sum() * 2, FCELL * math.hypot(di, dj))]
        self.graph = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(self.FN * self.FM,) * 2).tocsr()
        if cache:
            for k in range(len(s.agents)):
                self.field(k)
            os.makedirs(os.path.dirname(cache), exist_ok=True); tmp = cache + ".tmp.npz"
            np.savez(tmp, c=self.c, cosc=self.cosc, o=np.array([self.gx, self.gy, self.fx0, self.fy0]), n=np.array([self.FN, self.FM]), grid=self.grid.cpu().numpy().astype(np.float16), field=np.stack([self._f[k].cpu().numpy() for k in range(len(s.agents))])); os.replace(tmp, cache)

    def field(self, k):
        if k not in self._f:
            from atc_agent.fastsim import GOAL_CAPTURE_NM
            from atc_agent.geometry import latlon_to_nm
            from scipy.sparse.csgraph import dijkstra
            go = np.array(latlon_to_nm(self.c, *self.s.agents[k].goal)); d = np.hypot(self.fxy[0] - go[0], self.fxy[1] - go[1]); src = np.nonzero((d <= GOAL_CAPTURE_NM) & ~self.blocked)[0]
            if len(src) == 0:
                src = np.array([int(d.argmin())])
            D = dijkstra(self.graph, directed=False, indices=src, min_only=True); self._f[k] = torch.as_tensor(np.where(np.isfinite(D), D, 1e4).reshape(self.FN, self.FM), dtype=torch.float32, device=self.dev)
        return self._f[k]

    def clear(self, x, y):
        """Clearance (NM) to the nearest area or the sector edge, bilinear; outside the grid negative."""
        u, v = (x - self.gx) / CELL, (y - self.gy) / CELL; nx, ny = self.grid.shape; inside = (u >= 0) & (v >= 0) & (u < nx - 1) & (v < ny - 1)
        u, v = u.clamp(0, nx - 1.001), v.clamp(0, ny - 1.001); i, j = u.long(), v.long(); p, q = u - i, v - j; G = self.grid
        r = (1 - p) * (1 - q) * G[i, j] + p * (1 - q) * G[i + 1, j] + (1 - p) * q * G[i, j + 1] + p * q * G[i + 1, j + 1]
        return torch.where(inside, r, torch.full_like(r, -1.0))


def batch_search(ep, jobs, beam=300, sep=0.02, margin=0.02, dedup=0.5):
    """jobs: [(aircraft, traffic tracks (T, n, 2) NM or None, latest arrival s, opens_slow)] -> [(time, actions) or None] per job."""
    from atc_agent.fastsim import GOAL_CAPTURE_NM, _wrap180
    dev, f = ep.dev, torch.float32; J = len(jobs); c = ep.c; s = ep.s; nA = 63
    col = lambda v: torch.as_tensor(np.asarray(v), dtype=f, device=dev)[:, None]
    ag = [s.agents[j[0]] for j in jobs]; gla, glo = col([a.goal[0] - c[0] for a in ag]), col([a.goal[1] - c[1] for a in ag]); tmax = torch.as_tensor([float(j[2]) for j in jobs], device=dev)
    F = torch.stack([ep.field(j[0]) for j in jobs]); slow = torch.as_tensor([bool(j[3]) for j in jobs], device=dev)[:, None]
    Tm = int(max(j[2] for j in jobs)) + 10; nt = max([j[1].shape[1] for j in jobs if j[1] is not None] or [0])
    Tr = torch.full((J, Tm, max(nt, 1), 2), math.nan, dtype=f, device=dev)
    for q, j in enumerate(jobs):
        if j[1] is not None:
            t = j[1][:Tm]; Tr[q, : len(t), : t.shape[1]] = torch.as_tensor(np.asarray(t), dtype=f, device=dev)
    B = beam; off = torch.as_tensor(OFFS, dtype=f, device=dev); tv = torch.as_tensor(TV, dtype=f, device=dev); ai = torch.arange(nA, device=dev); row = torch.arange(J, device=dev)[:, None]
    z = lambda v: col(v).repeat(1, B).clone()
    la, lo, h, v = z([a.start[0] - c[0] for a in ag]), z([a.start[1] - c[1] for a in ag]), z([a.heading for a in ag]), z([a.speed * TAS0 for a in ag]); valid = torch.zeros(J, B, dtype=torch.bool, device=dev); valid[:, 0] = True
    best_t = torch.full((J,), math.inf, device=dev); best_n = torch.full((J,), -1, dtype=torch.long, device=dev); best_i = torch.zeros(J, dtype=torch.long, device=dev); steps = []; vmax = TV[-1] / 1852.0

    def ctg(x, y):
        u = ((x - ep.fx0) / FCELL).clamp(0, ep.FN - 1.001); w = ((y - ep.fy0) / FCELL).clamp(0, ep.FM - 1.001); i, j = u.long(), w.long(); p, q = u - i, w - j
        return (1 - p) * (1 - q) * F[row, i, j] + p * (1 - q) * F[row, i + 1, j] + (1 - p) * q * F[row, i, j + 1] + p * q * F[row, i + 1, j + 1]
    for n in range(Tm // 10):
        rep = lambda q: q[:, :, None].expand(J, B, nA).reshape(J, -1)
        A = rep(la).clone(); O = rep(lo).clone(); H = rep(h).clone(); V = rep(v).clone(); alive = rep(valid).clone(); act = ai.repeat(B)[None].expand(J, -1)
        dy, dx = gla - A, (glo - O) * torch.cos(torch.deg2rad(c[0] + 0.5 * (A + gla))); th = (torch.rad2deg(torch.atan2(dx, dy)) + off[act // 3]) % 360.0; tg = tv[act % 3]
        if n < 4:
            tg = torch.where(slow & (act % 3 == 0), torch.full_like(tg, TV_OPEN), tg)
        reach = torch.full_like(A, math.inf)
        for k in range(10):
            t = 10 * n + k + 1; go = alive & ~torch.isfinite(reach)
            ax = axmax(V); V = torch.where(go, V + torch.maximum(torch.minimum(tg - V, ax), -ax), V); cl = TURN / V.clamp_min(1.0)
            H = torch.where(go, (H + torch.maximum(torch.minimum(_wrap180(th - H), cl), -cl)) % 360.0, H); r = torch.deg2rad(H)
            A2 = A + torch.rad2deg(V * torch.cos(r) / 6371000.0); O2 = O + torch.rad2deg(V * torch.sin(r) / (torch.cos(torch.deg2rad(c[0] + A2)) * 6371000.0)); A = torch.where(go, A2, A); O = torch.where(go, O2, O)
            x, y = A * 60.0, O * 60.0 * ep.cosc; ok = ep.clear(x, y) >= margin
            if nt and t <= Tm:
                I = Tr[:, t - 1]; cc = torch.cos(torch.deg2rad(c[0] + (x[:, :, None] + I[:, None, :, 0]) / 120.0)) / ep.cosc
                d = torch.hypot(x[:, :, None] - I[:, None, :, 0], (y[:, :, None] - I[:, None, :, 1]) * cc) * (NM_DEG / 60.0); ok &= torch.nan_to_num(d, nan=99.0).amin(2) >= 5.0 + sep
            alive &= ~go | ok
            dy, dx = gla - A, (glo - O) * torch.cos(torch.deg2rad(c[0] + 0.5 * (A + gla)))
            reach = torch.where(go & alive & (NM_DEG * torch.hypot(dy, dx) < GOAL_CAPTURE_NM), torch.full_like(reach, float(t)), reach)
        x, y = A * 60.0, O * 60.0 * ep.cosc; done = alive & torch.isfinite(reach); cand = torch.where(done, reach, torch.full_like(reach, math.inf)); m, i = cand.min(1)
        up = m < best_t; best_t = torch.where(up, m, best_t); best_n = torch.where(up, torch.full_like(best_n, n), best_n); best_i = torch.where(up, i, best_i)
        t0 = 10.0 * (n + 1); score = t0 + ctg(x, y) / vmax; lim = torch.minimum(best_t, tmax)[:, None]
        low = t0 + 0.92 * (score - t0)                                   # the 8-connected grid overestimates by up to 8%: prune on an underestimate
        score = torch.where(alive & ~done & (low < lim), score, torch.full_like(score, math.inf))
        key = (((x / dedup).round().long() + 4096) * 8192 + (y / dedup).round().long() + 4096) * 32 + (H / 15.0).round().long() % 24; key = key * 3 + act % 3
        o = torch.argsort(score, 1); ks, inv = torch.sort(key.gather(1, o), dim=1, stable=True); first = torch.ones_like(ks, dtype=torch.bool); first[:, 1:] = ks[:, 1:] != ks[:, :-1]
        keep = torch.zeros_like(first).scatter(1, inv, first); so = torch.where(keep, score.gather(1, o), torch.full_like(score, math.inf))
        val, pos = torch.topk(so, B, 1, largest=False); idx = o.gather(1, pos); valid = torch.isfinite(val); steps.append(idx)
        la, lo, h, v = A.gather(1, idx), O.gather(1, idx), H.gather(1, idx), V.gather(1, idx)
        if not bool(valid.any()):
            break
    S = [q.cpu().numpy() for q in steps]; bt, bn, bi = best_t.cpu().numpy(), best_n.cpu().numpy(), best_i.cpu().numpy(); out = []
    for q in range(J):
        if bn[q] < 0 or bt[q] > jobs[q][2]:
            out.append(None); continue
        i = int(bi[q]); seq = [i % nA]; p = i // nA
        for n in range(int(bn[q]) - 1, -1, -1):
            i = int(S[n][q, p]); seq.append(i % nA); p = i // nA
        out.append((float(bt[q]), seq[::-1]))
    return out
