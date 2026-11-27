"""Exact-route headroom and a planner benchmark for the multi-agent seed-42 set (GPU replica, no BlueSky).

bound: for every flight, the shortest route that stays out of every restricted area (an exact tangent graph on the
       areas, ignoring the turn radius and traffic) and the flight time it allows at the maximum speed. Compared
       with a BlueSky flights CSV this is the flight time that is left to win per flight (a lower bound: no clean
       flight can be faster).
bench: on chosen episodes, fly every aircraft with each planner in FastSimMA and report the scored metrics and
       the planning time per method.

    python scripts/planner_bench_ma.py bound --flights results/ma_seed42_student_ma_dft12d.csv --out runs/planner_bench/bound.csv
    python scripts/planner_bench_ma.py bench --bound runs/planner_bench/bound.csv --episodes 10 --out runs/planner_bench/bench.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from scipy.sparse.csgraph import dijkstra

from atc_agent.fastsim import ACCEL, GOAL_CAPTURE_NM, TAS_OVER_CAS
from atc_agent.geometry import latlon_to_nm

V0, VMAX = 150.0, 163.0                     # CAS m/s: spawn and maximum
CAPT = GOAL_CAPTURE_NM - 0.02               # aim just inside the capture disk
EPS = 0.02                                  # graph nodes sit this far outside the clearance boundary


def min_time_s(length_nm, v0=V0, vmax=VMAX):
    """Shortest time to fly length_nm from v0 with BlueSky's acceleration limit, at the maximum speed after that."""
    v0, vmax = v0 * TAS_OVER_CAS, vmax * TAS_OVER_CAS; L = length_nm * 1852.0
    ta = (vmax - v0) / ACCEL; la = (v0 + vmax) / 2 * ta
    if L <= la:
        return float((-v0 + np.sqrt(v0 * v0 + 2 * ACCEL * L)) / ACCEL)
    return float(ta + (L - la) / vmax)


class Geometry:
    """One episode's areas and sector in the local NM frame (x north, y east, as FastSim)."""

    def __init__(self, s):
        self.c = np.asarray(s.center, float)
        def poly(vs):
            p = np.array([latlon_to_nm(self.c, la, lo) for la, lo in vs]); return Polygon(p)
        self.obst = [poly(o.vertices) for o in s.obstacles]
        self.sector = poly(s.sector)
        self._free = {}

    def free(self, c, skip, c_sec=0.0):
        key = (round(c, 3), skip, round(c_sec, 3))
        if key not in self._free:
            keep = [o.buffer(c, quad_segs=4) for i, o in enumerate(self.obst) if i not in skip]
            sec = self.sector.buffer(-c_sec) if c_sec > 0 else self.sector
            fr = sec.difference(shapely.union_all(keep)) if keep else sec
            nodes = [np.asarray(o.buffer(c + EPS, quad_segs=4).exterior.coords)[:-1] for i, o in enumerate(self.obst) if i not in skip]
            nodes = np.concatenate(nodes) if nodes else np.zeros((0, 2))
            nodes = nodes[shapely.covers(fr, shapely.points(nodes))]            # corners that fall in another area are useless
            shapely.prepare(fr)
            n = len(nodes); D = np.full((n, n), np.inf)
            if n > 1:
                i, j = np.triu_indices(n, 1)
                segs = shapely.linestrings(np.stack([nodes[i], nodes[j]], 1))
                ok = shapely.covers(fr, segs); L = np.hypot(*(nodes[i] - nodes[j]).T)
                D[i[ok], j[ok]] = L[ok]; D[j[ok], i[ok]] = L[ok]
            self._free[key] = (fr, nodes, D)
        return self._free[key]

    def skip_for(self, start, goal):
        """Areas that hold the spawn point or the goal: the aircraft is inside them whatever it does."""
        ps, pg = shapely.points(start), shapely.points(goal)
        return frozenset(i for i, o in enumerate(self.obst) if o.covers(ps) or o.covers(pg))

    def route(self, start, goal, c=0.0, c_sec=0.0):
        """Shortest polyline from start into the capture disk through the free space at clearance c.
        Returns (length_nm, (k, 2) waypoints) or (inf, None)."""
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        skip = self.skip_for(start, goal)
        # a spawn inside the clearance band: shrink the band for this flight only (it can still leave the area clean)
        clr = min([o.exterior.distance(shapely.points(start)) for i, o in enumerate(self.obst) if i not in skip] or [np.inf])
        c = min(c, max(0.0, clr - 0.05))
        fr, nodes, D = self.free(c, skip, c_sec)
        n = len(nodes)
        def seg_ok(a_pts, b):                        # a_pts (m, 2) -> b, truncated by CAPT before b when b is the goal
            return shapely.covers(fr, shapely.linestrings(np.stack([a_pts, np.broadcast_to(b, a_pts.shape)], 1)))
        # start -> nodes, nodes -> goal (to the disk edge), start -> goal
        def toward_goal(a_pts):
            d = np.hypot(*(goal - a_pts).T); f = np.clip(1 - CAPT / np.maximum(d, 1e-9), 0, 1)
            end = a_pts + (goal - a_pts) * f[:, None]
            ok = shapely.covers(fr, shapely.linestrings(np.stack([a_pts, end], 1))) | (d <= CAPT)
            return ok, np.maximum(d - CAPT, 0.0)
        okd, Ld = toward_goal(start[None])
        if okd[0]:
            return float(Ld[0]), np.array([start, start + (goal - start) * (1 - CAPT / max(np.hypot(*(goal - start)), 1e-9))])
        if n == 0:
            return np.inf, None
        ss = shapely.covers(fr, shapely.linestrings(np.stack([np.broadcast_to(start, nodes.shape), nodes], 1)))
        Ls = np.where(ss, np.hypot(*(nodes - start).T), np.inf)
        og, Lg = toward_goal(nodes); Lg = np.where(og, Lg, np.inf)
        if not np.isfinite(Ls).any() or not np.isfinite(Lg).any():
            return np.inf, None
        # graph: 0 = start, 1..n = nodes, n+1 = goal
        G = np.full((n + 2, n + 2), np.inf); G[1:n + 1, 1:n + 1] = D; G[0, 1:n + 1] = Ls; G[1:n + 1, n + 1] = Lg
        Gs = np.where(np.isfinite(G), G, 0.0)
        dist, pred = dijkstra(Gs, directed=True, indices=0, return_predecessors=True)
        if not np.isfinite(dist[n + 1]):
            return np.inf, None
        path = []; k = n + 1
        while k != 0:
            path.append(k); k = pred[k]
        pts = [start]
        for k in reversed(path):
            if k == n + 1:
                last = pts[-1]; dd = np.hypot(*(goal - last)); pts.append(last + (goal - last) * max(0.0, 1 - CAPT / max(dd, 1e-9)))
            else:
                pts.append(nodes[k - 1])
        return float(dist[n + 1]), np.array(pts)


def do_bound(a):
    import pandas as pd
    if a.env == "sa":
        from atc_agent.evaluation import materialize
        sc, _ = materialize(1000, 42, 10, 5)
    else:
        from evaluate_ma import materialize_ma
        sc = materialize_ma(1000, 42)
    d = pd.read_csv(a.flights); d["k"] = d.agent_id.str[4:].astype(int) - 1
    d["clean"] = (d.waypoint_reached > 0.5) & (d.intrusion_events == 0) & (d.restricted_area_events == 0) & (d.sector_exit_events == 0)
    rows = []; t0 = time.time()
    for e in range(1000):
        g = Geometry(sc[e])
        for k, ag in enumerate(sc[e].agents):
            st = np.array(latlon_to_nm(g.c, *ag.start)); go = np.array(latlon_to_nm(g.c, *ag.goal))
            L, _ = g.route(st, go, 0.0)
            straight = max(0.0, float(np.hypot(*(go - st))) - CAPT)
            rows.append(dict(episode=e, k=k, straight_nm=straight, route_nm=L, t_min=min_time_s(L) if np.isfinite(L) else np.inf,
                             t_straight=min_time_s(straight)))
        if e % 100 == 99:
            print(f"{e + 1} episodes, {time.time() - t0:.0f}s", flush=True)
    b = pd.DataFrame(rows).merge(d[["episode", "k", "flight_time", "clean"]], on=["episode", "k"])
    b["gap"] = b.flight_time - b.t_min
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); b.to_csv(a.out, index=False)
    c = b[b.clean & np.isfinite(b.t_min)]
    print(f"{len(b)} flights in {time.time() - t0:.0f}s; clean with a route: {len(c)}")
    print(f"mean flight time {b.flight_time.mean():.1f} s (all) / {c.flight_time.mean():.1f} s (clean); "
          f"lower bound on the clean ones {c.t_min.mean():.1f} s; straight-line time {c.t_straight.mean():.1f} s")
    print(f"route longer than the straight line in {(c.route_nm > c.straight_nm + 0.05).mean() * 100:.1f}% of clean flights")
    print(f"gap to the bound: median {c.gap.median():.1f} s, p90 {c.gap.quantile(0.9):.1f} s, max {c.gap.max():.1f} s, "
          f"{(c.gap < -1).sum()} flights faster than the bound (should be ~0)")
    q = c.groupby("episode").gap.sum().sort_values(ascending=False)
    print("episodes with the most flight time to win:", ", ".join(f"{e} ({v:.0f} s)" for e, v in q.head(12).items()))


# ----------------------------------------------------------------------------------------------- planners
OFFS = np.arange(-150.0, 150.1, 15.0)       # the student's 21 heading offsets


def to_action(off, sp, snap):
    off = float(np.clip(off, -150, 150))
    if snap:
        off = float(OFFS[np.argmin(np.abs(OFFS - off))]); sp = float(np.round(sp))
    return float(np.sign(off) * (abs(off) / 150.0) ** 0.5), float(np.clip(sp, -1, 1))


class Pursuit:
    """Look-ahead follower of a polyline: aim at the point L NM further along the route than the aircraft's projection."""

    def __init__(self, pts, L=3.0):
        self.p = np.asarray(pts, float); self.L = L
        seg = np.diff(self.p, axis=0); self.len = np.hypot(*seg.T); self.cum = np.concatenate([[0], np.cumsum(self.len)]); self.s = 0.0

    def point_at(self, s):
        s = float(np.clip(s, 0, self.cum[-1])); i = min(int(np.searchsorted(self.cum, s, side="right")) - 1, len(self.len) - 1)
        f = (s - self.cum[i]) / max(self.len[i], 1e-9); return self.p[i] + f * (self.p[i + 1] - self.p[i])

    def target(self, x, y):
        q = np.array([x, y]); best = (np.inf, self.s)
        for i in range(len(self.len)):                       # projection, never moving backwards along the route
            a, b = self.p[i], self.p[i + 1]; d = b - a; t = np.clip(np.dot(q - a, d) / max(np.dot(d, d), 1e-12), 0, 1)
            s = self.cum[i] + t * self.len[i]
            if s + 1e-6 < self.s - 0.5:
                continue
            dd = np.hypot(*(a + t * d - q))
            if dd < best[0]:
                best = (dd, s)
        self.s = max(self.s, best[1]); return self.point_at(self.s + self.L)


def heading_off(tx, ty, x, y, gb):
    want = np.degrees(np.arctan2(ty - y, tx - x))           # x north, y east
    return ((want - gb + 180) % 360) - 180


class GraphCtg:
    """Exact cost-to-go (NM) to an aircraft's capture disk at clearance c, evaluated on the GPU for batches of points:
    min over route nodes visible from the point of |p - node| + dist(node), or the direct distance when the goal is
    visible. Visibility is a segment test against every edge of the inflated areas and of the sector."""

    def __init__(self, geo, start, goal, c, dev):
        import torch
        self.t = torch; self.dev = dev
        skip = geo.skip_for(start, goal); fr, nodes, D = geo.free(c, skip)
        n = len(nodes); goal = np.asarray(goal, float)
        d_goal = np.hypot(*(goal - nodes).T) if n else np.zeros(0)
        end = nodes + (goal - nodes) * np.clip(1 - CAPT / np.maximum(d_goal, 1e-9), 0, 1)[:, None] if n else nodes
        og = shapely.covers(fr, shapely.linestrings(np.stack([nodes, end], 1))) if n else np.zeros(0, bool)
        G = np.zeros((n + 1, n + 1)); G[:n, :n] = np.where(np.isfinite(D), D, 0); G[:n, n] = np.where(og, np.maximum(d_goal - CAPT, 0), 0)
        G[n, :n] = G[:n, n]
        dist = dijkstra(G, directed=False, indices=n)[:n] if n else np.zeros(0)
        keep = np.isfinite(dist)
        self.nodes = torch.tensor(nodes[keep], dtype=torch.float32, device=dev); self.dn = torch.tensor(dist[keep], dtype=torch.float32, device=dev)
        edges = []
        for i, o in enumerate(geo.obst):
            if i in skip:
                continue
            b = np.asarray(o.buffer(c, quad_segs=4).exterior.coords); edges.append(np.concatenate([b[:-1], b[1:]], 1))
        s = np.asarray(geo.sector.exterior.coords); edges.append(np.concatenate([s[:-1], s[1:]], 1))
        self.E = torch.tensor(np.concatenate(edges), dtype=torch.float32, device=dev)
        self.goal = torch.tensor(goal, dtype=torch.float32, device=dev)

    def _blocked(self, P, T):
        """P (M, 2), T (K, 2) -> (M, K) True when segment P->T crosses an edge."""
        t = self.t; A, B = self.E[:, :2], self.E[:, 2:]
        def cross(o, a, b):
            return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])
        p = P[:, None, None, :]; q = T[None, :, None, :]; a = A[None, None]; b = B[None, None]
        d1 = cross(p, q, a); d2 = cross(p, q, b); d3 = cross(a, b, p); d4 = cross(a, b, q)
        return ((d1 * d2 < 0) & (d3 * d4 < 0)).any(-1)

    def __call__(self, P):
        t = self.t; dg = (self.goal - P).norm(dim=1)
        end = P + (self.goal - P) * (1 - CAPT / dg.clamp_min(1e-6)).clamp(0, 1)[:, None]
        direct = ~self._blocked_pairs(P, end)
        out = t.where(direct, (dg - CAPT).clamp_min(0), t.full_like(dg, 1e3))
        if len(self.nodes):
            vis = ~self._blocked(P, self.nodes)
            via = t.where(vis, (P[:, None] - self.nodes[None]).norm(dim=2) + self.dn[None], t.full((len(P), len(self.nodes)), 1e3, device=self.dev)).min(1).values
            out = t.minimum(out, via)
        return out

    def _blocked_pairs(self, P, Q):
        t = self.t; A, B = self.E[:, :2], self.E[:, 2:]
        def cross(o, a, b):
            return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])
        p = P[:, None]; q = Q[:, None]; a = A[None]; b = B[None]
        return ((cross(p, q, a) * cross(p, q, b) < 0) & (cross(a, b, p) * cross(a, b, q) < 0)).any(-1)


class MPPI:
    """Sampling MPC on the GPU for all aircraft of one episode: K sampled heading-offset sequences (and one speed
    setting each) over H decisions, rolled out with FastSim's turn and speed limits, scored by the exact graph
    cost-to-go at the end, area / sector / traffic penalties along the way, and a bonus for arriving early."""

    def __init__(self, geo, starts, goals, dev, c=0.5, c_pen=0.3, K=1024, H=15, sigma=35.0, lam=0.5, sub=2):
        import torch
        self.t = torch; self.dev = dev; self.K, self.H, self.sigma, self.lam, self.sub = K, H, sigma, lam, sub
        self.ctg = [GraphCtg(geo, s, g, c, dev) for s, g in zip(starts, goals)]
        self.pen = [GraphCtg(geo, s, g, c_pen, dev) for s, g in zip(starts, goals)]   # its edges = the penalty band
        self.goals = torch.tensor(np.asarray(goals), dtype=torch.float32, device=dev)
        self.mean = torch.zeros(len(goals), H, device=dev); self.spd = torch.ones(len(goals), device=dev)
        self.geo = geo
        polys = []
        for o in geo.obst:
            b = np.asarray(o.buffer(c_pen, quad_segs=4).exterior.coords)[:-1]; polys.append(torch.tensor(b, dtype=torch.float32, device=dev))
        self.polys = polys; self.skip = [geo.skip_for(s, g) for s, g in zip(starts, goals)]
        self.sector = torch.tensor(np.asarray(geo.sector.exterior.coords)[:-1], dtype=torch.float32, device=dev)

    def _inside(self, P, V):
        """Even-odd point-in-polygon. P (..., 2), V (n, 2) -> (...)"""
        x, y = P[..., 0:1], P[..., 1:2]; xi, yi = V[:, 0], V[:, 1]; xj, yj = V.roll(1, 0)[:, 0], V.roll(1, 0)[:, 1]
        c = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        return (c.sum(-1) % 2) == 1

    def plan(self, j, x, y, hdg, cas, gb_fn, others):
        """Aircraft j at (x, y, hdg deg, cas m/s); others: (m, 4) x, y, hdg, tas of the live traffic (straight-line
        forecast). Returns (offset deg, speed setting) for this decision."""
        from atc_agent.fastsim import TURN_K
        t = self.t; K, H = self.K, self.H
        noise = t.randn(K, H, device=self.dev) * self.sigma; noise[0] = 0
        seq = (self.mean[j][None] + noise).clamp(-150, 150)
        sp = t.randint(-1, 2, (K,), device=self.dev).float(); sp[0] = self.spd[j]
        tgt_cas = t.where(sp >= 0, 150 + sp * 13, 150 + sp * 30)
        X = t.full((K,), float(x), device=self.dev); Y = t.full((K,), float(y), device=self.dev)
        Hd = t.full((K,), float(hdg), device=self.dev); C = t.full((K,), float(cas), device=self.dev)
        cost = t.zeros(K, device=self.dev); done = t.zeros(K, dtype=t.bool, device=self.dev); g = self.goals[j]
        ox = t.as_tensor(others, dtype=t.float32, device=self.dev) if len(others) else None
        dt = float(self.sub); steps = int(10 // self.sub); tt = 0.0
        for h in range(H):
            gbr = t.rad2deg(t.atan2(g[1] - Y, g[0] - X))
            tgt = (gbr + seq[:, h]) % 360
            for _ in range(steps):
                tas = C * TAS_OVER_CAS
                ceil = TURN_K / tas.clamp_min(1.0) / 10.0 * dt
                dh = ((tgt - Hd + 180) % 360) - 180
                Hd = (Hd + dh.clamp(-1, 1) * t.minimum(dh.abs(), ceil)) % 360
                C = C + (tgt_cas - C).clamp(-1.077 * dt, 1.087 * dt)
                v = tas * dt / 1852.0 * (~done).float()
                X = X + v * t.cos(t.deg2rad(Hd)); Y = Y + v * t.sin(t.deg2rad(Hd)); tt += dt
                P = t.stack([X, Y], 1)
                bad = t.zeros(K, dtype=t.bool, device=self.dev)
                for i, V in enumerate(self.polys):
                    if i not in self.skip[j]:
                        bad |= self._inside(P, V)
                bad |= ~self._inside(P, self.sector)
                cost += 200.0 * (bad & ~done).float() * dt
                if ox is not None:
                    q = ox[:, :2][None] + (tt * ox[:, 3] / 1852.0)[None, :, None] * t.stack([t.cos(t.deg2rad(ox[:, 2])), t.sin(t.deg2rad(ox[:, 2]))], 1)[None]
                    dd = (P[:, None] - q).norm(dim=2).min(1).values
                    cost += ((200.0 * (dd < 5.3).float() + 2.0 * (7.0 - dd).clamp(0, 2)) * (~done).float()) * dt
                arr = ~done & ((P - g).norm(dim=1) < CAPT)
                cost -= arr.float() * (H * 10 - tt) * VMAX * TAS_OVER_CAS / 1852.0
                done |= arr
        P = t.stack([X, Y], 1)
        cost += t.where(done, t.zeros_like(cost), self.ctg[j](P))
        w = t.softmax(-(cost - cost.min()) / self.lam, 0)
        new = (w[:, None] * seq).sum(0)
        self.mean[j] = t.cat([new[1:], new[-1:]]); self.spd[j] = sp[int(cost.argmin())]
        best = int(cost.argmin())
        return float(seq[best, 0]), float(sp[best])


class RouteMPPI:
    """MPPI around the exact route, batched over the aircraft of an episode on the GPU. Each rollout steers toward
    the look-ahead point of its own aircraft's tangent-graph route plus a sampled residual per decision, so the
    zero-residual sample is the pure route follower and the others are the deviations that traffic or a corner
    needs. Score: exact graph cost-to-go at the horizon end, minus an early-arrival bonus, plus area / sector /
    traffic penalties (other aircraft forecast straight ahead) and a small cost per degree of residual."""

    def __init__(self, geo, starts, goals, routes, dev, c=0.5, c_pen=0.2, K=512, H=12, sigma=25.0, lam=1.0, sub=2, L=3.0,
                 sep=5.3, w_res=0.002, coop=False):
        import torch
        self.coop = coop; self.prev = None
        t = self.t = torch; self.dev = dev; self.K, self.H, self.sigma, self.lam, self.sub, self.L = K, H, sigma, lam, sub, L
        self.sep, self.w_res = sep, w_res; A = self.A = len(goals)
        self.ctg = [GraphCtg(geo, s, g, c, dev) for s, g in zip(starts, goals)]
        self.goals = t.tensor(np.asarray(goals), dtype=t.float32, device=dev)
        W = max(len(r) for r in routes); R = np.zeros((A, W, 2))
        for k, r in enumerate(routes):
            R[k, :len(r)] = r; R[k, len(r):] = r[-1]
        self.R = t.tensor(R, dtype=t.float32, device=dev); seg = self.R[:, 1:] - self.R[:, :-1]
        self.seg = seg; self.slen = seg.norm(dim=2); self.cum = t.cat([t.zeros(A, 1, device=dev), self.slen.cumsum(1)], 1)
        V = [np.asarray(o.buffer(c_pen, quad_segs=4).exterior.coords)[:-1] for o in geo.obst]
        nv = max(len(v) for v in V); P = np.zeros((len(V), nv, 2))
        for i, v in enumerate(V):
            P[i, :len(v)] = v; P[i, len(v):] = v[-1]
        self.polys = t.tensor(P, dtype=t.float32, device=dev)
        skip = np.zeros((A, len(V)), bool)
        for k, (s, g) in enumerate(zip(starts, goals)):
            for i in geo.skip_for(s, g):
                skip[k, i] = True
        self.skip = t.tensor(skip, device=dev)
        self.sector = t.tensor(np.asarray(geo.sector.exterior.coords)[:-1], dtype=t.float32, device=dev)
        self.mean = t.zeros(A, H, device=dev)

    def _inside(self, P, V):
        """P (..., 2), V (n, 2) -> (...) even-odd test (repeated closing vertices add zero-length edges)."""
        x, y = P[..., 0:1], P[..., 1:2]; xi, yi = V[:, 0], V[:, 1]; Vj = V.roll(1, 0); xj, yj = Vj[:, 0], Vj[:, 1]
        c = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        return (c.sum(-1) % 2) == 1

    def pursuit_hdg(self, P):
        """P (A, K, 2) -> heading (deg) toward the point L NM along each aircraft's route past its projection."""
        t = self.t; a = self.R[:, None, :-1]; d = self.seg[:, None]; q = P[:, :, None]
        u = (((q - a) * d).sum(-1) / (d * d).sum(-1).clamp_min(1e-9)).clamp(0, 1)
        dist = (a + u[..., None] * d - q).norm(dim=-1)
        j = dist.argmin(2, keepdim=True); s = self.cum[:, None, :-1].expand_as(u).gather(2, j) + u.gather(2, j) * self.slen[:, None].expand_as(u).gather(2, j)
        s = (s[..., 0] + self.L).clamp(max=self.cum[:, -1:])
        i = (t.searchsorted(self.cum.contiguous(), s.contiguous(), right=True) - 1).clamp(0, self.seg.shape[1] - 1)
        f = (s - self.cum.gather(1, i)) / self.slen.gather(1, i).clamp_min(1e-9)
        pt = self.R.gather(1, i[..., None].expand(-1, -1, 2)) + f[..., None] * self.seg.gather(1, i[..., None].expand(-1, -1, 2))
        v = pt - P
        return t.rad2deg(t.atan2(v[..., 1], v[..., 0]))

    def plan(self, X, Y, HD, CAS, alive):
        """All aircraft at once. Arrays (A,). Returns target heading (deg) and speed setting per aircraft."""
        from atc_agent.fastsim import TURN_K
        t = self.t; A, K, H = self.A, self.K, self.H; dev = self.dev
        f = lambda v: t.as_tensor(np.asarray(v), dtype=t.float32, device=dev)
        x0, y0, h0, c0, al = f(X), f(Y), f(HD), f(CAS), t.as_tensor(np.asarray(alive), device=dev)
        noise = t.randn(A, K, H, device=dev) * self.sigma; noise[:, 0] = 0; noise[:, 1] = -self.mean   # sample 1 = pure route
        seq = (self.mean[:, None] + noise).clamp(-120, 120)
        sp = t.where(t.rand(A, K, device=dev) < 0.8, t.ones(A, K, device=dev), t.randint(-1, 1, (A, K), device=dev).float())
        sp[:, :2] = 1.0
        tgt_cas = t.where(sp >= 0, 150 + sp * 13, 150 + sp * 30)
        Xs, Ys, Hs, Cs = (v[:, None].expand(A, K).clone() for v in (x0, y0, h0, c0))
        cost = (seq.abs().sum(2) * self.w_res); done = ~al[:, None].expand(A, K).clone()
        # straight-line forecast of every aircraft (the others' view of it)
        th0 = t.deg2rad(h0); v0 = c0 * TAS_OVER_CAS / 1852.0
        dt = float(self.sub); steps = int(10 // self.sub); tt = 0.0; eye = t.eye(A, dtype=t.bool, device=dev)
        live_other = (al[None, :] & ~eye)                                                     # (A, A)
        T = H * steps
        straight = t.stack([x0[:, None] + (t.arange(1, T + 1, device=dev) * dt)[None] * (v0 * t.cos(th0))[:, None],
                            y0[:, None] + (t.arange(1, T + 1, device=dev) * dt)[None] * (v0 * t.sin(th0))[:, None]], 2)   # (A, T, 2)
        if self.coop and self.prev is not None:          # the others' own plans from the last decision, one decision on
            pv = self.prev[:, steps:]; last = pv[:, -1:]; step_v = (pv[:, -1:] - pv[:, -2:-1])
            ext = last + step_v * t.arange(1, steps + 1, device=dev)[None, :, None]
            fc = t.cat([pv, ext], 1)
        else:
            fc = straight
        traj = t.zeros(A, K, T, 2, device=dev); n = 0
        for h in range(H):
            P = t.stack([Xs, Ys], 2)
            tgt = (self.pursuit_hdg(P) + seq[:, :, h]) % 360
            for _ in range(steps):
                tas = Cs * TAS_OVER_CAS
                ceil = TURN_K / tas.clamp_min(1.0) / 10.0 * dt
                dh = ((tgt - Hs + 180) % 360) - 180
                Hs = (Hs + t.sign(dh) * t.minimum(dh.abs(), ceil)) % 360
                Cs = Cs + (tgt_cas - Cs).clamp(-1.077 * dt, 1.087 * dt)
                v = tas * dt / 1852.0 * (~done).float()
                Xs = Xs + v * t.cos(t.deg2rad(Hs)); Ys = Ys + v * t.sin(t.deg2rad(Hs)); tt += dt
                P = t.stack([Xs, Ys], 2)
                ins = t.stack([self._inside(P, self.polys[i]) for i in range(len(self.polys))], -1)     # (A, K, n)
                bad = (ins & ~self.skip[:, None]).any(-1) | ~self._inside(P, self.sector)
                live = (~done).float()
                cost += 300.0 * bad.float() * live * dt
                q = fc[:, n]; traj[:, :, n] = t.where(done[..., None], t.full_like(P, 1e3), P); n += 1
                dd = (P[:, :, None] - q[None, None]).norm(dim=-1)                                   # (A, K, A)
                dd = t.where(live_other[:, None], dd, t.full_like(dd, 1e3)).min(-1).values
                cost += (300.0 * (dd < self.sep).float() + 0.3 * (6.5 - dd).clamp(0, 1.2)) * live * dt
                arr = ~done & ((P - self.goals[:, None]).norm(dim=-1) < CAPT)
                cost -= arr.float() * (H * 10 - tt) * VMAX * TAS_OVER_CAS / 1852.0
                done |= arr
        P = t.stack([Xs, Ys], 2)
        for k in range(A):
            cost[k] += t.where(done[k], t.zeros(K, device=dev), self.ctg[k](P[k]))
        w = t.softmax(-(cost - cost.min(1, keepdim=True).values) / self.lam, 1)
        new = (w[..., None] * seq).sum(1)
        best = cost.argmin(1)
        self.mean = t.cat([new[:, 1:], new[:, -1:]], 1)
        self.prev = traj[t.arange(A), best]
        P0 = t.stack([x0, y0], 1)[:, None]
        hdg0 = self.pursuit_hdg(P0)[:, 0]
        res = seq[t.arange(A), best, 0]; spd = sp[t.arange(A), best]
        return ((hdg0 + res) % 360).cpu().numpy(), spd.cpu().numpy()


def do_bench(a):
    import pandas as pd, torch
    from atc_agent.config import RewardConfig
    from atc_agent.fastsim_ma import FastSimMA
    from atc_agent.pathfield import ma_cache_for
    from atc_agent.student import StudentPolicy
    from evaluate_ma import materialize_ma
    from ma_route_search import Field
    sc = materialize_ma(1000, 42); b = pd.read_csv(a.bound)
    c = b[b.clean & np.isfinite(b.t_min)]
    eps = [int(e) for e in a.ep_list] if a.ep_list else [int(e) for e in c.groupby("episode").gap.sum().sort_values(ascending=False).index[:a.episodes]]
    pol = StudentPolicy(a.model, device="cuda"); cache = torch.load(ma_cache_for(pol.obs_cfg))
    methods = ["student", "grid_c0.5", "graph_c0.3", "graph_c0.5", "graph_c1.0", "graph_c0.5_cont", "route_mppi", "route_mppi_snap", "route_mppi_coop", "route_mppi_coop_snap"]
    if a.free_mppi:
        methods.append("mppi")
    out = {"episodes": eps, "per_episode": []}; tot = {m: 0.0 for m in methods}
    for e in eps:
        s = sc[e]; geo = Geometry(s); A = len(s.agents)
        starts = [np.array(latlon_to_nm(geo.c, *ag.start)) for ag in s.agents]; goals = [np.array(latlon_to_nm(geo.c, *ag.goal)) for ag in s.agents]
        plan_t = {m: 0.0 for m in methods}; ctl = {}
        t0 = time.time(); hz = None
        from atc_agent.geometry import HazardField, Polygon2D
        cc = np.asarray(s.center, float)
        hz = HazardField(cc, [Polygon2D.from_latlon(cc, o.vertices) for o in s.obstacles], Polygon2D.from_latlon(cc, s.sector), 5.0)
        ctl["grid_c0.5"] = [Field(hz, st, go, 0.5) for st, go in zip(starts, goals)]; plan_t["grid_c0.5"] += time.time() - t0
        for m, cl in (("graph_c0.3", 0.3), ("graph_c0.5", 0.5), ("graph_c1.0", 1.0), ("graph_c0.5_cont", 0.5)):
            t0 = time.time(); ctl[m] = [Pursuit(geo.route(st, go, cl)[1] if np.isfinite(geo.route(st, go, cl)[0]) else np.array([st, go]), a.lookahead)
                                        for st, go in zip(starts, goals)]; plan_t[m] += time.time() - t0
        if "mppi" in methods:
            torch.cuda.synchronize(); t0 = time.time(); ctl["mppi"] = MPPI(geo, starts, goals, "cuda", K=a.K, H=a.H); torch.cuda.synchronize(); plan_t["mppi"] += time.time() - t0
        for m in ("route_mppi", "route_mppi_snap", "route_mppi_coop", "route_mppi_coop_snap"):
            torch.cuda.synchronize(); t0 = time.time()
            ctl[m] = RouteMPPI(geo, starts, goals, [q.p for q in ctl["graph_c0.5"]], "cuda", K=a.K, H=a.H, L=a.lookahead, coop="coop" in m)
            torch.cuda.synchronize(); plan_t[m] += time.time() - t0
        G = len(methods)
        sim = FastSimMA(G, device="cuda", obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg, reward_cfg=RewardConfig())
        sim.attach_path_field(cache); sim.set_scenarios([s] * G); sim.reset_groups(list(range(G)))
        sim._ctx = sim.compute_context(); sim.reset_reward_state(torch.arange(sim.N, device=sim.dev))
        while not bool(sim.group_done.all()):
            obs = sim.observe()
            t0 = time.time()
            with torch.no_grad():
                act = pol.model.to_competition_action(pol.model.logits(obs).argmax(1), pol.action_cfg)
            torch.cuda.synchronize(); plan_t["student"] += time.time() - t0
            gb, _ = sim._goal_bearing_dist()
            X, Y, GB, HD, CAS, AL = (v.cpu().numpy() for v in (sim.x, sim.y, gb, sim.hdg, sim.cas, sim.alive))
            for gi, m in enumerate(methods[1:], start=1):
                t0 = time.time()
                if m.startswith("route_mppi"):
                    sl = slice(gi * A, gi * A + A)
                    th, spd = ctl[m].plan(X[sl], Y[sl], HD[sl], CAS[sl], AL[sl]); torch.cuda.synchronize()
                    for k in range(A):
                        off = ((th[k] - GB[gi * A + k] + 180) % 360) - 180
                        ah, asp = to_action(off, spd[k], m.endswith("snap")); act[gi * A + k, 0] = ah; act[gi * A + k, 1] = asp
                    plan_t[m] += time.time() - t0
                    continue
                for k in range(A):
                    i = gi * A + k
                    if not AL[i]:
                        continue
                    if m.startswith("grid"):
                        tx, ty = ctl[m][k].lookahead(X[i], Y[i], a.lookahead); off, sp, snap = heading_off(tx, ty, X[i], Y[i], GB[i]), 1.0, True
                    elif m.startswith("graph"):
                        tx, ty = ctl[m][k].target(X[i], Y[i]); off, sp, snap = heading_off(tx, ty, X[i], Y[i], GB[i]), 1.0, not m.endswith("cont")
                    else:
                        oth = np.array([[X[gi * A + q], Y[gi * A + q], HD[gi * A + q], CAS[gi * A + q] * TAS_OVER_CAS] for q in range(A) if q != k and AL[gi * A + q]])
                        off, sp = ctl[m].plan(k, X[i], Y[i], HD[i], CAS[i], None, oth); snap = False
                    ah, asp = to_action(off, sp, snap); act[i, 0] = ah; act[i, 1] = asp
                if m == "mppi":
                    torch.cuda.synchronize()
                plan_t[m] += time.time() - t0
            sim.step(act)
        row = {"episode": e}
        for gi, m in enumerate(methods):
            r = sim.group_metrics(gi)
            cl = [bool(x["reached"]) and x["intrusion_events"] == 0 and x["restricted_area_events"] == 0 and x["sector_exit_events"] == 0 for x in r]
            row[m] = dict(clean=int(sum(cl)), reached=int(sum(x["reached"] for x in r)), ra=int(sum(x["restricted_area_events"] for x in r)),
                          intr=int(sum(x["intrusion_events"] for x in r)), sector=int(sum(x["sector_exit_events"] for x in r)),
                          flight_time=float(np.mean([x["flight_time"] for x in r])), plan_s=round(plan_t[m], 2))
            tot[m] += plan_t[m]
        bb = b[b.episode == e]; row["bound_s"] = float(bb.t_min.mean()); row["bluesky_student_s"] = float(bb.flight_time.mean())
        out["per_episode"].append(row); del sim; torch.cuda.empty_cache()
        print(f"episode {e}: bound {row['bound_s']:.0f}s | " + " | ".join(f"{m} {row[m]['clean']}/10 clean ra{row[m]['ra']} in{row[m]['intr']} "
              f"{row[m]['flight_time']:.0f}s ({row[m]['plan_s']:.1f}s)" for m in methods), flush=True)
    summ = {}
    for m in methods:
        rs = [r[m] for r in out["per_episode"]]
        summ[m] = dict(clean=sum(r["clean"] for r in rs), ra=sum(r["ra"] for r in rs), intr=sum(r["intr"] for r in rs), sector=sum(r["sector"] for r in rs),
                       reached=sum(r["reached"] for r in rs), flight_time=float(np.mean([r["flight_time"] for r in rs])), plan_s_total=round(tot[m], 1))
    summ["bound_s"] = float(np.mean([r["bound_s"] for r in out["per_episode"]]))
    out["summary"] = summ
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bound"); b.add_argument("--flights", required=True); b.add_argument("--env", default="ma", choices=["ma", "sa"]); b.add_argument("--out", required=True)
    n = sub.add_parser("bench"); n.add_argument("--bound", required=True); n.add_argument("--episodes", type=int, default=10)
    n.add_argument("--ep-list", nargs="*", default=None); n.add_argument("--model", default="models/reference/student_ma_base.pt")
    n.add_argument("--lookahead", type=float, default=3.0); n.add_argument("--K", type=int, default=512); n.add_argument("--H", type=int, default=12)
    n.add_argument("--free-mppi", action="store_true"); n.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "bound":
        do_bound(a)
    else:
        do_bench(a)
