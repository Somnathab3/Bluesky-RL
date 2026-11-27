"""Fastest clean single-agent flight per seed-42 episode: beam search over the network's 63 candidates, flown in the
BlueSky-kinematics replica of ma_joint_plan.simulate against the intruders' recorded BlueSky tracks (exact: the
intruders fly scripted routes whatever the own aircraft does; sa_flight_search.py rec_intr jobs, --save-intr).

Every 10 s each beam state tries all 21 headings x 3 speeds; a branch is dropped as soon as it comes within
5 NM + --sep-margin of an intruder, within --area-margin of a restricted area (areas holding the spawn or goal are
skipped) or within --sector-margin of the sector edge. States are ranked by elapsed time + the
shortest-path cost-to-go (grid Dijkstra around the areas) flown at the fastest speed, deduplicated on a position / heading / speed grid, and the
best --beam are kept. The best arrivals are written as sa_flight_search.py jobs (the whole sequence as `prefix`).

    python scripts/sa_beam_exact.py --episodes 334 302 155 --out runs/slow34/beam_jobs.json
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

OFFS = np.arange(-150.0, 150.1, 15.0)
VT = (120.0, 150.0, 163.0)

# BlueSky's own motion (traffic.py update_airspeed, OpenAP), reproduced: true airspeed changes first, by axmax(TAS) per second; the 25 deg bank
# turn and the position then use the new speed. Against recorded flights: 0.0013 NM median error after 600 s.
TV = (121.964022692227, 152.403577124767, 165.584675021443)                                        # commanded true airspeeds of VT (m/s)
TV_OPEN = 111.811363083161                        # the slow target in the first 4 decisions of an aircraft spawned within 2 NM of an area (ma_env.py)
NM_DEG = math.radians(1.0) * 6371000.0 / 1852.0      # NM per degree in kwikqdrdist (60.0405, not 60)
TAS0 = 1.0160271                               # true / calibrated airspeed at spawn
TURN = 262.0087866298234                       # deg/s * m/s: degrees(g tan 25 deg)
AX = (-1.168219319168566e-13, 1.3551789065471061e-11, -1.4957300465369674e-09, 1.5763536989206782e-07, -3.1910010545994224e-05,
      -0.009710576591889864, 1.0767288048861685)  # axmax as a polynomial in TAS - 145


def axmax(v):
    u = v - 145.0; y = AX[0]
    for c_ in AX[1:]:
        y = y * u + c_
    return y



class Clear:
    """Signed clearance (NM, negative inside) of points to several polygons at once; outlines are uploaded once."""

    def __init__(self, polys, dev):
        self.n = len(polys); m = max(len(p) for p in polys); A = np.zeros((self.n, m, 2)); B = np.zeros((self.n, m, 2))
        for i, p in enumerate(polys):
            p = np.asarray(p, float); q = np.roll(p, -1, 0); A[i, : len(p)] = p; B[i, : len(p)] = q; A[i, len(p):] = p[0]; B[i, len(p):] = p[0]      # zero-length padding edges
        t = lambda x: torch.as_tensor(x, device=dev, dtype=torch.float32)
        self.ax, self.ay, self.bx, self.by = (t(A[..., 0]), t(A[..., 1]), t(B[..., 0]), t(B[..., 1]))
        self.dx, self.dy = self.bx - self.ax, self.by - self.ay; self.l2 = (self.dx ** 2 + self.dy ** 2).clamp_min(1e-12)

    def __call__(self, x, y):
        """(N,) points -> (N, n polygons)."""
        X, Y = x[:, None, None], y[:, None, None]
        u = (((X - self.ax) * self.dx + (Y - self.ay) * self.dy) / self.l2).clamp(0, 1)
        d = torch.hypot(X - self.ax - u * self.dx, Y - self.ay - u * self.dy).min(2).values
        cr = ((self.ay > Y) != (self.by > Y)) & (X < (self.bx - self.ax) * (Y - self.ay) / torch.where(self.dy == 0, torch.ones_like(self.dy), self.dy) + self.ax)
        return torch.where(cr.sum(2) % 2 == 1, -d, d)


def distance_field(g, keep, goal, clear, sec_clear, cell=0.25):
    """Shortest distance (NM) to the goal through the sector, around the kept areas inflated by `clear`: Dijkstra on
    an 8-connected grid (cell NM), inside the sector shrunk by sec_clear. Returns (field, x0, y0, cell); cells inside an area are infinite."""
    import shapely
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    x0, y0, x1, y1 = g.sector.bounds
    xs = np.arange(x0 - 2, x1 + 2, cell); ys = np.arange(y0 - 2, y1 + 2, cell); NX, NY = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij"); pts = shapely.points(X.ravel(), Y.ravel())
    blocked = ~shapely.covers(g.sector.buffer(-sec_clear), pts)
    for i in keep:
        blocked |= shapely.covers(g.obst[i].buffer(clear, quad_segs=4), pts)
    idx = np.arange(NX * NY).reshape(NX, NY); rows, cols, w = [], [], []
    for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a_ = idx[max(0, -di):NX - max(0, di), max(0, -dj):NY - max(0, dj)].ravel()
        ii, jj = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
        m = (ii + di < NX) & (jj + dj >= 0) & (jj + dj < NY)
        a_ = idx[m]; b_ = idx[ii[m] + di, jj[m] + dj]
        ok = ~blocked[a_] & ~blocked[b_]
        rows += [a_[ok], b_[ok]]; cols += [b_[ok], a_[ok]]; w += [np.full(ok.sum() * 2, cell * math.hypot(di, dj))]
    A = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(NX * NY,) * 2).tocsr()
    gi = int(round((goal[0] - xs[0]) / cell)); gj = int(round((goal[1] - ys[0]) / cell))
    from atc_agent.fastsim import GOAL_CAPTURE_NM
    disk = np.nonzero((np.hypot(X - goal[0], Y - goal[1]).ravel() <= GOAL_CAPTURE_NM) & ~blocked)[0]
    if len(disk) == 0:
        disk = np.array([idx[gi, gj]])
    D = dijkstra(A, directed=False, indices=disk, min_only=True)
    return D.reshape(NX, NY), xs[0], ys[0], cell


def search(s, I, grid, origin, cell, a, dev):
    from atc_agent.fastsim import GOAL_CAPTURE_NM, TAS_OVER_CAS, ACCEL, DECEL, _wrap180
    from atc_agent.dynamics import TURN_K
    from atc_agent.geometry import latlon_to_nm
    from planner_bench_ma import Geometry
    from ma_joint_plan import polys_nm, signed_clear
    f32 = torch.float32
    g = Geometry(s); c = g.c; cosc = math.cos(math.radians(c[0]))
    obst, sec = polys_nm(g)
    ag = s.agents[getattr(a, "agent", 0)]
    st = np.array(latlon_to_nm(c, *ag.start)); go = np.array(latlon_to_nm(c, *ag.goal))
    keep = [i for i in range(len(obst)) if i not in g.skip_for(st, go)]
    glat = torch.tensor(ag.goal[0] - c[0], device=dev); glon = torch.tensor(ag.goal[1] - c[1], device=dev)
    I = torch.as_tensor(I, device=dev, dtype=f32)                                    # (T, n, 2) at t = 1, 2, ... s
    Tmax = I.shape[0]
    offs = torch.as_tensor(OFFS, device=dev, dtype=f32); vt = torch.as_tensor(TV, device=dev, dtype=f32)
    nA = len(OFFS) * len(VT)
    vmax = TV[-1] / 1852.0                                            # NM/s at the fastest target
    D, ox, oy, cell = distance_field(g, keep, go, max(a.area_margin, a.field_clear), max(a.sector_margin, a.field_clear))
    D = np.where(np.isfinite(D), D, 1e4)
    G = torch.as_tensor(D, device=dev, dtype=f32); NX, NY = G.shape

    def ctg(x, y):
        fx = ((x - ox) / cell).clamp(0, NX - 1.001); fy = ((y - oy) / cell).clamp(0, NY - 1.001)
        i0 = fx.floor().long(); j0 = fy.floor().long(); u = fx - i0; v = fy - j0
        at = lambda i, j: G[i, j]
        return (1 - u) * (1 - v) * at(i0, j0) + u * (1 - v) * at(i0 + 1, j0) + (1 - u) * v * at(i0, j0 + 1) + u * v * at(i0 + 1, j0 + 1)

    def kwik(la1, lo1):
        dlat = glat - la1; dlon = (glon - lo1) * torch.cos(torch.deg2rad(c[0] + 0.5 * (la1 + glat)))
        return torch.rad2deg(torch.atan2(dlon, dlat)) % 360.0, NM_DEG * torch.hypot(dlat, dlon)

    lat = torch.tensor([ag.start[0] - c[0]], device=dev); lon = torch.tensor([ag.start[1] - c[1]], device=dev)
    hdg = torch.tensor([float(ag.heading)], device=dev); cas = torch.tensor([float(ag.speed) * TAS0], device=dev)
    nI = I.shape[1]                                                                   # per-intruder in-intrusion flags (events are per intruder)
    nev = torch.zeros(1, dtype=torch.long, device=dev); inc = torch.zeros(1, nI, dtype=torch.bool, device=dev)
    K = int(getattr(a, "max_events", 0)); iw = float(getattr(a, "intr_weight", 0.0))   # iw: cost of one second in intrusion, in seconds of flight
    isec = torch.zeros(1, device=dev)
    cl_area = Clear([obst[i] for i in keep], dev) if keep else None; cl_sec = Clear([sec], dev)
    steps = []                                                                       # per decision: (parent, action) of every kept state

    def trace(par_j, act_j):
        seq = [act_j]
        for pp, aa in reversed(steps):
            seq.append(int(aa[par_j])); par_j = int(pp[par_j])
        return seq[::-1]
    best = []                                                                        # (time, actions)
    t0 = 0
    for n in range(Tmax // 10):
        B = lat.shape[0]
        la = lat.repeat_interleave(nA); lo = lon.repeat_interleave(nA); h = hdg.repeat_interleave(nA); v = cas.repeat_interleave(nA)
        ne = nev.repeat_interleave(nA); ic = inc.repeat_interleave(nA, dim=0); se = isec.repeat_interleave(nA)
        act = torch.arange(nA, device=dev).repeat(B); par = torch.arange(B, device=dev).repeat_interleave(nA)
        gb, _ = kwik(la, lo)
        tgt_h = (gb + offs[act // len(VT)]) % 360.0; tgt_v = vt[act % len(VT)]
        if getattr(a, "open_slow", False) and n < 4:
            tgt_v = torch.where(act % len(VT) == 0, torch.full_like(tgt_v, TV_OPEN), tgt_v)
        alive = torch.ones_like(la, dtype=torch.bool) if n >= getattr(a, "no_slow_first", 0) else act % len(VT) > 0   # MA: the slow opening speed differs
        reach_t = torch.full_like(la, math.inf)
        for k in range(10):
            t = t0 + k + 1
            if t > Tmax:
                alive &= False; break
            fly = alive & ~torch.isfinite(reach_t)
            ax = axmax(v); v = torch.where(fly, v + torch.maximum(torch.minimum(tgt_v - v, ax), -ax), v)
            tas = v; ceil = TURN / tas.clamp_min(1.0)
            h = torch.where(fly, (h + torch.maximum(torch.minimum(_wrap180(tgt_h - h), ceil), -ceil)) % 360.0, h)
            r = torch.deg2rad(h)
            la2 = la + torch.rad2deg(tas * torch.cos(r) / 6371000.0)
            lo2 = lo + torch.rad2deg(tas * torch.sin(r) / (torch.cos(torch.deg2rad(c[0] + la2)) * 6371000.0))
            la = torch.where(fly, la2, la); lo = torch.where(fly, lo2, lo)
            x, y = la * 60.0, lo * 60.0 * cosc
            Ii = I[t - 1]; ok_i = ~torch.isnan(Ii[:, 0])
            if bool(ok_i.any()):
                cl = torch.cos(torch.deg2rad(c[0] + (x[:, None] + Ii[:, 0]) / 120.0)) / cosc   # kwikqdrdist: cosine at the mean latitude
                dd = torch.hypot(x[:, None] - Ii[:, 0], (y[:, None] - Ii[:, 1]) * cl) * (NM_DEG / 60.0)          # (B, n), NaN for absent intruders
                d = torch.where(ok_i, dd, torch.full_like(dd, math.inf)).min(1).values
                # conservative intrusion events: one starts when the distance drops below 5 NM + margin and ends only
                # once it is back above 5 NM + margin; a branch dies when it would exceed the episode's event budget K
                near = fly[:, None] & ok_i[None, :] & (dd < 5.0 + a.sep_margin)
                ne = ne + (near & ~ic).sum(1); ic = torch.where(fly[:, None], near, ic)
                alive &= ne <= K
                se = se + (near & (dd < 5.0)).sum(1).float()                          # the metric adds one second per intruder
            else:
                ic = torch.where(fly[:, None], torch.zeros_like(ic), ic)
            if cl_area is not None:
                alive &= ~fly | (cl_area(x, y) >= a.area_margin).all(1)
            alive &= ~fly | (-cl_sec(x, y)[:, 0] >= a.sector_margin)
            _, dg = kwik(la, lo)
            newly = fly & alive & (dg < GOAL_CAPTURE_NM)
            reach_t = torch.where(newly, torch.full_like(reach_t, float(t)), reach_t)
        t0 += 10
        done = alive & torch.isfinite(reach_t)
        for j in torch.nonzero(done).flatten()[: getattr(a, "arrivals", 200)].tolist():
            best.append((float(reach_t[j] + iw * se[j]), trace(int(par[j]), int(act[j]))))
        live = alive & ~done
        if a.verbose and n % 10 == 0:
            print(f"    t={t0}s kept {B} alive {int(alive.sum())} best ctg {float(ctg(la*60.0, lo*60.0*cosc)[live].min()) if bool(live.any()) else -1:.1f} NM", flush=True)
        if not bool(live.any()):
            break
        x, y = la * 60.0, lo * 60.0 * cosc
        score = t0 + iw * se + ctg(x, y) / vmax
        score = torch.where(live, score, torch.full_like(score, math.inf))
        if best and float(score.min()) >= min(b[0] for b in best) + getattr(a, "slack", 0.0):
            break                                                                    # no open state can still arrive earlier
        # dedup on a 0.5 NM x 15 deg x speed-target grid, keep the best state per cell
        cellk = ((x / a.dedup_nm).round().long() * 100003 + (y / a.dedup_nm).round().long()) * 1009 \
            + (h / 15.0).round().long() * 7 + (act % len(VT))
        cellk = cellk * 8 + ne.clamp_max(3) * 2 + ic.any(1).long()
        order = torch.argsort(score)
        ck = cellk[order]; first = torch.ones_like(ck, dtype=torch.bool)
        srt, inv = torch.sort(ck, stable=True)
        firsts = torch.ones_like(srt, dtype=torch.bool); firsts[1:] = srt[1:] != srt[:-1]
        keep_sorted_pos = torch.zeros_like(first); keep_sorted_pos[inv[firsts]] = True
        sel = order[keep_sorted_pos & torch.isfinite(score[order])][: a.beam]
        lat, lon, hdg, cas = la[sel], lo[sel], h[sel], v[sel]; nev, inc, isec = ne[sel], ic[sel], se[sel]
        steps.append((par[sel].cpu().numpy(), act[sel].cpu().numpy()))
    best.sort(key=lambda b: b[0])
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--intr", default="runs/sa_search42/intr.npz"); p.add_argument("--device", default="cuda")
    p.add_argument("--ref", default="results/official_sa_seed42_fast.csv")
    p.add_argument("--beam", type=int, default=4000); p.add_argument("--dedup-nm", type=float, default=0.5)
    p.add_argument("--sep-margin", type=float, default=0.3); p.add_argument("--area-margin", type=float, default=0.1)
    p.add_argument("--sector-margin", type=float, default=0.2); p.add_argument("--n", type=int, default=3); p.add_argument("--verbose", action="store_true")
    p.add_argument("--allow-intrusions", action="store_true",
                   help="allow as many intrusion events as the --ref flight of the episode had (intrusion time is free)")
    p.add_argument("--intr-weight", type=float, default=0.0, help="cost of one second inside 5 NM of an intruder, in flight seconds (0: seconds are free)")
    p.add_argument("--field-clears", type=float, nargs="+", default=[0.1, 1.0, 2.5],
                   help="clearance (NM) of the guiding distance field; narrow gaps in a tight field trap the beam, so each is tried")
    a = p.parse_args()
    import pandas as pd
    from atc_agent.evaluation import materialize
    sc = materialize(1000, 42, 10, 5)[0]; Z = np.load(a.intr); ref = pd.read_csv(a.ref).set_index("episode")
    out, t_start = [], time.time()
    for e in a.episodes:
        a.max_events = int(ref.loc[e].intrusion_events) if a.allow_intrusions else 0
        if a.allow_intrusions and (ref.loc[e].restricted_area_events > 0 or ref.loc[e].sector_exit_events > 0 or ref.loc[e].waypoint_reached < 1):
            print(f"episode {e}: skipped (area / sector event or no goal)", flush=True); continue
        best = []
        for fc in a.field_clears:
            a.field_clear = fc
            best += search(sc[e], Z[str(e)], None, None, None, a, a.device)
        best.sort(key=lambda b: b[0])
        picks, seen = [], set()
        for tm, seq in best:
            if int(tm) in seen:
                continue
            seen.add(int(tm)); picks.append(dict(ep=e, tag=f"beam{len(picks)}", prefix=seq, pred_time=tm))
            if len(picks) >= a.n:
                break
        out += picks
        print(f"episode {e}: ours {ref.loc[e].flight_time:.0f} s; beam " + (f"{picks[0]['pred_time']:.0f} s" if picks else "no clean arrival")
              + f"  [{time.time() - t_start:.0f}s]", flush=True)
        json.dump(out, open(a.out, "w"))
