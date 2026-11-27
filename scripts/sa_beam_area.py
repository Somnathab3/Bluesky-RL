"""Variant of sa_beam_exact.py for flights that cannot avoid a restricted area: areas may be entered, at most --area-events times,
and seconds inside are charged --area-weight times. One-off search for episodes 269 and 391.

Fastest clean single-agent flight per seed-42 episode: beam search over the network's 63 candidates, flown in the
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



def distance_field(g, keep, goal, clear, sec_clear, cell=0.25, soft=0.0, walls=(), wall_clear=0.0):
    """Shortest distance (NM) to the goal through the sector, around the kept areas inflated by `clear`: Dijkstra on
    an 8-connected grid (cell NM), inside the sector shrunk by sec_clear. Returns (field, x0, y0, cell); cells inside an area are infinite."""
    import shapely
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    x0, y0, x1, y1 = g.sector.bounds
    xs = np.arange(x0 - 2, x1 + 2, cell); ys = np.arange(y0 - 2, y1 + 2, cell); NX, NY = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij"); pts = shapely.points(X.ravel(), Y.ravel())
    blocked = ~shapely.covers(g.sector.buffer(-sec_clear), pts)
    for i in walls:                                # areas this plan may not enter
        blocked |= shapely.covers(g.obst[i].buffer(wall_clear, quad_segs=4), pts)
    ins = np.zeros(len(pts), bool)
    for i in keep:
        ins |= shapely.covers(g.obst[i], pts)
    idx = np.arange(NX * NY).reshape(NX, NY); rows, cols, w = [], [], []
    for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a_ = idx[max(0, -di):NX - max(0, di), max(0, -dj):NY - max(0, dj)].ravel()
        ii, jj = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
        m = (ii + di < NX) & (jj + dj >= 0) & (jj + dj < NY)
        a_ = idx[m]; b_ = idx[ii[m] + di, jj[m] + dj]
        ok = ~blocked[a_] & ~blocked[b_]
        rows += [a_[ok], b_[ok]]; cols += [b_[ok], a_[ok]]; ww = cell * math.hypot(di, dj) * (1 + soft * 0.5 * (ins[a_[ok]].astype(float) + ins[b_[ok]])); w += [np.concatenate([ww, ww])]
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
    import shapely
    allowed = getattr(a, "allowed", None); walls = [] if allowed is None else [i for i in range(len(obst)) if i not in allowed]
    keep = list(range(len(obst))); in0 = [bool(g.obst[i].covers(shapely.points(st))) for i in keep]
    glat = torch.tensor(ag.goal[0] - c[0], device=dev); glon = torch.tensor(ag.goal[1] - c[1], device=dev)
    I = torch.as_tensor(I, device=dev, dtype=f32)                                    # (T, n, 2) at t = 1, 2, ... s
    Tmax = I.shape[0]
    offs = torch.as_tensor(OFFS, device=dev, dtype=f32); vt = torch.as_tensor(TV, device=dev, dtype=f32)
    nA = len(OFFS) * len(VT)
    vmax = TV[-1] / 1852.0                                            # NM/s at the fastest target
    D, ox, oy, cell = distance_field(g, keep, go, max(a.area_margin, a.field_clear), max(a.sector_margin, a.field_clear), soft=a.area_weight, walls=walls, wall_clear=getattr(a, "wall_clear", 0.0), cell=getattr(a, "cell", 0.25))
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
    K = int(getattr(a, "max_events", 0))
    asec = torch.zeros(1, device=dev); ain = torch.tensor([in0], device=dev); aev = ain.sum(1)
    st0 = getattr(a, "start", None)                                                    # re-plan from a true BlueSky state
    if st0 is not None:
        lat[0], lon[0], hdg[0], cas[0] = st0["lat"] - c[0], st0["lon"] - c[1], st0["hdg"], st0["cas"]
        asec[0] = st0["asec"]; aev[0] = st0["aev"]; ain[0] = torch.tensor(st0["ain"], device=dev)
    n0 = st0["n"] if st0 is not None else 0
    steps = []                                                                       # per decision: (parent, action) of every kept state

    def trace(par_j, act_j):
        seq = [act_j]
        for pp, aa in reversed(steps):
            seq.append(int(aa[par_j])); par_j = int(pp[par_j])
        return seq[::-1]
    best = []                                                                        # (time, actions)
    t0 = 10 * n0
    for n in range(n0, Tmax // 10):
        B = lat.shape[0]
        la = lat.repeat_interleave(nA); lo = lon.repeat_interleave(nA); h = hdg.repeat_interleave(nA); v = cas.repeat_interleave(nA)
        ne = nev.repeat_interleave(nA); ic = inc.repeat_interleave(nA, dim=0); sa = asec.repeat_interleave(nA); ai = ain.repeat_interleave(nA, dim=0); ae = aev.repeat_interleave(nA)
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
            else:
                ic = torch.where(fly[:, None], torch.zeros_like(ic), ic)
            inn = torch.stack([signed_clear(x, y, obst[i]) < a.area_margin for i in keep], 1)
            alive &= ~fly | ~inn[:, walls].any(1) if walls else alive
            ae = ae + (fly[:, None] & inn & ~ai).sum(1); ai = torch.where(fly[:, None], inn, ai); sa = sa + (fly & inn.any(1)).float(); alive &= ae <= a.area_events
            alive &= ~fly | (-signed_clear(x, y, sec) >= a.sector_margin)
            _, dg = kwik(la, lo)
            newly = fly & alive & (dg < GOAL_CAPTURE_NM)
            reach_t = torch.where(newly, torch.full_like(reach_t, float(t)), reach_t)
        t0 += 10
        done = alive & torch.isfinite(reach_t)
        for j in torch.nonzero(done).flatten()[:200].tolist():
            best.append((float(reach_t[j] + a.area_weight * sa[j]), float(reach_t[j]), float(sa[j]), trace(int(par[j]), int(act[j]))))
        live = alive & ~done
        if a.verbose and n % 10 == 0:
            print(f"    t={t0}s kept {B} alive {int(alive.sum())} best ctg {float(ctg(la*60.0, lo*60.0*cosc)[live].min()) if bool(live.any()) else -1:.1f} NM", flush=True)
        if not bool(live.any()):
            break
        x, y = la * 60.0, lo * 60.0 * cosc
        score = t0 + a.area_weight * sa + ctg(x, y) / vmax
        score = torch.where(live, score, torch.full_like(score, math.inf))
        if best and float(score.min()) >= min(b[0] for b in best):
            break                                                                    # no open state can still arrive earlier
        # dedup on a 0.5 NM x 15 deg x speed-target grid, keep the best state per cell
        cellk = ((x / a.dedup_nm).round().long() * 100003 + (y / a.dedup_nm).round().long()) * 1009 \
            + (h / 15.0).round().long() * 7 + (act % len(VT))
        cellk = cellk * 8 + ne.clamp_max(1) * 4 + ae.clamp_max(3)
        order = torch.argsort(score)
        ck = cellk[order]; first = torch.ones_like(ck, dtype=torch.bool)
        srt, inv = torch.sort(ck, stable=True)
        firsts = torch.ones_like(srt, dtype=torch.bool); firsts[1:] = srt[1:] != srt[:-1]
        keep_sorted_pos = torch.zeros_like(first); keep_sorted_pos[inv[firsts]] = True
        sel = order[keep_sorted_pos & torch.isfinite(score[order])][: a.beam]
        lat, lon, hdg, cas = la[sel], lo[sel], h[sel], v[sel]; nev, inc = ne[sel], ic[sel]; asec, ain, aev = sa[sel], ai[sel], ae[sel]
        steps.append((par[sel].cpu().numpy(), act[sel].cpu().numpy()))
    best.sort(key=lambda b: b[0])
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--device", default="cuda"); p.add_argument("--beam", type=int, default=3000)
    p.add_argument("--verbose", action="store_true"); p.add_argument("--sep-margin", type=float, default=0.3); p.add_argument("--sector-margin", type=float, default=0.05)
    p.add_argument("--jobs", nargs="+", default=["269:2", "391:1"], help="episode:area events allowed"); a = p.parse_args()
    from atc_agent.evaluation import materialize
    sc = materialize(1000, 42, 10, 5)[0]; Z = np.load("runs/sa_sec/intr_long.npz"); out = []
    a.max_events = 0
    for jb in a.jobs:
        e, a.area_events = map(int, jb.split(":"))
        I = Z[str(e)]; I = np.concatenate([I, np.full((max(0, 3000 - len(I)),) + I.shape[1:], np.nan, I.dtype)]); L = []
        for a.area_weight in (5.0, 10.0, 20.0, 40.0):
            for a.dedup_nm in (0.35, 0.5):
                for a.area_margin in (0.06, 0.12, 0.2):
                    a.field_clear = 0.0; t_ = time.time(); q = search(sc[e], I, None, None, None, a, a.device); L += q
                    print(f"  ep {e} weight {a.area_weight}: {len(q)} arrivals, best {min(((b[2], b[1]) for b in q), default=None)}  [{time.time() - t_:.0f}s]", flush=True)
        L.sort(key=lambda b: (b[2], b[1])); seen = set()
        print("episode", e, len(L), "arrivals; intruder track", len(Z[str(e)]), "s; best (area s, time):", [(b[2], b[1]) for b in L[:5]], flush=True)
        for b in L:
            k = tuple(b[3][::4])
            if k in seen: continue
            seen.add(k); out.append(dict(ep=e, tag="area", prefix=b[3], pred_time=b[1], pred_area=b[2]))
            if len(seen) >= 60: break
    json.dump(out, open(a.out, "w"))
