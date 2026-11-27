"""Deterministic joint planning of seed-42 multi-agent episodes: candidate plans simulated on the GPU, one plan per
aircraft chosen by an exact integer program (CP-SAT), then flown on BlueSky by ma_flight_search.py ("plans" jobs).

A plan is a closed-loop controller with no network in it: pursue the exact shortest route around the restricted areas
(Geometry.route at clearance c, planned from the spawn point, look-ahead L, snapped to the 21 heading candidates) at
the fastest speed, with at most one manoeuvre window: a parallel offset of `d` NM from the route for decisions
[s, s + m) (the look-ahead point shifted sideways, then rejoining the route), or the slow / nominal speed for decisions [s, s + m) (a delay). Every
candidate of every aircraft is flown alone in a BlueSky-kinematics replica (1 s steps: bank-limited turn, the
autothrottle limits, BlueSky's lat/lon Euler step, the kwik bearing and capture test). Aircraft only interact
through separation, so a set of plans, one per aircraft, flies exactly the simulated trajectories together.

Selection, per episode: binary x[k, a] = aircraft k flies candidate a; sum_a x[k, a] = 1; x[i, a] + x[j, b] <= 1 for
every pair of candidates that come within 5 NM + margin of each other (the widest of --sep-margins that is
feasible) while both are airborne (the separation
disjunction of the MILP conflict-resolution formulations, here over pre-simulated manoeuvres, so it is exact for the
replica); minimise sum of 1e5 * restricted-area events + flight time. Candidates must keep --area-margin NM from
every area (flights whose start or goal lies inside an area may enter it, counted as events) and stay in the sector.

    python scripts/ma_joint_plan.py --episodes 0-27 --out runs/ma_search42/milp_pilot.json
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch

OFFS = np.arange(-150.0, 150.1, 15.0)
VT = (120.0, 150.0, 163.0)


def manoeuvres(base, window_end, window_step):
    """One base route plan and its single-window variants: a parallel offset or a slower speed for decisions [s, s+m)."""
    out = [dict(base)]
    starts = list(range(0, min(window_end, 60), window_step)) + list(range(60, window_end, 2 * window_step))
    for s in starts:
        for m in (3, 6, 10, 16, 25):
            for d in (-10, -7, -5, -3.5, -2, -1, 1, 2, 3.5, 5, 7, 10):
                out.append(dict(base, lat=[s, m, d]))
        if s >= 4:
            for m in (2, 3, 5, 8, 12, 20):
                for si in (0, 1):
                    out.append(dict(base, spd=[s, m, si]))
    return out


def candidates(args):
    """Plan specs of one aircraft: every base route (clearance x look-ahead) with its manoeuvres."""
    return [sp for c in args.clearances for L in args.lookaheads
            for sp in manoeuvres(dict(route_c=c, route_L=L), args.window_end, args.window_step)]


def polys_nm(g):
    import shapely
    obst = [np.asarray(o.exterior.coords)[:-1] for o in g.obst]
    return obst, np.asarray(g.sector.exterior.coords)[:-1]


def signed_clear(px, py, V):
    """Signed distance (NM) of points (B,) to polygon V (n, 2): negative inside."""
    a = V; b = np.roll(V, -1, 0)
    a = torch.as_tensor(a, device=px.device, dtype=px.dtype); b = torch.as_tensor(b, device=px.device, dtype=px.dtype)
    dx, dy = (b - a)[:, 0], (b - a)[:, 1]
    t = (((px[:, None] - a[:, 0]) * dx + (py[:, None] - a[:, 1]) * dy) / (dx * dx + dy * dy).clamp_min(1e-12)).clamp(0, 1)
    d = torch.hypot(px[:, None] - (a[:, 0] + t * dx), py[:, None] - (a[:, 1] + t * dy)).min(1).values
    cond = ((a[:, 1] > py[:, None]) != (b[:, 1] > py[:, None]))
    xint = a[:, 0] + (py[:, None] - a[:, 1]) * (b[:, 0] - a[:, 0]) / torch.where((b[:, 1] - a[:, 1]).abs() < 1e-12, torch.full_like(dy, 1e-12), b[:, 1] - a[:, 1])
    inside = (cond & (px[:, None] < xint)).sum(1) % 2 == 1
    return torch.where(inside, -d, d)


def simulate(s, specs, owner, dev, dt_store=2, state=None):
    """Fly every (aircraft owner[b], plan specs[b]) alone. Returns per-candidate flight time (inf if not reached),
    restricted events, min area clearance (excluding skipped areas), min sector clearance, and the stored track.
    state: {k: (lat, lon, hdg, cas)} flies from those states instead of the spawn (routes planned from there; times
    are then the time left)."""
    from atc_agent.fastsim import GOAL_CAPTURE_NM, TAS_OVER_CAS, ACCEL, DECEL, _wrap180
    from atc_agent.dynamics import TURN_K
    from atc_agent.geometry import latlon_to_nm
    from planner_bench_ma import Geometry
    f64 = torch.float32                      # float32 on the GPU: lat/lon are kept relative to the sector centre
    g = Geometry(s); c = g.c; cosc = math.cos(math.radians(c[0]))
    obst, sec = polys_nm(g)
    B = len(specs)
    S0 = {k: tuple(state[k]) if state is not None else (*s.agents[k].start, s.agents[k].heading, s.agents[k].speed) for k in set(owner)}
    lat = torch.tensor([S0[k][0] - c[0] for k in owner], dtype=f64, device=dev)
    lon = torch.tensor([S0[k][1] - c[1] for k in owner], dtype=f64, device=dev)
    glat = torch.tensor([s.agents[k].goal[0] - c[0] for k in owner], dtype=f64, device=dev)
    glon = torch.tensor([s.agents[k].goal[1] - c[1] for k in owner], dtype=f64, device=dev)

    def kwik_qdr_dist(la1, lo1, la2, lo2):   # atc_agent.fastsim.kwik_qdr_dist on centre-relative lat/lon
        dlat = la2 - la1; dlon = (lo2 - lo1) * torch.cos(torch.deg2rad(c[0] + 0.5 * (la1 + la2)))
        return torch.rad2deg(torch.atan2(dlon, dlat)) % 360.0, 60.0 * torch.hypot(dlat, dlon)
    hdg = torch.tensor([S0[k][2] for k in owner], dtype=f64, device=dev)
    cas = torch.tensor([S0[k][3] for k in owner], dtype=f64, device=dev)
    # routes: one per (aircraft, clearance), padded polylines
    routes = {}
    for k in sorted(set(owner)):
        st = np.array(latlon_to_nm(c, *S0[k][:2]), float); go = np.array(latlon_to_nm(c, *s.agents[k].goal), float)
        for cl in sorted({sp["route_c"] for sp in specs}):
            _, r = g.route(st, go, float(cl))
            routes[k, cl] = np.vstack([r if r is not None else np.array([st, go]), go[None]])
    W = max(len(v) for v in routes.values())
    P = torch.zeros(B, W, 2, dtype=f64, device=dev); nseg = torch.zeros(B, dtype=torch.long, device=dev)
    for b, (k, sp) in enumerate(zip(owner, specs)):
        r = routes[k, sp["route_c"]]; P[b, :len(r)] = torch.as_tensor(r, dtype=f64); P[b, len(r):] = torch.as_tensor(r[-1], dtype=f64)
        nseg[b] = len(r) - 1
    seg = P[:, 1:] - P[:, :-1]; slen = torch.hypot(seg[..., 0], seg[..., 1])
    cum = torch.cat([torch.zeros(B, 1, dtype=f64, device=dev), torch.cumsum(slen, 1)], 1)
    total = cum.gather(1, nseg[:, None])[:, 0]
    jj = torch.arange(W, device=dev)[None]
    cum = torch.where(jj <= nseg[:, None], cum, total[:, None] + 1e-3 * (jj - nseg[:, None]).to(f64))   # sorted padding
    segok = torch.arange(W - 1, device=dev)[None] < nseg[:, None]
    L = torch.tensor([sp["route_L"] for sp in specs], dtype=f64, device=dev)
    ps = torch.zeros(B, dtype=f64, device=dev)
    lat_w = torch.tensor([sp.get("lat", [-1, 0, 0]) for sp in specs], dtype=f64, device=dev)
    spd_w = torch.tensor([sp.get("spd", [-1, 0, 2]) for sp in specs], dtype=f64, device=dev)
    offs_t = torch.as_tensor(OFFS, dtype=f64, device=dev); vt_t = torch.as_tensor(VT, dtype=f64, device=dev)
    # areas the aircraft is inside whatever it does (start or goal in them): may be entered
    skip = torch.zeros(B, len(obst), dtype=torch.bool, device=dev)
    for b, k in enumerate(owner):
        st = np.array(latlon_to_nm(c, *S0[k][:2])); go = np.array(latlon_to_nm(c, *s.agents[k].goal))
        for i in g.skip_for(st, go):
            skip[b, i] = True
    reached = torch.zeros(B, dtype=torch.bool, device=dev); t_reach = torch.full((B,), math.inf, device=dev)
    in_obs = torch.zeros(B, len(obst), dtype=torch.bool, device=dev); ev = torch.zeros(B, device=dev)
    min_area = torch.full((B,), math.inf, device=dev); min_sec = torch.full((B,), math.inf, device=dev)
    T = 3000; track = torch.full((B, T // dt_store + 1, 2), float("nan"), device=dev)

    def xy(la, lo):
        return la * 60.0, lo * 60.0 * cosc

    def metrics(t):                          # the track only; areas and sector are checked on it after the flight
        if t % dt_store == 0:
            x, y = xy(lat, lon); act = ~reached
            track[:, t // dt_store, 0] = torch.where(act, x.float(), torch.nan); track[:, t // dt_store, 1] = torch.where(act, y.float(), torch.nan)

    metrics(0)
    t = 0
    for n in range(T // 10):
        if bool(reached.all()):
            break
        x, y = xy(lat, lon)
        gb, _ = kwik_qdr_dist(lat, lon, glat, glon)
        # pursuit target (planner_bench_ma.Pursuit.target, vectorised)
        a = P[:, :-1]; d = seg
        tt = (((x[:, None] - a[..., 0]) * d[..., 0] + (y[:, None] - a[..., 1]) * d[..., 1]) / (d * d).sum(-1).clamp_min(1e-12)).clamp(0, 1)
        sv = cum[:, :-1] + tt * slen
        dd = torch.hypot(a[..., 0] + tt * d[..., 0] - x[:, None], a[..., 1] + tt * d[..., 1] - y[:, None])
        dd = torch.where(segok & ~(sv + 1e-6 < ps[:, None] - 0.5), dd, torch.full_like(dd, math.inf))
        bi = dd.argmin(1); has = torch.isfinite(dd.min(1).values)
        ps = torch.where(has, torch.maximum(ps, sv.gather(1, bi[:, None])[:, 0]), ps)
        q = torch.minimum(torch.clamp(ps + L, min=0.0), total)
        i = (torch.searchsorted(cum, q[:, None], right=True)[:, 0] - 1).clamp(min=0)
        i = torch.minimum(i, nseg - 1)
        ci = cum.gather(1, i[:, None])[:, 0]; li = slen.gather(1, i[:, None])[:, 0]
        fr = (q - ci) / li.clamp_min(1e-9)
        p0 = P.gather(1, i[:, None, None].expand(-1, 1, 2))[:, 0]; p1 = P.gather(1, (i + 1)[:, None, None].expand(-1, 1, 2))[:, 0]
        tx = p0[:, 0] + fr * (p1[:, 0] - p0[:, 0]); ty = p0[:, 1] + fr * (p1[:, 1] - p0[:, 1])
        inlat = (n >= lat_w[:, 0]) & (n < lat_w[:, 0] + lat_w[:, 1])
        dsh = torch.where(inlat, lat_w[:, 2], torch.zeros_like(x)) / li.clamp_min(1e-9)   # parallel offset of the route
        tx = tx - dsh * (p1[:, 1] - p0[:, 1]); ty = ty + dsh * (p1[:, 0] - p0[:, 0])
        want = torch.rad2deg(torch.atan2(ty - y, tx - x))
        off = ((want - gb + 180.0) % 360.0) - 180.0
        oi = (offs_t[None] - off.clamp(-150, 150)[:, None]).abs().argmin(1)
        inspd = (n >= spd_w[:, 0]) & (n < spd_w[:, 0] + spd_w[:, 1])
        si = torch.where(inspd, spd_w[:, 2], torch.full_like(off, 2.0)).long()
        tgt_h = (gb + offs_t[oi]) % 360.0; tgt_v = vt_t[si]
        for _ in range(10):
            act = ~reached
            tas = cas * TAS_OVER_CAS; ceil = TURN_K / tas.clamp_min(1.0) / 10.0
            hdg = torch.where(act, (hdg + torch.clamp(_wrap180(tgt_h - hdg), -ceil, ceil)) % 360.0, hdg)
            cas = torch.where(act, cas + torch.clamp(tgt_v - cas, -DECEL, ACCEL), cas)
            h = torch.deg2rad(hdg)
            lat2 = lat + torch.rad2deg(tas * torch.cos(h) / 6371000.0)
            lon2 = lon + torch.rad2deg(tas * torch.sin(h) / (torch.cos(torch.deg2rad(c[0] + lat2)) * 6371000.0))
            lat = torch.where(act, lat2, lat); lon = torch.where(act, lon2, lon)
            t += 1
            metrics(t)
            _, dg = kwik_qdr_dist(lat, lon, glat, glon)
            newly = act & (dg < GOAL_CAPTURE_NM)
            t_reach = torch.where(newly, torch.full_like(t_reach, float(t)), t_reach); reached |= newly
    # areas and sector on the stored track (dt_store s apart: at 0.085 NM/s a margin of 0.1 NM covers the gaps)
    Tn = t // dt_store + 1; tk = track[:, :Tn]; valid = ~torch.isnan(tk[..., 0])
    px, py = tk[..., 0].nan_to_num(0).reshape(-1), tk[..., 1].nan_to_num(0).reshape(-1)
    for i, V in enumerate(obst):
        d = torch.cat([signed_clear(px[q:q + 500_000], py[q:q + 500_000], V) for q in range(0, len(px), 500_000)]).view(B, Tn)
        d = torch.where(valid, d, torch.full_like(d, math.inf)); ins = d < 0
        ev += (ins[:, 1:] & ~ins[:, :-1]).sum(1).float() + ins[:, 0].float()
        min_area = torch.where(skip[:, i], min_area, torch.minimum(min_area, d.min(1).values))
    ds = -torch.cat([signed_clear(px[q:q + 500_000], py[q:q + 500_000], sec) for q in range(0, len(px), 500_000)]).view(B, Tn)
    min_sec = torch.where(valid, ds, torch.full_like(ds, math.inf)).min(1).values
    return dict(time=t_reach.cpu().numpy(), events=ev.cpu().numpy(), min_area=min_area.cpu().numpy(),
                min_sec=min_sec.cpu().numpy(), track=track)


def plan_episode(e, s, a, dev, ref_ev, top=None, spread=None):
    if not a.greedy:                         # the greedy + pair-search mode needs no solver
        from ortools.sat.python import cp_model
    A = len(s.agents); T0 = time.time()
    tick = (lambda w: print(f"    {w}: {time.time() - T0:.1f}s", flush=True)) if os.environ.get("PLAN_PROFILE") else (lambda w: None)
    # stage 1: every base route (clearance x look-ahead) of every aircraft; the --n-bases best that are clean
    bases = [dict(route_c=c, route_L=L) for c in a.clearances for L in a.lookaheads]
    R0 = simulate(s, bases * A, [k for k in range(A) for _ in bases], dev)
    specs, owner, spans = [], [], {}
    for k in range(A):
        q = slice(k * len(bases), (k + 1) * len(bases))
        tm, ev = R0["time"][q], R0["events"][q]
        ok = np.isfinite(tm) & (R0["min_sec"][q] >= a.sector_margin) & ((R0["min_area"][q] >= a.area_margin) | (ref_ev[k] > 0)) & (ev <= ref_ev[k])
        order = [i for i in np.lexsort((tm, ev)) if ok[i]][: a.n_bases] or list(np.lexsort((tm, ev))[: a.n_bases])
        lo = len(specs)
        for i in order:                      # stage 2: the manoeuvres around the chosen bases
            C = manoeuvres(bases[i], a.window_end, a.window_step); specs += C; owner += [k] * len(C)
        spans[k] = (lo, len(specs))
    tick("bases"); R = simulate(s, specs, owner, dev); tick(f"simulate {len(specs)}")
    keep, pool = {}, {}
    for k in range(A):
        lo, hi = spans[k]
        tm, ev, ma, ms = R["time"][lo:hi], R["events"][lo:hi], R["min_area"][lo:hi], R["min_sec"][lo:hi]
        ok = np.isfinite(tm) & (ms >= a.sector_margin) & ((ma >= a.area_margin) | (ref_ev[k] > 0)) & (ev <= ref_ev[k])
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            return None, f"aircraft {k}: no feasible candidate"
        order = idx[np.lexsort((tm[idx], ev[idx]))]
        sub = R["track"][lo:hi][torch.as_tensor(order, device=dev), ::25].nan_to_num(0).cpu().numpy().round(2)
        uniq, seen = [], set()
        for n_, i in enumerate(order):       # drop identical tracks (windows that start after the flight ends)
            key = (int(tm[i]), int(ev[i]), sub[n_].tobytes())
            if key not in seen:
                seen.add(key); uniq.append(lo + i)
        # the fastest --top, plus --spread spaced evenly over the rest, so manoeuvres that resolve early conflicts stay in
        top, spread = top or a.top, spread or a.spread
        rest = uniq[top:]
        sel = uniq[:top] + [rest[q] for q in np.unique(np.linspace(0, len(rest) - 1, min(spread, len(rest))).astype(int))] if rest else uniq
        keep[k] = sel; pool[k] = uniq[: a.pool]
    def pair_dmin(tr, keep):                 # closest approach of every candidate pair of every aircraft pair
        D = {}
        for i in range(A):
            for j in range(i + 1, A):
                Ti, Tj = tr[keep[i]], tr[keep[j]]                               # (Ki, T, 2), (Kj, T, 2)
                dmin = torch.full((len(keep[i]), len(keep[j])), math.inf, device=dev)
                ch = max(1, int(2e7 // (len(keep[i]) * len(keep[j]))))
                for t0 in range(0, Ti.shape[1], ch):
                    a_ = Ti[:, t0:t0 + ch]; b_ = Tj[:, t0:t0 + ch]
                    d = torch.cdist(a_.permute(1, 0, 2).nan_to_num(1e6), b_.permute(1, 0, 2).nan_to_num(-1e6))   # (t, Ki, Kj)
                    dmin = torch.minimum(dmin, d.min(0).values)
                D[i, j] = dmin
        return D

    def solve(keep, D, margin, soft=False):
        """CP-SAT over the kept candidates. soft: a pair of aircraft may conflict at a cost of 1e7 (repair rounds)."""
        cost = {(k, i): int(1e5 * R["events"][keep[k][i]] + R["time"][keep[k][i]]) for k in keep for i in range(len(keep[k]))}
        model = cp_model.CpModel(); X = {key: model.NewBoolVar(f"x{key[0]}_{key[1]}") for key in cost}
        for k in keep:
            model.AddExactlyOne([X[k, i] for i in range(len(keep[k]))])
        Y = {}; n_conf = 0
        for (i, j), dmin in D.items():
            badm = (dmin < 5.0 + margin).cpu().numpy(); nb = int(badm.sum()); n_conf += nb
            if nb == 0:
                continue
            if soft:
                Y[i, j] = model.NewBoolVar(f"y{i}_{j}")
            # x[i,u] + sum of the plans of j it conflicts with <= 1 (+ y): one row per plan of i (exactly-one holds on j)
            for u in np.nonzero(badm.any(1))[0]:
                vs = [X[j, int(v)] for v in np.nonzero(badm[u])[0]]
                model.Add(X[i, int(u)] + sum(vs) <= 1 + (Y[i, j] if soft else 0))
        model.Minimize(sum(cost[key] * X[key] for key in X) + sum(10_000_000 * y for y in Y.values()))
        sol = cp_model.CpSolver(); sol.parameters.max_time_in_seconds = a.time_limit; sol.parameters.num_workers = a.threads
        st = sol.Solve(model)
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None, n_conf, st
        pick = {k: next(i for i in range(len(keep[k])) if sol.Value(X[k, i])) for k in keep}
        return pick, n_conf, st

    tick("prune"); D = pair_dmin(R["track"], keep); tick("pair matrices")
    found = []                               # one plan set per separation margin that has a solution
    for margin in ([] if a.greedy else a.sep_margins):
        pick, n_conf, st = solve(keep, D, margin)
        if pick is not None:
            found.append((margin, {k: keep[k][pick[k]] for k in keep}, st))
        tick(f"cp-sat margin {margin}")
    if found or a.greedy:
        pass
    else:
        # repair (conflict-based): the cheapest plan set with the fewest conflicting aircraft pairs, then the
        # aircraft of those pairs also get two-window plans (their chosen window plus a speed or offset window)
        for rnd in range(a.repair_rounds):
            pick, n_conf, st = solve(keep, D, margin, soft=True)
            if pick is None:
                break
            conf = {k for (i, j), dmin in D.items() if float(dmin[pick[i], pick[j]]) < 5.0 + margin for k in (i, j)}
            new, own = [], []
            for k in sorted(conf):
                sp = specs[keep[k][pick[k]]]
                base = {kk: sp[kk] for kk in ("route_c", "route_L")}
                for v in manoeuvres(base, a.window_end, a.window_step):
                    if "lat" in sp and "spd" in v:
                        new.append(dict(v, lat=sp["lat"])); own.append(k)
                    elif "spd" in sp and "lat" in v:
                        new.append(dict(v, spd=sp["spd"])); own.append(k)
                    elif "lat" not in sp and "spd" not in sp and len(v) > 2:
                        new.append(v); own.append(k)
            if not new:
                break
            Rn = simulate(s, new, own, dev); lo = len(specs); specs += new
            for key in ("time", "events", "min_area", "min_sec"):
                R[key] = np.concatenate([R[key], Rn[key]])
            R["track"] = torch.cat([R["track"], Rn["track"]])
            for k in sorted(conf):
                ids = [lo + n_ for n_, o in enumerate(own) if o == k]
                tm, ev, ma, ms = R["time"][ids], R["events"][ids], R["min_area"][ids], R["min_sec"][ids]
                ok = np.isfinite(tm) & (ms >= a.sector_margin) & ((ma >= a.area_margin) | (ref_ev[k] > 0)) & (ev <= ref_ev[k])
                good = [ids[n_] for n_ in np.nonzero(ok)[0][np.argsort(tm[ok], kind="stable")]]
                keep[k] = keep[k] + good[:: max(1, len(good) // 600)]
            D = pair_dmin(R["track"], keep)
            pick, n_conf, st = solve(keep, D, margin)
            if pick is not None:
                found.append((margin, {k: keep[k][pick[k]] for k in keep}, st)); break
        if not found:
            return None, f"no conflict-free combination ({n_conf} conflicting pairs at margin {margin}, after repair)"
    def lns(cur, margin):
        """Large-neighbourhood search over the full candidate pools: for every pair of aircraft, with the other eight
        fixed, the exact best pair of plans (pools x pools separation matrix on the GPU); sweeps until no pair improves."""
        sep = 5.0 + margin; tr = R["track"]; cost = lambda g: 1e5 * R["events"][g] + R["time"][g]
        cur = dict(cur); fix = {k: tr[cur[k]] for k in cur}

        def compat(k, others):               # pool of k that keeps sep from the fixed plans of `others`
            P = tr[pool[k]]; ok = torch.ones(len(pool[k]), dtype=torch.bool, device=dev)
            for o in others:
                d = torch.hypot(P[..., 0] - fix[o][None, :, 0], P[..., 1] - fix[o][None, :, 1])
                ok &= ~(d < sep).any(1)
            return [pool[k][q] for q in ok.nonzero()[:, 0].tolist()]

        for sweep in range(a.lns_sweeps):
            improved = False
            for i in range(A):
                for j in range(i + 1, A):
                    others = [k for k in cur if k not in (i, j)]
                    Ci, Cj = compat(i, others), compat(j, others)
                    Ci = sorted(Ci, key=cost)[: a.lns_cap]; Cj = sorted(Cj, key=cost)[: a.lns_cap]
                    if not Ci or not Cj:
                        continue
                    Ti, Tj = tr[Ci], tr[Cj]; dmin = torch.full((len(Ci), len(Cj)), math.inf, device=dev)
                    ch = max(1, int(4e7 // (len(Ci) * len(Cj))))
                    for t0 in range(0, Ti.shape[1], ch):
                        d = torch.cdist(Ti[:, t0:t0 + ch].permute(1, 0, 2).nan_to_num(1e6), Tj[:, t0:t0 + ch].permute(1, 0, 2).nan_to_num(-1e6))
                        dmin = torch.minimum(dmin, d.min(0).values)
                    tot = torch.as_tensor([cost(g) for g in Ci], device=dev)[:, None] + torch.as_tensor([cost(g) for g in Cj], device=dev)[None]
                    tot = torch.where(dmin >= sep, tot, torch.full_like(tot, math.inf))
                    q = int(tot.argmin()); best = float(tot.view(-1)[q])
                    if best < cost(cur[i]) + cost(cur[j]) - 0.5:
                        cur[i], cur[j] = Ci[q // len(Cj)], Cj[q % len(Cj)]; fix[i], fix[j] = tr[cur[i]], tr[cur[j]]; improved = True
            if not improved:
                break
        return cur

    def greedy(margin):
        """Prioritised planning: aircraft in a given order each take their fastest plan that keeps 5 NM + margin
        from the plans already fixed; several orders, the cheapest complete one."""
        sep = 5.0 + margin; tr = R["track"]; cost = lambda g: 1e5 * R["events"][g] + R["time"][g]
        solo = {k: cost(pool[k][0]) for k in range(A)}
        rng = np.random.default_rng(e)
        orders = [sorted(range(A), key=lambda k: -solo[k]), sorted(range(A), key=lambda k: solo[k])] + [list(rng.permutation(A)) for _ in range(a.greedy_orders)]
        best = None
        for order in orders:
            cur = {}
            for k in order:
                P = tr[pool[k]]; ok = torch.ones(len(pool[k]), dtype=torch.bool, device=dev)
                for o in cur:
                    F = tr[cur[o]]; ok &= ~(torch.hypot(P[..., 0] - F[None, :, 0], P[..., 1] - F[None, :, 1]) < sep).any(1)
                q = ok.nonzero()
                if len(q) == 0:
                    cur = None; break
                cur[k] = pool[k][int(q[0, 0])]                # pools are sorted by (events, time)
            if cur is not None and (best is None or sum(map(cost, cur.values())) < sum(map(cost, best.values()))):
                best = cur
        return best

    if a.greedy:
        for margin in a.sep_margins:
            g0 = greedy(margin); tick(f"greedy margin {margin}")
            if g0 is not None:
                found.append((margin, g0, "greedy"))
        if not found:
            return None, "greedy: no conflict-free order"
    out, seen = [], set()
    if a.lns_sweeps:
        found += [(m, lns(g, m), "lns") for m, g, st in list(found)]; tick("lns")
    for margin, pick, st in found:
        if tuple(sorted(pick.items())) in seen:
            continue
        seen.add(tuple(sorted(pick.items())))
        plans = {str(k): specs[pick[k]] for k in keep}; pred = [float(R["time"][pick[k]]) for k in keep]
        out.append(dict(ep=e, tag=f"{st if st in ('lns', 'greedy') else 'milp'}_m{margin}", steer=[], plans=plans, pred_time=float(np.mean(pred)),
                        pred=pred, sep_margin=margin, optimal=bool(not a.greedy and st == cp_model.OPTIMAL)))
    return out, "; ".join(f"{o['tag']}: {o['pred_time']:.1f} s" for o in out)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", default="0-999"); p.add_argument("--episode-file", default=None, help="JSON list of episodes, in order"); p.add_argument("--out", required=True)
    p.add_argument("--ref", default="results/official_ma_seed42_dft12d.csv")
    p.add_argument("--clearances", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8])
    p.add_argument("--lookaheads", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0]); p.add_argument("--n-bases", type=int, default=2)
    p.add_argument("--window-end", type=int, default=150); p.add_argument("--window-step", type=int, default=2)
    p.add_argument("--top", type=int, default=200); p.add_argument("--spread", type=int, default=400); p.add_argument("--sep-margins", type=float, nargs="+", default=[0.4, 0.25, 0.12])
    p.add_argument("--area-margin", type=float, default=0.12); p.add_argument("--sector-margin", type=float, default=0.2)
    p.add_argument("--repair-rounds", type=int, default=3)
    p.add_argument("--greedy", action="store_true", help="prioritised planning + pair search instead of CP-SAT"); p.add_argument("--greedy-orders", type=int, default=30)
    p.add_argument("--pool", type=int, default=3000, help="candidates per aircraft for the pair search")
    p.add_argument("--lns-sweeps", type=int, default=2); p.add_argument("--lns-cap", type=int, default=1500)
    p.add_argument("--retry", action="store_true", help="retry an infeasible episode with 1200 candidates per aircraft");
    p.add_argument("--time-limit", type=float, default=20.0); p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    import pandas as pd
    from evaluate_ma import materialize_ma
    lo, hi = (int(v) for v in a.episodes.split("-")) if "-" in a.episodes else (int(a.episodes), int(a.episodes))
    sc = materialize_ma(1000, 42); dev = "cuda"
    ref = pd.read_csv(a.ref); ref["k"] = ref.agent_id.str[2:].astype(int) - 1
    out, t0 = [], time.time()
    for e in (json.load(open(a.episode_file)) if a.episode_file else range(lo, hi + 1)):
        r = ref[ref.episode == e].set_index("k").sort_index()
        res, msg = plan_episode(e, sc[e], a, dev, r.restricted_area_events.values)
        if res is None and "combination" in msg and a.retry:     # more candidates per aircraft
            res, msg = plan_episode(e, sc[e], a, dev, r.restricted_area_events.values, top=300, spread=900)
            msg = "retry with 1200 per aircraft: " + msg
        print(f"episode {e}: {msg}; " + (f"flown {r.flight_time.mean():.1f} s" if res else "skipped")
              + f"  [{time.time() - t0:.0f}s]", flush=True)
        if res:
            out += res; json.dump(out, open(a.out, "w"))
