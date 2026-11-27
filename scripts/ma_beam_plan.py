"""Faster seed-42 multi-agent episodes: replan one aircraft at a time with the beam of sa_beam_exact.py.

Starting from a recorded episode (the action lists and 1 s BlueSky tracks of all ten aircraft), the aircraft with the
most time above the free-space bound is searched first, with the other nine on their tracks as traffic. If the beam
finds a faster clean flight, that flight replaces its track, and the next aircraft is searched. Two passes. A beam keeps
5 NM + --sep-margin to all the others, so the clean flights of the other aircraft stay clean; every result is still
flown in BlueSky (ma_flight_search.py) and accepted only by select_ma_search.py / select_ma_library.py.

    python scripts/ma_beam_plan.py jobs --lib runs/ctde/lib3.npz --episodes 220 464 --out runs/ma42/b_fly.json      # fly, --save-tracks
    python scripts/ma_beam_plan.py plan --lib runs/ctde/lib3.npz --tracks runs/ma42/b_tracks.npz --flown runs/ma42/b_res.jsonl \
        --out runs/ma42/b_jobs.json
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from sa_beam_exact import NM_DEG, OFFS, TAS0, TURN, TV, TV_OPEN, axmax, search

T = 3000


def opens_slow(s, k):
    """The 110 m/s opening floor applies (ma_env.py): spawned outside every area, within 2 NM of one."""
    from atc_agent.geometry import latlon_to_nm
    from planner_bench_ma import Geometry
    import shapely
    g = Geometry(s); p = shapely.points(np.array(latlon_to_nm(g.c, *s.agents[k].start)))
    return 0.0 < min(o.distance(p) for o in g.obst) < 2.0


def fly(s, k, seq):
    """Track (T, 2) [NM], NaN after arrival, and arrival time of aircraft k flying the candidate list seq (beam kinematics)."""
    from atc_agent.fastsim import GOAL_CAPTURE_NM
    c = np.asarray(s.center, float); ag = s.agents[k]; slow = opens_slow(s, k)
    la, lo, h, v = ag.start[0] - c[0], ag.start[1] - c[1], float(ag.heading), float(ag.speed) * TAS0
    gla, glo = ag.goal[0] - c[0], ag.goal[1] - c[1]; tr = np.full((T, 2), np.nan)
    kw = lambda: (gla - la, (glo - lo) * math.cos(math.radians(c[0] + 0.5 * (la + gla))))
    for t in range(T):
        if t % 10 == 0:
            n = t // 10; a = int(seq[n]) if n < len(seq) else 31
            dy, dx = kw(); th = (math.degrees(math.atan2(dx, dy)) + OFFS[a // 3]) % 360.0; tv = TV_OPEN if slow and n < 4 and a % 3 == 0 else TV[a % 3]
        ax = axmax(v); v += float(np.clip(tv - v, -ax, ax)); tas = v; cl = TURN / max(v, 1.0)
        h = (h + float(np.clip((th - h + 180.0) % 360.0 - 180.0, -cl, cl))) % 360.0
        la2 = la + math.degrees(tas * math.cos(math.radians(h)) / 6371000.0)
        lo += math.degrees(tas * math.sin(math.radians(h)) / (math.cos(math.radians(c[0] + la2)) * 6371000.0)); la = la2
        tr[t] = la * 60.0, lo * 60.0 * math.cos(math.radians(c[0]))
        dy, dx = kw()
        if NM_DEG * math.hypot(dx, dy) < GOAL_CAPTURE_NM:
            return tr, float(t + 1)
    return tr, math.inf


def library_actions(path):
    z = np.load(path); f, a = z["flight"], z["act"]; o = np.argsort(f, kind="stable"); f, a = f[o], a[o]
    ids, st = np.unique(f, return_index=True)
    return {int(i): q for i, q in zip(ids, np.split(a, st[1:]))}


if __name__ == "__main__":
    from evaluate_ma import materialize_ma
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["jobs", "plan"])
    p.add_argument("--lib", required=True); p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, nargs="*"); p.add_argument("--tracks"); p.add_argument("--flown")
    p.add_argument("--beam", type=int, default=2000); p.add_argument("--dedup-nm", type=float, default=0.5); p.add_argument("--pairs", help="file of episode:aircraft:area-events-allowed"); p.add_argument("--area-weight", type=float, default=20.0)
    p.add_argument("--sep-margin", type=float, default=0.03); p.add_argument("--area-margin", type=float, default=0.01)
    p.add_argument("--sector-margin", type=float, default=0.01); p.add_argument("--field-clears", type=float, nargs="+", default=[0.0])
    p.add_argument("--min-gain", type=float, default=5.0, help="s: skip aircraft closer than this to their bound, and gains below it")
    p.add_argument("--device", default="cuda"); p.add_argument("--verbose", action="store_true")
    a = p.parse_args(); acts = library_actions(a.lib)
    if a.mode == "jobs":
        json.dump([dict(ep=e, tag="lib", steer=[], rec_tracks=True, acts={str(k): acts[e * 10 + k].tolist() for k in range(10)}) for e in a.episodes],
                  open(a.out, "w")); sys.exit()
    from atc_agent.geometry import latlon_to_nm
    from planner_bench_ma import Geometry, min_time_s
    import shapely
    import sa_beam_area
    a.no_slow_first = 0; a.verbose = False; a.start = None; a.max_events = 0
    pairs = {}
    for q in open(a.pairs).read().split():
        e, k, K = map(int, q.split(":")); pairs.setdefault(e, []).append((k, K))
    sc = materialize_ma(1000, 42); Z = np.load(a.tracks); flown = {}
    for line in open(a.flown):
        x = json.loads(line); flown[x["ep"]] = x["flights"]
    out, t0, n_s = [], time.time(), 0

    def area(g, tr, n):
        """Events and seconds inside areas of a track, as the competition counts them (1 s)."""
        ins = np.array([shapely.covers(o, shapely.points(tr[:n])) for o in g.obst])
        return int((ins[:, 1:] & ~ins[:, :-1]).sum() + ins[:, 0].sum()), int(ins.any(0).sum())
    def area_sets(g, s, k, K):
        """Sets of areas, fewest first, that let aircraft k reach its goal circle from its spawn while the others are walls."""
        import itertools
        st, go = (np.array(latlon_to_nm(g.c, *q)) for q in (s.agents[k].start, s.agents[k].goal)); p_, disk = shapely.points(st), shapely.points(go).buffer(5 / 1.852, quad_segs=32)
        s0 = {i for i, o in enumerate(g.obst) if o.covers(p_)}; out = []
        for n in range(len(s0), K + 1):
            for al in itertools.combinations(range(len(g.obst)), n):
                free = g.sector
                for i, o in enumerate(g.obst):
                    free = free if i in al else free.difference(o)
                if s0 <= set(al) and any(q.covers(p_) and q.intersection(disk).area > 1e-4 for q in getattr(free, "geoms", [free])):
                    out.append(al)
        return out

    for e in pairs:
        s = sc[e]; g = Geometry(s); tr = np.full((T, 10, 2), np.nan); z = Z[str(e)]; tr[:len(z)] = z
        seq = {k: acts[e * 10 + k].tolist() for k in range(10)}; cur = {k: flown[e][k]["flight_time"] for k in range(10)}
        key0 = {k: (flown[e][k]["restricted_area_events"], flown[e][k]["time_in_restricted_area"]) for k in range(10)}
        bound = {}; changed = []
        for k, _ in pairs[e]:
            L, _r = g.route(np.array(latlon_to_nm(g.c, *s.agents[k].start)), np.array(latlon_to_nm(g.c, *s.agents[k].goal)), 0.02)
            bound[k] = min_time_s(L) if np.isfinite(L) else 0.0
        for k, K in pairs[e]:
            a.agent = k; a.open_slow = opens_slow(s, k); I = tr[:, [q for q in range(10) if q != k]]; ra = key0[k][0] > 0; best = None
            if not ra and cur[k] - bound[k] < a.min_gain:
                continue
            for fc in (a.field_clears if not ra else [0.0]):
                a.field_clear = fc
                if ra:
                    c = []
                    for al in area_sets(g, s, k, K):           # fewest areas first: only these may be entered
                        if c and len(al) > n_al:
                            break
                        a.allowed = set(al); n_al = len(al); a.area_events = n_al; a.wall_clear = 0.05; n_s += 1
                        r = sa_beam_area.search(s, I, None, None, None, a, a.device); c += [(b[0], b[3]) for b in r]
                else:
                    n_s += 1; c = [(b[0], b[1]) for b in search(s, I[: int(cur[k])], None, None, None, a, a.device)]
                for sc_, q in sorted(c, key=lambda b: b[0])[:1]:
                    if best is None or sc_ < best[0]:
                        best = (sc_, q)
            if best is None:
                continue
            q = [int(x) for x in best[1]]; trk, t2 = fly(s, k, q)
            if not np.isfinite(t2):
                continue
            ev, sec = area(g, trk, int(t2)); new = (ev, sec, t2); old = (key0[k][0], key0[k][1], cur[k])
            if new < old and (ra or t2 <= cur[k] - a.min_gain):
                tr[:, k] = trk; seq[k] = q; cur[k] = t2; key0[k] = (ev, sec); changed.append(k)
                print(f"    ep {e} KL{k + 1}: {old} -> {new}", flush=True)
        if changed:
            out.append(dict(ep=e, tag="gpu", steer=[], changed=changed, acts={str(q): list(seq[q]) for q in range(10)}, pred_time=float(np.mean(list(cur.values())))))
        print(f"episode {e}: {len(changed)} changed of {len(pairs[e])}, predicted mean {np.mean(list(cur.values())):.1f} (was {np.mean([f['flight_time'] for f in flown[e]]):.1f})  [{time.time() - t0:.0f}s, {n_s} searches]", flush=True)
        json.dump(out, open(a.out, "w"))
