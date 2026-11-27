"""Central planner for one multi-agent seed-42 episode (GPU, exact BlueSky motion): all aircraft together, not one at a time.

1. every aircraft's fastest safe flight without traffic (beam of sa_beam_exact.py): a lower bound per aircraft;
2. if these flights keep 5 NM from each other they are the answer; otherwise prioritised planning: aircraft are placed
   in an order, each keeping its free flight if that fits the ones already placed, else searched against their tracks;
   several orders are tried (largest saving first, most conflicts last, longest flight first, random);
3. the best order is improved by removing the aircraft that lost most and the ones it conflicts with and placing them again.
Aircraft with restricted-area entries keep their present flight and are placed first. Flights already better than the
search result are kept. The result is a ma_flight_search.py job; only BlueSky confirms it.

    python scripts/ma_central_plan.py --base runs/ma42/base1 --episodes 220 519 --out runs/ma42/central.json
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, types
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from ma_beam_plan import fly, library_actions, opens_slow
from sa_beam_exact import NM_DEG, search

T = 3000


def min_sep(a, b, c0, cosc):
    """Smallest distance (NM, kwikqdrdist) of two (T, 2) tracks while both fly."""
    cl = np.cos(np.radians(c0 + (a[:, 0] + b[:, 0]) / 120.0)) / cosc
    d = np.hypot(a[:, 0] - b[:, 0], (a[:, 1] - b[:, 1]) * cl) * (NM_DEG / 60.0)
    return np.nanmin(d) if np.isfinite(d).any() else 99.0


if __name__ == "__main__":
    from evaluate_ma import materialize_ma
    p = argparse.ArgumentParser(); p.add_argument("--base", required=True, help="prefix of merge_base.py output (.npz actions, .json flights)")
    p.add_argument("--episodes", type=int, nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--beam", type=int, default=2000); p.add_argument("--dedup-nm", type=float, default=0.5); p.add_argument("--sep", type=float, default=0.02)
    p.add_argument("--orders", type=int, default=2); p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--field-clears", type=float, nargs="+", default=[0.0])
    a = p.parse_args(); sc = materialize_ma(1000, 42); acts = library_actions(a.base + ".npz"); F = {int(k): v for k, v in json.load(open(a.base + ".json")).items()}
    out, tt = [], time.time(); gain = 0.0
    for e in a.episodes:
        s = sc[e]; c = np.asarray(s.center, float); cosc = math.cos(math.radians(c[0])); t0 = time.time(); nonlocal_ns = [0]
        base_t = np.array([f["flight_time"] for f in F[e]]); fixed = {k for k in range(10) if F[e][k]["restricted_area_events"] > 0}
        par = lambda k: types.SimpleNamespace(agent=k, no_slow_first=0, open_slow=opens_slow(s, k), device="cuda", beam=a.beam, verbose=False, sep_margin=a.sep,
                                              sector_margin=0.005, area_margin=0.003, max_events=0, dedup_nm=a.dedup_nm, field_clear=0.0)

        def best_flight(k, I, tmax=T):
            """Fastest safe flight of aircraft k against the tracks I (T, n, 2) arriving by tmax -> (time, actions, track) or None."""
            nonlocal_ns[0] += 1
            b = []
            for fc in a.field_clears:
                q = par(k); q.field_clear = fc; b += search(s, I[:tmax], None, None, None, q, "cuda")
            if not b:
                return None
            q = [int(x) for x in min(b, key=lambda b: b[0])[1]]; tr, t = fly(s, k, q)
            return (t, q, tr) if np.isfinite(t) else None
        none = np.full((T, 1, 2), np.nan); cur = {}
        for k in range(10):
            q = acts[e * 10 + k].tolist(); tr, t = fly(s, k, q); cur[k] = (t, q, tr)
        free = {k: cur[k] if k in fixed else min([r for r in (best_flight(k, none, int(cur[k][0])), cur[k]) if r], key=lambda r: r[0]) for k in range(10)}
        print(f"  ep {e}: free flights done, {nonlocal_ns[0]} searches [{time.time() - t0:.0f}s]", flush=True)
        bound = sum(free[k][0] for k in range(10)); now = sum(cur[k][0] for k in range(10))
        sep = np.array([[99.0 if i == j else min_sep(free[i][2], free[j][2], c[0], cosc) for j in range(10)] for i in range(10)])
        nconf = (sep < 5.0 + a.sep).sum(1)

        def place(order, plan):
            plan = dict(plan)
            for k in order:
                oth = [plan[q][2] for q in plan]
                if k in fixed or all(min_sep(free[k][2], o, c[0], cosc) >= 5.0 + a.sep for o in oth):
                    plan[k] = free[k]; continue
                # the present flight is a fallback when it fits the aircraft placed so far
                r = best_flight(k, np.stack(oth, 1), min(T, int(cur[k][0]) + 60)); cand = [x for x in (r, cur[k]) if x and all(min_sep(x[2], o, c[0], cosc) >= 5.0 for o in oth)]
                if not cand:
                    return None
                plan[k] = min(cand, key=lambda x: x[0])
            return plan
        val = lambda pl: sum(x[0] for x in pl.values())
        best = dict(cur); rng = np.random.default_rng(e); fx = sorted(fixed)
        save = {k: cur[k][0] - free[k][0] for k in range(10)}; rest = [k for k in range(10) if k not in fixed]
        ords = [sorted(rest, key=lambda k: -save[k]), sorted(rest, key=lambda k: (nconf[k], -save[k])), sorted(rest, key=lambda k: -free[k][0])]
        while len(ords) < a.orders:
            ords.append(list(rng.permutation(rest)))
        for o in ords[:a.orders]:
            pl = place(fx + o, {})
            if pl and val(pl) < val(best) - 1:
                best = pl
            if val(best) <= bound + 1:
                break
        for _ in range(a.rounds):                                    # large-neighbourhood step: the worst loser and what it conflicts with
            lose = {k: best[k][0] - free[k][0] for k in rest}; w = max(lose, key=lose.get)
            if lose[w] < 5:
                break
            grp = [w] + [k for k in rest if k != w and sep[w, k] < 5.0 + a.sep][:3]
            for o in (grp, grp[::-1]):
                pl = place(o, {k: v for k, v in best.items() if k not in grp})
                if pl and val(pl) < val(best) - 1:
                    best = pl
        gain += now - val(best)
        print(f"episode {e}: {now / 10:.1f} -> {val(best) / 10:.1f} s (no-traffic bound {bound / 10:.1f}; {int((sep < 5.02).sum() / 2)} conflicting pairs, {nonlocal_ns[0]} searches)  [{time.time() - t0:.0f}s]; total gain {gain / 1e4:.3f} s of the mean", flush=True)
        if val(best) < now - 1:
            out.append(dict(ep=e, tag="central", steer=[], acts={str(k): best[k][1] for k in range(10)}, pred_time=val(best) / 10))
        json.dump(out, open(a.out, "w"))
