"""Central planner of a multi-agent seed-42 episode on batched GPU searches (ma_batch_search.py), with early stopping.

1. all aircraft alone, one batch: a lower bound per aircraft (its fastest safe flight without traffic);
2. no conflict between these flights -> that is the plan;
3. otherwise many placing orders at once (one batched search per placing step). An order is dropped as soon as the time it has
   already lost reaches the loss of the best complete plan, and each search may only return flights that can still win;
4. improvement rounds: remove one to three losing aircraft and their conflict partners from the best plan, replace them in many
   orders (one batch). The episode stops when a round gains less than --min-round s or the plan is within --close s of the bound.
Aircraft with restricted-area entries keep their present flight. Only BlueSky confirms a plan.

    python scripts/ma_fast_plan.py --base runs/ma42/base1 --episodes 220 519 --out runs/ma42/fast.json
"""
from __future__ import annotations
import argparse, itertools, json, math, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

from ma_batch_search import Episode, batch_search
from ma_beam_plan import library_actions, opens_slow
from sa_beam_exact import AX, NM_DEG, OFFS, TAS0, TURN, TV, TV_OPEN, axmax

T = 3000


def fly_np(s, ks, seqs, slows):
    """Exact flights of several aircraft at once on the CPU -> (tracks (N, T, 2) float32, NaN after arrival; arrival times, inf if none)."""
    from atc_agent.fastsim import GOAL_CAPTURE_NM
    N = len(ks); c = np.asarray(s.center, float); cosc = math.cos(math.radians(c[0])); ag = [s.agents[k] for k in ks]; L = max(len(q) for q in seqs); A = np.full((N, L), 31)
    for i, q in enumerate(seqs):
        A[i, : len(q)] = q
    g = lambda f: np.array([f(a) for a in ag], float); la, lo, h, v = g(lambda a: a.start[0] - c[0]), g(lambda a: a.start[1] - c[1]), g(lambda a: a.heading), g(lambda a: a.speed * TAS0)
    gla, glo = g(lambda a: a.goal[0] - c[0]), g(lambda a: a.goal[1] - c[1]); tr = np.full((N, T, 2), np.nan, np.float32); arr = np.full(N, math.inf); go = np.ones(N, bool); slow = np.array(slows); off, tv = np.asarray(OFFS), np.asarray(TV)
    for t in range(T):
        if t % 10 == 0:
            n = t // 10; a = A[:, n] if n < L else np.full(N, 31)
            th = (np.degrees(np.arctan2((glo - lo) * np.cos(np.radians(c[0] + 0.5 * (la + gla))), gla - la)) + off[a // 3]) % 360.0; tg = tv[a % 3]
            if n < 4:
                tg = np.where(slow & (a % 3 == 0), TV_OPEN, tg)
        ax = axmax(v); v = v + np.clip(tg - v, -ax, ax); cl = TURN / np.maximum(v, 1.0); h = (h + np.clip((th - h + 180.0) % 360.0 - 180.0, -cl, cl)) % 360.0; r = np.radians(h)
        la = np.where(go, la + np.degrees(v * np.cos(r) / 6371000.0), la); lo = np.where(go, lo + np.degrees(v * np.sin(r) / (np.cos(np.radians(c[0] + la)) * 6371000.0)), lo)
        tr[go, t, 0] = la[go] * 60.0; tr[go, t, 1] = lo[go] * 60.0 * cosc
        hit = go & (NM_DEG * np.hypot(gla - la, (glo - lo) * np.cos(np.radians(c[0] + 0.5 * (la + gla)))) < GOAL_CAPTURE_NM); arr[hit] = t + 1; go &= ~hit
        if not go.any():
            break
    return tr, arr


class Plan:
    """Search state of one episode: flights (time, actions, track) and cached pairwise separations."""

    def __init__(self, s, seqs, fixed, beam, cache=None):
        self.s, self.fixed, self.beam = s, fixed, beam; self.ep = Episode(s, cache=cache); self.c = self.ep.c; self.slow = [opens_slow(s, k) for k in range(10)]
        self.cur = dict(enumerate(self.flights(list(range(10)), seqs))); self.n_batch = 0; self._sep = {}

    def flights(self, ks, lists):
        """Exact flights of aircraft ks for their action lists, all at once -> [(time, actions, track) or None]."""
        tr, ar = fly_np(self.s, ks, lists, [self.slow[k] for k in ks])
        return [(float(ar[i]), lists[i], tr[i]) if np.isfinite(ar[i]) else None for i in range(len(lists))]

    def sep(self, a, b):
        """Smallest distance (NM) of two flights while both fly (kwikqdrdist)."""
        key = (id(a), id(b)) if id(a) < id(b) else (id(b), id(a))
        if key not in self._sep:
            x, y = a[2], b[2]; cl = np.cos(np.radians(self.c[0] + (x[:, 0] + y[:, 0]) / 120.0)) / self.ep.cosc
            d = np.hypot(x[:, 0] - y[:, 0], (x[:, 1] - y[:, 1]) * cl) * (NM_DEG / 60.0); m = np.nanmin(d) if np.isfinite(d).any() else 99.0
            self._sep[key] = (m, a, b)                       # keep a, b alive so the ids stay unique
        return self._sep[key][0]

    def run(self, jobs):
        """Batched searches [(aircraft, [flights to avoid], latest arrival)] -> flights or None."""
        if not jobs:
            return []
        self.n_batch += 1; res = []
        for i in range(0, len(jobs), 12):
            part = jobs[i: i + 12]
            r = batch_search(self.ep, [(k, np.stack([o[2] for o in av], 1) if av else None, int(min(t, 2990)), self.slow[k]) for k, av, t in part], beam=self.beam)
            hit = [i for i, q in enumerate(r) if q]; fl = dict(zip(hit, self.flights([part[i][0] for i in hit], [r[i][1] for i in hit]))) if hit else {}
            for i, (k, av, t) in enumerate(part):
                f = fl.get(i); res.append(f if f and all(self.sep(f, o) >= 5.0 for o in av) else None)
        return res

    def prepare(self):
        rest = [k for k in range(10) if k not in self.fixed]
        r = dict(zip(rest, self.run([(k, [], self.cur[k][0]) for k in rest])))
        self.free = {k: (min([x for x in (r.get(k), self.cur[k]) if x], key=lambda x: x[0]) if k in rest else self.cur[k]) for k in range(10)}
        self.rest = rest; self.bound = sum(self.free[k][0] for k in range(10)); self.conf = np.array([[i != j and self.sep(self.free[i], self.free[j]) < 5.0 for j in range(10)] for i in range(10)])

    def loss(self, p):
        return sum(p[k][0] - self.free[k][0] for k in p)

    def place(self, starts, limit):
        """starts: [(partial plan, order)]. Places every order's next aircraft per step, all orders in one batch; an order stops when
        its loss reaches limit. -> complete plans."""
        live = [(dict(p), list(o)) for p, o in starts]; done = []
        while live:
            todo, nxt = [], []
            for p, o in live:
                while o and all(self.sep(self.free[o[0]], x) >= 5.0 for x in p.values()):   # the free flight fits: no search
                    p[o[0]] = self.free[o[0]]; o.pop(0)
                (done if not o else todo).append((p, o))
            jobs, keys = [], []
            for p, o in todo:
                k = o[0]; left = limit - self.loss(p); jobs.append((k, list(p.values()), self.free[k][0] + max(0.0, left)))
            for (p, o), f in zip(todo, self.run(jobs)):
                k = o[0]; cand = [x for x in (f, self.cur[k]) if x and all(self.sep(x, y) >= 5.0 for y in p.values())]
                if cand:
                    p[k] = min(cand, key=lambda x: x[0]); o.pop(0)
                    if self.loss(p) < limit - 0.5:
                        nxt.append((p, o)) if o else done.append((p, o))
            live = nxt
        return [p for p, _ in done if len(p) == 10]

    def solve(self, n_orders, rounds, min_round, close, rng):
        self.prepare(); best = dict(self.cur); fx = {k: self.cur[k] for k in self.fixed}; deg = self.conf.sum(1)
        base = [sorted(self.rest, key=lambda k: -(self.cur[k][0] - self.free[k][0])), sorted(self.rest, key=lambda k: (deg[k], -self.free[k][0])), sorted(self.rest, key=lambda k: -self.free[k][0]), sorted(self.rest, key=lambda k: self.free[k][0])]
        ords = base + [list(rng.permutation(self.rest)) for _ in range(max(0, n_orders - len(base)))]
        for p in self.place([(dict(fx), o) for o in ords], self.loss(best)):
            if self.loss(p) < self.loss(best):
                best = p
        for _ in range(rounds):
            if self.loss(best) <= close:
                break
            lose = sorted(self.rest, key=lambda k: -(best[k][0] - self.free[k][0])); starts = []
            for w in lose[:4]:
                if best[w][0] - self.free[w][0] < 3:
                    continue
                part = [k for k in self.rest if k != w and self.conf[w, k]]
                for grp in ([w] + part[:1], [w] + part[:2], [w] + part[:3], [w] + [k for k in lose[:3] if k != w][:2]):
                    for o in itertools.permutations(grp) if len(grp) <= 3 else (grp, grp[::-1]):
                        starts.append(({k: v for k, v in best.items() if k not in grp}, list(o)))
            uniq = {(tuple(sorted(p)), tuple(o)): (p, o) for p, o in starts}; before = self.loss(best)
            for p in self.place(list(uniq.values())[:36], before):
                if self.loss(p) < self.loss(best):
                    best = p
            if before - self.loss(best) < min_round:
                break
        return best


if __name__ == "__main__":
    from evaluate_ma import materialize_ma
    p = argparse.ArgumentParser(); p.add_argument("--base", required=True); p.add_argument("--episodes", type=int, nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--beam", type=int, default=300); p.add_argument("--orders", type=int, default=12); p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--min-round", type=float, default=5.0); p.add_argument("--close", type=float, default=15.0)
    a = p.parse_args(); sc = materialize_ma(1000, 42); acts = library_actions(a.base + ".npz"); F = {int(k): v for k, v in json.load(open(a.base + ".json")).items()}
    out, gain, t_all, n = [], 0.0, time.time(), 0
    for e in a.episodes:
        t0 = time.time(); n += 1; fixed = {k for k in range(10) if F[e][k]["restricted_area_events"] > 0}
        try:
            P = Plan(sc[e], [acts[e * 10 + k].tolist() for k in range(10)], fixed, a.beam, f"runs/cache/ma42_maps/{e}.npz"); best = P.solve(a.orders, a.rounds, a.min_round, a.close, np.random.default_rng(e))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"episode {e}: out of memory, skipped", flush=True); continue
        now, new = sum(P.cur[k][0] for k in range(10)), sum(best[k][0] for k in range(10)); gain += max(0.0, now - new)
        print(f"episode {e}: {now / 10:.1f} -> {new / 10:.1f} s (no-traffic bound {P.bound / 10:.1f}; {int(P.conf.sum() / 2)} conflicting pairs, {P.n_batch} batches)  [{time.time() - t0:.0f}s; mean {(time.time() - t_all) / n:.0f}s]; total gain {gain / 1e4:.3f} s of the mean", flush=True)
        if new < now - 1:
            out.append(dict(ep=e, tag="fast", steer=[], acts={str(k): best[k][1] for k in range(10)}, pred_time=new / 10))
            json.dump(out, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out)
        del P
