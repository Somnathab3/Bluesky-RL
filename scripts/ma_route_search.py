"""Brute-force route-following search for multi-agent flights that no network or teacher has flown clean (FastSimMA, GPU).

For one flight (episode e, aircraft k) of the official seed-42 set: the exact free-space distance-to-capture field is
built on a 0.1 NM grid at several clearance levels (0 up to the widest the route allows). The episode is flown in G
parallel copies; the other nine aircraft are flown by the submitted network as usual, and aircraft k follows the field
with a look-ahead controller (heading toward the point L NM further along the descent of the field, at a fixed speed
setting). Every (clearance, look-ahead, speed) variant is one copy. Reports, per variant, whether aircraft k is clean
and how many feasible flights of the episode are clean.

    python scripts/ma_route_search.py --flights 785:3 458:2 --out runs/unsolved_ma/route_search.json
"""
import argparse, itertools, json, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from atc_agent.config import RewardConfig
from atc_agent.fastsim_ma import FastSimMA
from atc_agent.geometry import HazardField, Polygon2D, latlon_to_nm
from atc_agent.student import StudentPolicy
from evaluate_ma import materialize_ma

CELL, CAP = 0.1, 5000.0 / 1852.0


class Field:
    """Distance (NM) to the free part of the goal's capture disk, through cells with clearance > c."""

    def __init__(self, hz, start, goal, c, cw=0.0, sigma=0.3, cap=None):
        cap = CAP if cap is None else float(cap)     # approach radius: a larger disk targets the edge of the area holding the goal
        vx, vy = hz.sector.vx, hz.sector.vy
        self.gx = np.arange(vx.min() - 1, vx.max() + 1, CELL); self.gy = np.arange(vy.min() - 1, vy.max() + 1, CELL)
        X, Y = np.meshgrid(self.gx, self.gy, indexing="ij")
        clr = np.minimum(hz.obstacle_clearance(X.ravel(), Y.ravel()), hz.sector_clearance(X.ravel(), Y.ravel())).reshape(X.shape)
        free = (clr > c) | ((np.hypot(X - start[0], Y - start[1]) <= c + 0.3) & (clr > 0))
        tgt = free & (np.hypot(X - goal[0], Y - goal[1]) <= cap - 0.05) & (clr > 0)
        mult = (1.0 + cw * np.exp(-np.clip(clr, 0, None) / sigma)).ravel()      # cw > 0: keep to the middle of gaps
        nx, ny = free.shape; node = np.arange(nx * ny).reshape(nx, ny); rows, cols, w = [], [], []
        for di, dj, wt in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5)):
            a = node[max(0, -di): nx - max(0, di), max(0, -dj): ny - max(0, dj)]; b = node[max(0, di): nx - max(0, -di), max(0, dj): ny - max(0, -dj)]
            ok = free.ravel()[a.ravel()] & free.ravel()[b.ravel()]
            ai, bi = a.ravel()[ok], b.ravel()[ok]
            rows.append(ai); cols.append(bi); w.append(wt * 0.5 * (mult[ai] + mult[bi]))
        g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(nx * ny, nx * ny)).tocsr()
        d = dijkstra(g, directed=False, indices=node[tgt], min_only=True).reshape(nx, ny) * CELL
        self.ok = bool(np.isfinite(d[self.cell(*start)]))
        bad = ~np.isfinite(d)
        if bad.any() and (~bad).any():                           # outside the free set: lead back into it
            _, (ii, jj) = distance_transform_edt(bad, return_indices=True)
            d = d[ii, jj] + CELL * np.hypot(ii - np.arange(nx)[:, None], jj - np.arange(ny)[None, :]) * 3.0 * bad
        self.d = d; self.nx, self.ny = nx, ny

    def cell(self, x, y):
        return (int(np.clip(round((x - self.gx[0]) / CELL), 0, len(self.gx) - 1)), int(np.clip(round((y - self.gy[0]) / CELL), 0, len(self.gy) - 1)))

    def lookahead(self, x, y, L):
        i, j = self.cell(x, y)
        for _ in range(int(L / CELL)):
            best = (self.d[i, j], i, j)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = i + di, j + dj
                    if 0 <= a < self.nx and 0 <= b < self.ny and self.d[a, b] < best[0]:
                        best = (self.d[a, b], a, b)
            if best[1] == i and best[2] == j:
                break
            i, j = best[1], best[2]
        return self.gx[i], self.gy[j]


OFFS = np.arange(-150.0, 150.1, 15.0)


def fly(pol, path_cache, s, e, variants, fields, continuous=False):
    """Fly the episode once per variant. A variant maps aircraft k -> (field key, look-ahead, speed, escape), where escape
    is None or (side, seconds): hold a maximum turn (side -1 left, +1 right) at minimum speed for that long first."""
    G = len(variants)
    sim = FastSimMA(G, device="cuda", obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg, reward_cfg=RewardConfig())
    sim.attach_path_field(path_cache); sim.set_scenarios([s] * G); sim.reset_groups(list(range(G)))
    sim._ctx = sim.compute_context(); sim.reset_reward_state(torch.arange(sim.N, device=sim.dev))
    ks = sorted({k for v in variants for k in v}); t = 0.0
    slots = torch.tensor([g * sim.A + k for g in range(G) for k in ks], device=sim.dev)
    while not bool(sim.group_done.all()):
        obs = sim.observe()
        with torch.no_grad():
            act = pol.model.to_competition_action(pol.model.logits(obs).argmax(1), pol.action_cfg)
        gb, _ = sim._goal_bearing_dist()
        xs, ys, gbs = (v[slots].cpu().numpy().reshape(G, len(ks)) for v in (sim.x, sim.y, gb))
        for g, var in enumerate(variants):
            for j, k in enumerate(ks):
                if k not in var:
                    continue
                fk, L, sp, esc = var[k]
                if esc is not None and t < esc[1]:
                    off, sp = 150.0 * esc[0], -1.0
                else:
                    tx, ty = fields[k][fk].lookahead(xs[g, j], ys[g, j], L)
                    want = np.degrees(np.arctan2(ty - ys[g, j], tx - xs[g, j]))           # x north, y east
                    off = float(np.clip(((want - gbs[g, j] + 180) % 360) - 180, -150, 150))
                    if not continuous:
                        off = float(OFFS[np.argmin(np.abs(OFFS - off))])
                act[g * sim.A + k, 0] = float(np.sign(off) * (abs(off) / 150.0) ** 0.5); act[g * sim.A + k, 1] = sp
        sim.step(act); t += float(sim.ac.action_frequency)
    out = [sim.group_metrics(g) for g in range(G)]
    del sim; torch.cuda.empty_cache()
    return out


def is_clean(r):
    return bool(r["reached"]) and r["intrusion_events"] == 0 and r["restricted_area_events"] == 0 and r["sector_exit_events"] == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", default="models/ma_final.pt")
    p.add_argument("--flights", nargs="+", required=True,
                   help="episode:aircraft_index (0-based); episode:k1,k2 steers several aircraft of one episode together, "
                        "combining each one's clean variants from --from-json")
    p.add_argument("--from-json", nargs="*", default=[], help="single-flight results whose clean variants feed the combined search")
    p.add_argument("--per-target", type=int, default=6, help="combined search: clean variants per aircraft (best first)")
    p.add_argument("--escapes", nargs="*", default=[], help="opening manoeuvres such as L30 R60 (side, seconds), in addition to none")
    p.add_argument("--clearances", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0])
    p.add_argument("--lookaheads", type=float, nargs="+", default=[1.0, 2.0, 3.0, 5.0, 8.0])
    p.add_argument("--speeds", type=float, nargs="+", default=[-1.0, 0.0, 1.0])
    p.add_argument("--clear-weights", type=float, nargs="+", default=[0.0, 3.0])
    p.add_argument("--continuous", action="store_true", help="do not snap the target aircraft to the 63 candidate actions")
    p.add_argument("--out", default="runs/unsolved_ma/route_search.json")
    p.add_argument("--turn-k", type=float, default=None,
                   help="override FastSim's turn constant for this search only (BlueSky's g*tan(25 deg)/TAS is ~2621; FastSim uses 2729)")
    a = p.parse_args()
    if a.turn_k is not None:
        import atc_agent.fastsim_ma as _fsm; _fsm.TURN_K = a.turn_k
    pol = StudentPolicy(a.model, device="cuda"); sc = materialize_ma(1000, 42)
    from atc_agent.pathfield import ma_cache_for
    path_cache = torch.load(ma_cache_for(pol.obs_cfg))
    impossible = json.load(open(Path(__file__).resolve().parent / "data" / "ma_flagged_flights.json"))
    prior = {}
    for fn in a.from_json:
        prior.update(json.load(open(fn)))
    escapes = [None] + [(-1 if x[0].upper() == "L" else 1, float(x[1:])) for x in a.escapes]
    results = {}
    for spec in a.flights:
        e, ks = spec.split(":"); e = int(e); ks = [int(k) for k in ks.split(",")]; s = sc[e]; c = np.asarray(s.center, float)
        hz = HazardField(c, [Polygon2D.from_latlon(c, o.vertices) for o in s.obstacles], Polygon2D.from_latlon(c, s.sector), 5.0)
        t0 = time.time(); fields = {}
        for k in ks:
            ag = s.agents[k]; start = latlon_to_nm(c, *ag.start); goal = latlon_to_nm(c, *ag.goal); fields[k] = {}
            want = ({(v["clearance"], v["clear_weight"]) for v in prior[f"{e}:{k}"]["clean_variants"]} if len(ks) > 1
                    else {(cl, cw) for cl in a.clearances for cw in a.clear_weights})
            for fk in sorted(want):
                f = Field(hz, start, goal, *fk)
                if f.ok: fields[k][fk] = f
        if len(ks) == 1:
            k = ks[0]
            variants = [{k: (fk, L, sp, esc)} for fk in fields[k] for L in a.lookaheads for sp in a.speeds for esc in escapes]
        else:                                   # product of each aircraft's best single-flight clean variants
            per = []
            for k in ks:
                cv = sorted(prior[f"{e}:{k}"]["clean_variants"], key=lambda v: -v["feasible_clean"])[:a.per_target]
                per.append([(k, ((v["clearance"], v["clear_weight"]), v["lookahead"], v["speed"],
                                 tuple(v["escape"]) if v.get("escape") else None)) for v in cv])
            variants = [dict(combo) for combo in itertools.product(*per)]
            if not variants:
                print(f"episode {e}: skipped, an aircraft has no clean single-flight variant", flush=True)
                continue
        n_feas = sum(1 for i in range(len(s.agents)) if f"{e},{i}" not in impossible)
        rows = []
        for var, m in zip(variants, fly(pol, path_cache, s, e, variants, fields, a.continuous)):
            flags = [is_clean(r) for r in m]
            rows.append(dict(steer={str(k): dict(clearance=v[0][0], clear_weight=v[0][1], lookahead=v[1], speed=v[2],
                                                 escape=list(v[3]) if v[3] else None) for k, v in var.items()},
                             target_clean=all(flags[k] for k in ks), feasible_clean=sum(flags[i] for i in range(len(m)) if f"{e},{i}" not in impossible),
                             targets={str(k): m[k] for k in ks}))
            if len(ks) == 1:
                rows[-1].update(rows[-1]["steer"][str(ks[0])])
        good = sorted([r for r in rows if r["target_clean"]], key=lambda r: -r["feasible_clean"])
        best = max(rows, key=lambda r: (r["target_clean"], r["feasible_clean"]))
        results[spec] = dict(episode=e, aircraft=ks[0] if len(ks) == 1 else ks, variants=len(rows), target_clean=len(good),
                             feasible_flights=n_feas, best=best, clean_variants=good)
        print(f"episode {e} {'+'.join(f'KL{k + 1:02d}' for k in ks)}: {len(rows)} variants, all steered clean in {len(good)}; "
              f"best {best['feasible_clean']}/{n_feas} feasible flights clean, steered {best['steer']}, {time.time() - t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(results, open(a.out, "w"), indent=1)
