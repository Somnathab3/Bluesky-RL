"""Fewer restricted-area events and seconds for one aircraft of a multi-agent seed-42 episode, flown in BlueSky.

The other nine aircraft fly their library actions open loop (nothing reacts, so their tracks are exact). At scheduled decisions the chosen
aircraft's remaining flight is re-planned from its true BlueSky state with the area-seconds beam (sa_beam_area.search), so the
plan does not drift from the flight. Writes the ten action lists as a ma_flight_search.py job.

    python scripts/ma_staged_area.py --lib runs/ctde/lib3.npz --flights 986:2:2 584:9:1 --out runs/ma42/area_jobs.json   # episode:aircraft:events allowed
"""
import argparse, json, os, sys, time, types
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch, shapely

SCHED = {0, 2, 4, 6, 8, 10, 13, 16, 20, 25} | set(range(30, 300, 10))
KEYS = ("waypoint_reached", "flight_time", "intrusion_events", "intrusion_time", "restricted_area_events", "time_in_restricted_area",
        "sector_exit_events", "time_outside_sector")


def fly(env_args, s, acts, target=None, plan=None):
    """One BlueSky episode: the aircraft in acts open loop; target replans. -> (metrics per aircraft, tracks (3000, 10, 2), actions flown)."""
    import bluesky as bs
    from atc_agent.geometry import latlon_to_nm
    from atc_agent.ma_env import AtcZooEnv
    pol = env_args; env = AtcZooEnv(obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg); env._fixed_scenario = s
    env.reset(seed=None); c = np.asarray(s.center, float); tr = np.full((3000, 10, 2), np.nan, np.float32); done = {}; n = 0
    upd = env._update_metrics; flown = {k: [] for k in range(10)}

    def rec(ac, dt=None):
        upd(ac, dt); i = bs.traf.id2idx(ac); t = int(round(env.sim_time)) - 1
        if i >= 0 and 0 <= t < 3000:
            tr[t, int(ac[2:]) - 1] = latlon_to_nm(c, bs.traf.lat[i], bs.traf.lon[i])
    env._update_metrics = rec
    while env.agents:
        idx = []
        for ac in env.agents:
            k = int(ac[2:]) - 1
            if k == target:
                a = plan(env, ac, n)
            else:
                a = acts[k][n] if n < len(acts[k]) else 31
            idx.append(int(a)); flown[k].append(int(a))
        ids = list(env.agents); A = pol.model.to_competition_action(torch.as_tensor(idx), pol.action_cfg).numpy()
        _, _, te, tu, info = env.step({i: A[j] for j, i in enumerate(ids)}); n += 1
        for i in info:
            if te.get(i) or tu.get(i):
                done[i] = info[i]
    env.close()
    return {int(i[2:]) - 1: {k: float(m.get(k, 0.0)) for k in KEYS} for i, m in done.items()}, tr, flown


if __name__ == "__main__":
    from atc_agent.geometry import latlon_to_nm
    from atc_agent.student import StudentPolicy
    from evaluate_ma import materialize_ma
    from ma_beam_plan import library_actions
    from planner_bench_ma import Geometry
    from sa_beam_area import search
    import bluesky as bs
    p = argparse.ArgumentParser(); p.add_argument("--lib", required=True); p.add_argument("--flights", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--weight", type=float, default=20.0); p.add_argument("--margin", type=float, default=0.1); p.add_argument("--model", default="models/reference/student_ma_base.pt")
    a = p.parse_args(); pol = StudentPolicy(a.model, device="cpu"); lib = library_actions(a.lib); sc = materialize_ma(1000, 42); out = []; t0 = time.time()
    for spec in a.flights:
        e, k, K = map(int, spec.split(":")); s = sc[e]; g = Geometry(s); prev = next((o for o in out if o["ep"] == e), None)
        acts = {q: (prev["acts"][str(q)] if prev else lib[e * 10 + q].tolist()) for q in range(10)}
        base, tr, _ = fly(pol, s, acts); I = tr[:, [q for q in range(10) if q != k]]
        par = types.SimpleNamespace(agent=k, no_slow_first=4, device="cuda", beam=2000, verbose=False, sep_margin=0.3, sector_margin=0.05, max_events=0,
                                    area_events=K, area_weight=a.weight, dedup_nm=0.5, field_clear=0.0, start=None)
        rest = []

        def plan(env, ac, n):
            global rest
            if n in SCHED or not rest:
                i = bs.traf.id2idx(ac); m = env.metrics[ac]; pt = shapely.points(np.array(latlon_to_nm(g.c, bs.traf.lat[i], bs.traf.lon[i])))
                par.start = None if n == 0 else dict(n=n, lat=float(bs.traf.lat[i]), lon=float(bs.traf.lon[i]), hdg=float(bs.traf.hdg[i]), cas=float(bs.traf.tas[i]),
                                                     asec=float(m["time_in_restricted_area"]), aev=int(m["restricted_area_events"]), ain=[bool(o.covers(pt)) for o in g.obst])
                for mg in (a.margin, a.margin / 2, 0.02):
                    par.area_margin = mg; q = search(s, I, None, None, None, par, "cuda")
                    if q:
                        rest = list(min(q, key=lambda b: b[0])[3]); break
            return rest.pop(0) if rest else 31
        res, _, flown = fly(pol, s, acts, target=k, plan=plan)
        worse = [q for q in range(10) if q != k and any(res[q][m] > base[q][m] + 1e-6 for m in KEYS[2:])]
        f = lambda m: (int(m["restricted_area_events"]), m["time_in_restricted_area"], m["flight_time"], int(m["waypoint_reached"]), int(m["intrusion_events"]))
        print(f"ep {e} KL{k + 1}: (events, area s, time, goal, intr) {f(base[k])} -> {f(res[k])}; others worse {worse}  [{time.time() - t0:.0f}s]", flush=True)
        out = [o for o in out if o["ep"] != e] + [dict(ep=e, tag="area", steer=[], acts={str(q): flown[q] for q in range(10)}, flights=[res[q] for q in range(10)])]
        json.dump(out, open(a.out, "w"))
