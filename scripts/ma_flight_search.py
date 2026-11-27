"""Search BlueSky for faster seed-42 multi-agent episodes, and record them as demonstrations (the multi-agent version of
sa_flight_search.py).

Each job flies one whole official seed-42 episode on BlueSky with CPU inference, so every aircraft's flight is judged
together with the other nine. Aircraft in `steer` (default: all ten) pursue the exact shortest route around the
restricted areas at clearance `route_c` NM from decision `route_from` on (planned from the aircraft's position at the
switch, `route_L` NM look-ahead, snapped to the 21 heading candidates, speed index `speed_index`). With `guard_nm` the
network flies an aircraft instead whenever another aircraft, both extrapolated straight for 120 s, comes within
guard_nm of it, for at least `hold` decisions, and its route is re-planned when control returns. Aircraft in `plans`
(ma_joint_plan.py) fly its network-free plan controller instead; aircraft in `acts` (ma_beam_plan.py) fly that list of
candidate indices open loop. `rec_tracks` keeps every aircraft's position at each simulated second (--save-tracks). Every other aircraft
and decision is the network's (`force_speed` replaces the speed of the network's choice). The observation is always
the network's own, so every flight can go into its fine-tuning set.

    python scripts/ma_flight_search.py --jobs runs/ma_search42/jobs.json --out runs/ma_search42/res.jsonl --workers 14
    python scripts/ma_flight_search.py --jobs runs/ma_search42/pick.json --save runs/ma_search42/demos.npz --workers 14
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

KEYS = ("waypoint_reached", "flight_time", "intrusion_events", "intrusion_time", "restricted_area_events",
        "time_in_restricted_area", "sector_exit_events", "time_outside_sector")
OFFS = np.arange(-150.0, 150.1, 15.0)
_CACHE = {}


def _work(args):
    jobs, model, keep = args
    import torch; torch.set_num_threads(1)
    import bluesky as bs
    from atc_agent.geometry import latlon_to_nm
    from atc_agent.ma_env import AtcZooEnv
    from atc_agent.student import StudentPolicy
    from evaluate_ma import materialize_ma
    from planner_bench_ma import Geometry, Pursuit, heading_off
    if model not in _CACHE:                     # scenarios and network once per worker process
        _CACHE.clear(); _CACHE[model] = (materialize_ma(1000, 42), StudentPolicy(model, device="cpu"))
    sc, pol = _CACHE[model]
    out = []
    for j in jobs:
        s = sc[j["ep"]]; g = Geometry(s); c = g.c
        steer = set(j.get("steer", range(len(s.agents)))); rf = j.get("route_from")
        goals = {k: np.array(latlon_to_nm(c, *s.agents[k].goal), float) for k in steer}
        pur, guard = {}, {k: 0 for k in steer}
        plans = {int(k): v for k, v in j.get("plans", {}).items()}       # ma_joint_plan.py: network-free controllers
        for k, v in plans.items():
            st = np.array(latlon_to_nm(c, *s.agents[k].start), float); go = np.array(latlon_to_nm(c, *s.agents[k].goal), float)
            _, r = g.route(st, go, float(v["route_c"]))
            pur[("plan", k)] = Pursuit(np.vstack([r if r is not None else np.array([st, go]), go[None]]), L=float(v["route_L"]))
        env = AtcZooEnv(obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg); env._fixed_scenario = s
        obs, infos = env.reset(seed=None); done_info = {}; step = 0
        O, A, F = {}, [], []
        tracks = np.full((3000, len(s.agents), 2), np.nan, np.float32)
        if j.get("rec_tracks"):
            upd = env._update_metrics
            def _rec(ac, dt=None, _upd=upd, _e=env, _tr=tracks):
                _upd(ac, dt) if dt is not None else _upd(ac)
                n_ = bs.traf.id2idx(ac); t_ = int(round(_e.sim_time)) - 1
                if n_ >= 0 and 0 <= t_ < 3000:
                    _tr[t_, int(ac[2:]) - 1] = latlon_to_nm(c, bs.traf.lat[n_], bs.traf.lon[n_])
            env._update_metrics = _rec
        while env.agents:
            ids = list(env.agents)
            batch = {key: np.stack([obs[i][key] for i in ids]) for key in obs[ids[0]]}
            with torch.no_grad():
                idx = pol.model.logits({key: torch.as_tensor(v, dtype=torch.float32) for key, v in batch.items()}).argmax(1).numpy()
            if j.get("force_speed") is not None:
                idx = (idx // 3) * 3 + int(j["force_speed"])
            if rf is not None and step >= rf:
                n_all = [bs.traf.id2idx(i) for i in ids]
                lat, lon, hdg, tas = (np.asarray(v, float)[n_all] for v in (bs.traf.lat, bs.traf.lon, bs.traf.hdg, bs.traf.tas))
                xy = np.array([latlon_to_nm(c, a_, b_) for a_, b_ in zip(lat, lon)], float).reshape(-1, 2)
                near = np.zeros(len(ids), bool)
                if j.get("guard_nm") and len(ids) > 1:          # straight-line forecast of every pair over the next 120 s
                    v = tas[:, None] / 1852.0 * np.stack([np.cos(np.radians(hdg)), np.sin(np.radians(hdg))], 1)
                    P = xy[:, None, :] + v[:, None, :] * np.arange(0, 121, 10.0)[None, :, None]
                    D = np.linalg.norm(P[:, None] - P[None], axis=3).min(2); np.fill_diagonal(D, np.inf)
                    near = D.min(1) < float(j["guard_nm"])
                for jj, i in enumerate(ids):
                    k = int(i[4:]) - 1
                    if k not in steer:
                        continue
                    guard[k] = int(j.get("hold", 3)) if near[jj] else max(0, guard[k] - 1)
                    if guard[k] > 0:
                        pur.pop(k, None); continue
                    x, y = xy[jj]
                    if k not in pur:
                        _, r = g.route(np.array([x, y]), goals[k], float(j.get("route_c", 0.5)))
                        pur[k] = Pursuit(np.vstack([r if r is not None else np.array([[x, y], goals[k]]), goals[k][None]]),
                                         L=float(j.get("route_L", 3.0)))
                    tx, ty = pur[k].target(x, y)
                    gb = np.degrees(np.arctan2(goals[k][1] - y, goals[k][0] - x))
                    idx[jj] = int(np.argmin(np.abs(OFFS - np.clip(heading_off(tx, ty, x, y, gb), -150, 150)))) * 3 + int(j.get("speed_index", 2))
            for jj, i in enumerate(ids):
                k = int(i[4:]) - 1
                if k not in plans:
                    continue
                v = plans[k]; n = bs.traf.id2idx(i)
                x, y = (float(q) for q in latlon_to_nm(c, bs.traf.lat[n], bs.traf.lon[n]))
                gb = float(bs.tools.geo.kwikqdrdist(bs.traf.lat[n], bs.traf.lon[n], *s.agents[k].goal)[0])
                pu = pur[("plan", k)]; tx, ty = pu.target(x, y)
                if "lat" in v and v["lat"][0] <= step < v["lat"][0] + v["lat"][1]:   # parallel offset of the route
                    q = float(np.clip(pu.s + pu.L, 0, pu.cum[-1])); si_ = min(int(np.searchsorted(pu.cum, q, side="right")) - 1, len(pu.len) - 1)
                    dv = pu.p[si_ + 1] - pu.p[si_]; dsh = float(v["lat"][2]) / max(pu.len[si_], 1e-9)
                    tx, ty = tx - dsh * dv[1], ty + dsh * dv[0]
                off = heading_off(tx, ty, x, y, gb)
                si = int(v["spd"][2]) if "spd" in v and v["spd"][0] <= step < v["spd"][0] + v["spd"][1] else 2
                idx[jj] = int(np.argmin(np.abs(OFFS - np.clip(off, -150, 150)))) * 3 + si
            for jj, i in enumerate(ids):
                q = j.get("acts", {}).get(str(int(i[2:]) - 1))
                if q is not None and step < len(q):
                    idx[jj] = int(q[step])
            if keep:
                for key, v in batch.items():
                    O.setdefault(key, []).append(v.astype(np.float32))
                A.append(idx.astype(np.int64)); F.append(np.asarray([j["ep"] * 10 + int(i[4:]) - 1 for i in ids], np.int64))
            acts = pol.model.to_competition_action(torch.as_tensor(idx), pol.action_cfg).numpy()
            obs, rew, term, trunc, infos = env.step({i: acts[jj] for jj, i in enumerate(ids)}); step += 1
            for i in infos:
                if term.get(i) or trunc.get(i):
                    done_info[i] = infos[i]
        env.close()
        fl = {int(i[4:]) - 1: {key: float(info.get(key, 0.0)) for key in KEYS} for i, info in done_info.items()}
        res = dict(j, flights=[fl[k] for k in sorted(fl)], decisions=step)
        if j.get("rec_tracks"):
            res["_tracks"] = tracks
        if keep:
            res["_obs"] = {key: np.concatenate(v) for key, v in O.items()}; res["_act"] = np.concatenate(A); res["_flight"] = np.concatenate(F)
        out.append(res)
    return out


if __name__ == "__main__":
    from multiprocessing import get_context
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/reference/student_ma_base.pt"); p.add_argument("--jobs", required=True)
    p.add_argument("--out", default=None, help="JSON lines, one per job: the job and its ten flights' metrics")
    p.add_argument("--save", default=None, help="npz of every recorded decision (obs_*, act, flight = episode * 10 + aircraft)")
    p.add_argument("--save-tracks", default=None, help="npz of the rec_tracks jobs' tracks, (second, aircraft, xy NM), key: episode")
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    jobs = json.load(open(a.jobs)); keep = a.save is not None
    slices = [(jobs[i:i + 4], a.model, keep) for i in range(0, len(jobs), 4)]
    t0 = time.time(); res = []
    fo = open(a.out, "w") if a.out else None
    with get_context("spawn").Pool(min(a.workers, len(slices))) as pool:
        for r in pool.imap_unordered(_work, slices):
            res += r
            for x in r:
                if fo: fo.write(json.dumps({k: v for k, v in x.items() if not k.startswith("_")}) + "\n"); fo.flush()
            print(f"  flown {len(res)}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    if a.save_tracks:
        np.savez_compressed(a.save_tracks, **{str(x["ep"]): x["_tracks"] for x in res if "_tracks" in x})
    if keep:
        res.sort(key=lambda x: x["ep"])
        keys = list(res[0]["_obs"].keys())
        pack = {f"obs_{k}": np.concatenate([r["_obs"][k] for r in res]) for k in keys}
        pack.update(act=np.concatenate([r["_act"] for r in res]), flight=np.concatenate([r["_flight"] for r in res]))
        np.savez_compressed(a.save, **pack)
        print(f"saved {a.save}: {len(res)} episodes, {len(pack['act'])} decisions", flush=True)
