"""Search BlueSky for better seed-42 single-agent flights on chosen episodes, and record them as demonstrations.

Each job flies one official seed-42 episode on BlueSky with CPU inference. The decisions come from, in order:
a forced opening (`prefix`, candidate indices), a direct-to-goal tail (`direct_from`: from that decision on, heading
offset 0 at speed index `speed_index`), a route-following tail (`route_from`: from that decision on, pursue the exact
shortest route around the restricted areas at clearance `route_c` NM, re-planned from the aircraft's position at the
switch, 3 NM look-ahead, snapped to the network's heading candidates, speed index `speed_index`; with `guard_nm` the
network flies instead whenever an intruder, both extrapolated straight for 120 s, comes within guard_nm, for at
least `hold` decisions, and the route is re-planned when control returns), a source checkpoint (`src`), otherwise the current network; `force_speed`
replaces the speed of the network's (or source's) choice. The observation
is always built for the current network, so every flight can be appended to its fine-tuning set.

    python scripts/sa_flight_search.py --jobs runs/sa_search/jobs.json --out runs/sa_search/res.jsonl --workers 12
    python scripts/sa_flight_search.py --jobs runs/sa_search/pick.json --save runs/demos/sa_fix.npz --workers 5
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

KEYS = ("waypoint_reached", "flight_time", "intrusion_events", "intrusion_time", "restricted_area_events",
        "time_in_restricted_area", "sector_exit_events", "time_outside_sector")


_CACHE = {}


def _guarded(j, bs, latlon_to_nm, scen, guard):
    """True while the network must fly: an intruder within guard_nm over the next 120 s (straight-line forecast of
    both aircraft at their current velocity), held for at least `hold` decisions. guard is a one-element counter."""
    g_nm = j.get("guard_nm")
    if not g_nm:
        return False
    c = np.asarray(scen.center, float)
    lat, lon, hdg, tas = (np.asarray(v, float) for v in (bs.traf.lat, bs.traf.lon, bs.traf.hdg, bs.traf.tas))
    xy = np.array([latlon_to_nm(c, a, b) for a, b in zip(lat, lon)], float)
    v = tas[:, None] / 1852.0 * np.stack([np.cos(np.radians(hdg)), np.sin(np.radians(hdg))], 1)   # NM/s, x north
    me = bs.traf.id2idx("KL001"); t = np.arange(0, 121, 10.0)
    others = [i for i in range(len(lat)) if i != me]
    near = False
    if others:
        P = xy[:, None, :] + v[:, None, :] * t[None, :, None]                                     # (n, T, 2)
        near = bool((np.linalg.norm(P[others] - P[me][None], axis=2).min() < float(g_nm)))
    guard[0] = int(j.get("hold", 3)) if near else max(0, guard[0] - 1)
    return guard[0] > 0


def _work(args):
    jobs, model, keep = args
    import torch; torch.set_num_threads(1)
    from atc_agent.config import ReplayConfig
    from atc_agent.evaluation import materialize
    from atc_agent.student import StudentPolicy
    if model not in _CACHE:                     # scenarios and networks once per worker process
        _CACHE.clear(); _CACHE[model] = (materialize(1000, 42, 10, 5)[0], StudentPolicy(model, device="cpu"), {})
    sc, cur, pols = _CACHE[model]
    import bluesky as bs
    from atc_agent.geometry import latlon_to_nm
    from planner_bench_ma import Geometry, Pursuit, heading_off
    offs = cur.model.offsets.numpy()
    zero = int(np.argmin(np.abs(cur.model.offsets.numpy()))); S = cur.model.S
    out = []
    for j in jobs:
        src = None
        if j.get("src"):
            if j["src"] not in pols:
                pols[j["src"]] = StudentPolicy(j["src"], device="cpu")
                assert pols[j["src"]].obs_cfg == cur.obs_cfg, f"{j['src']} has a different observation"
            src = pols[j["src"]]
        env = cur.make_env(replay_cfg=ReplayConfig(enabled=False, skip_doomed=False))
        u = env.unwrapped; u._fixed_scenario = sc[j["ep"]]
        obs, _ = env.reset(); done = False; k = 0
        plan = j.get("plan"); intr = []
        if plan is not None:                 # sa_joint_plan.py: network-free plan controller (ma_joint_plan.simulate)
            g0 = Geometry(sc[j["ep"]]); ag = sc[j["ep"]].agents[0]
            st = np.array(latlon_to_nm(g0.c, *ag.start), float); go = np.array(latlon_to_nm(g0.c, *ag.goal), float)
            _, r = g0.route(st, go, float(plan["route_c"]))
            ppur = Pursuit(np.vstack([r if r is not None else np.array([st, go]), go[None]]), L=float(plan["route_L"]))
        if j.get("rec_intr"):                # every simulated second: the intruders' positions (NM), NaN once deleted
            c0 = np.asarray(sc[j["ep"]].center, float); upd = u._update_metrics
            def _rec(ac, _upd=upd):
                _upd(ac)
                row = []
                for iid in u.intruder_ids:
                    n_ = bs.traf.id2idx(iid)
                    row.append(latlon_to_nm(c0, bs.traf.lat[n_], bs.traf.lon[n_]) if n_ >= 0 else (np.nan, np.nan))
                intr.append(np.asarray(row, float))
            u._update_metrics = _rec
        prefix = j.get("prefix", []); df = j.get("direct_from"); rf = j.get("route_from"); pur = None; guard = [0]
        O, A, Rw, NO, D = [], [], [], [], []
        acts, sep = [], []                   # with "trace": every decision's candidate and min intruder distance (NM)
        while not done:
            if k < len(prefix):
                idx = int(prefix[k])
            elif df is not None and k >= df:
                idx = zero * S + int(j.get("speed_index", 2))
            elif plan is not None:
                ai = bs.traf.id2idx("KL001")
                x, y = (float(v) for v in latlon_to_nm(g0.c, bs.traf.lat[ai], bs.traf.lon[ai]))
                gb = float(bs.tools.geo.kwikqdrdist(bs.traf.lat[ai], bs.traf.lon[ai], *ag.goal)[0])
                tx, ty = ppur.target(x, y)
                if "lat" in plan and plan["lat"][0] <= k < plan["lat"][0] + plan["lat"][1]:      # parallel offset of the route
                    q = float(np.clip(ppur.s + ppur.L, 0, ppur.cum[-1])); si_ = min(int(np.searchsorted(ppur.cum, q, side="right")) - 1, len(ppur.len) - 1)
                    dv = ppur.p[si_ + 1] - ppur.p[si_]; dsh = float(plan["lat"][2]) / max(ppur.len[si_], 1e-9)
                    tx, ty = tx - dsh * dv[1], ty + dsh * dv[0]
                si = int(plan["spd"][2]) if "spd" in plan and plan["spd"][0] <= k < plan["spd"][0] + plan["spd"][1] else 2
                idx = int(np.argmin(np.abs(offs - np.clip(heading_off(tx, ty, x, y, gb), -150, 150)))) * S + si
            elif rf is not None and k >= rf and not _guarded(j, bs, latlon_to_nm, sc[j["ep"]], guard):
                g = Geometry(sc[j["ep"]]); ai = bs.traf.id2idx("KL001")
                x, y = (float(v) for v in latlon_to_nm(g.c, bs.traf.lat[ai], bs.traf.lon[ai]))
                if pur is None:
                    go = np.array(latlon_to_nm(g.c, u.goal_lat, u.goal_lon), float)
                    _, r = g.route(np.array([x, y]), go, float(j.get("route_c", 0.5)))
                    pur = Pursuit(np.vstack([r if r is not None else np.array([[x, y], go]), go[None]]), L=float(j.get("route_L", 3.0)))
                tx, ty = pur.target(x, y)
                off = heading_off(tx, ty, x, y, u._goal_bearing(ai))
                idx = int(np.argmin(np.abs(offs - np.clip(off, -150, 150)))) * S + int(j.get("speed_index", 2))
            else:
                if rf is not None and k >= rf:
                    pur = None
                o = {key: torch.as_tensor(np.asarray(v, dtype=np.float32))[None] for key, v in obs.items()}
                with torch.no_grad():
                    idx = int((src or cur).model.logits(o).argmax(dim=1)[0])
                if j.get("force_speed") is not None:   # keep the chosen heading, override the speed
                    idx = (idx // S) * S + int(j["force_speed"])
            if j.get("trace"):
                acts.append(idx); c0 = np.asarray(sc[j["ep"]].center, float); me = bs.traf.id2idx("KL001")
                pts = np.array([latlon_to_nm(c0, la, lo) for la, lo in zip(bs.traf.lat, bs.traf.lon)], float)
                d_ = [np.hypot(*(pts[i] - pts[me])) for i in range(len(pts)) if i != me]
                sep.append(round(float(min(d_)), 2) if d_ else 99.0)
            a = cur.model.to_competition_action(torch.tensor([idx]), cur.action_cfg).numpy()[0]
            nobs, r, te, tr, info = env.step(a); done = te or tr
            if keep:
                O.append(obs); A.append(idx); Rw.append(float(r)); NO.append(nobs); D.append(float(te))
            obs = nobs; k += 1
        m = u.metrics[next(iter(u.metrics))]
        res = dict(j, **{key: float(m[key]) for key in KEYS if key in m}, decisions=k)
        if j.get("trace"):
            res.update(acts=acts, sep=sep)
        env.close()
        if intr:
            res["_intr"] = np.stack(intr).astype(np.float32)
        if keep:
            res["_obs"] = {key: np.stack([o[key] for o in O]).astype(np.float32) for key in O[0]}
            res["_next"] = {key: np.stack([o[key] for o in NO]).astype(np.float32) for key in NO[0]}
            res["_act"] = np.asarray(A, np.int64); res["_rew"] = np.asarray(Rw, np.float32); res["_done"] = np.asarray(D, np.float32)
        out.append(res)
    return out


if __name__ == "__main__":
    from multiprocessing import get_context
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/sa_final.pt"); p.add_argument("--jobs", required=True)
    p.add_argument("--out", default=None, help="JSON lines of per-job metrics")
    p.add_argument("--save", default=None, help="npz of the recorded flights (one per job)")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--save-intr", default=None, help="npz of the intruder tracks of rec_intr jobs (key: episode)")
    a = p.parse_args()
    jobs = json.load(open(a.jobs)); keep = a.save is not None
    # one slice per episode (jobs kept in episode order), so results stream to --out episode by episode
    by_ep = {}
    for j in jobs:
        by_ep.setdefault(j["ep"], []).append(j)
    slices = [(v, a.model, keep) for v in by_ep.values()]
    t0 = time.time(); res = []
    fo = open(a.out, "w") if a.out else None
    with get_context("spawn").Pool(min(a.workers, len(slices))) as pool:
        for r in pool.imap_unordered(_work, slices):
            res += r
            for x in r:
                line = {k: v for k, v in x.items() if not k.startswith("_")}
                if fo: fo.write(json.dumps(line) + "\n"); fo.flush()
            print(f"  flown {len(res)}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    for x in sorted(res, key=lambda x: (x["ep"], -x["waypoint_reached"], x["intrusion_events"], x["restricted_area_events"]))[:40]:
        print({k: v for k, v in x.items() if not k.startswith("_") and k != "prefix"})
    if a.save_intr:
        np.savez_compressed(a.save_intr, **{str(x["ep"]): x["_intr"] for x in res if "_intr" in x})
    if keep:
        keys = list(res[0]["_obs"].keys())
        pack = {f"obs_{k}": np.concatenate([r["_obs"][k] for r in res]) for k in keys}
        pack.update({f"next_obs_{k}": np.concatenate([r["_next"][k] for r in res]) for k in keys})
        pack.update(act=np.concatenate([r["_act"] for r in res]), rew=np.concatenate([r["_rew"] for r in res]),
                    done=np.concatenate([r["_done"] for r in res]),
                    scenario=np.concatenate([np.full(len(r["_act"]), r["ep"]) for r in res]))
        np.savez_compressed(a.save, **pack)
        print(f"saved {a.save}: {len(res)} flights, {len(pack['act'])} decisions", flush=True)
