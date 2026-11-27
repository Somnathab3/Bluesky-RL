"""Fly route-search solutions on BlueSky and record them as multi-agent demonstrations.

Each job is one seed-42 episode: aircraft k follows the free-space route with the look-ahead controller of
scripts/ma_route_search.py (snapped to the 63 candidate actions), every other aircraft is flown by the submitted
network. Writes <out>_w0.npz (obs_*, act, flight = episode * 10 + aircraft) and <out>_flights.csv, the format of
scripts/record_ma_bluesky.py, so build_ma_mixed_demos.py can use it.

    python scripts/ma_route_record.py --jobs runs/unsolved_ma/jobs.json --out runs/demos/ma_route
"""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch

PRED_TURN_K = None          # --turn-k: the tracker's prediction only (BlueSky itself is never changed)


def predict(x, y, hdg, cas, gb, off, vt, secs=10):
    """FastSim kinematics of one aircraft, vectorised over candidates: x north / y east in NM, headings in degrees."""
    from atc_agent.dynamics import TURN_K as _K
    from atc_agent.fastsim import ACCEL, DECEL, TAS_OVER_CAS
    TURN_K = PRED_TURN_K or _K
    tgt = (gb + off) % 360.0
    for _ in range(secs):
        tas = cas * TAS_OVER_CAS; ceil = TURN_K / np.maximum(tas, 1.0) / 10.0
        hdg = (hdg + np.clip((tgt - hdg + 180.0) % 360.0 - 180.0, -ceil, ceil)) % 360.0
        cas = cas + np.clip(vt - cas, -DECEL, ACCEL)
        x = x + tas * np.cos(np.radians(hdg)) / 1852.0; y = y + tas * np.sin(np.radians(hdg)) / 1852.0
    return x, y, hdg, cas


def track_action(x, y, hdg, cas, gb, goal, ref1, ref2):
    """Candidate index whose next two decisions (best follow-up) end closest to the reference track."""
    VT = np.array([120.0, 150.0, 163.0])
    off = np.repeat(OFFS_ALL, 3); vt = np.tile(VT, len(OFFS_ALL))
    x1, y1, h1, c1 = predict(np.full(63, x), np.full(63, y), np.full(63, hdg), np.full(63, cas), gb, off, vt)
    d1 = np.hypot(x1 - ref1[0], y1 - ref1[1])
    gb1 = np.degrees(np.arctan2(goal[1] - y1, goal[0] - x1))
    x2, y2, _, _ = predict(np.repeat(x1, 63), np.repeat(y1, 63), np.repeat(h1, 63), np.repeat(c1, 63), np.repeat(gb1, 63),
                           np.tile(off, 63), np.tile(vt, 63))
    d2 = np.hypot(x2 - ref2[0], y2 - ref2[1]).reshape(63, 63).min(1)
    return int(np.argmin(d1 + d2))


OFFS_ALL = np.arange(-150.0, 150.1, 15.0)

METRIC_KEYS = ("waypoint_reached", "flight_time", "intrusion_events", "intrusion_time", "restricted_area_events",
               "time_in_restricted_area", "sector_exit_events", "time_outside_sector")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", default="models/ma_final.pt")
    p.add_argument("--jobs", required=True); p.add_argument("--out", required=True)
    p.add_argument("--turn-k", type=float, default=None, help="turn constant for the tracker's prediction (BlueSky ~2621)")
    p.add_argument("--open-loop", action="store_true", help="replay a beam result's actions instead of tracking its reference path")
    p.add_argument("--impossible", default=None, help="JSON list of 'episode,aircraft' keys excluded from the feasible count")
    a = p.parse_args()
    PRED_TURN_K = a.turn_k
    import bluesky as bs
    from atc_agent.geometry import HazardField, Polygon2D, latlon_to_nm
    from atc_agent.ma_env import AtcZooEnv
    from atc_agent.student import StudentPolicy
    from evaluate_ma import materialize_ma
    from ma_route_search import Field
    torch.set_num_threads(2)
    pol = StudentPolicy(a.model, device="cpu"); sc = materialize_ma(1000, 42)
    OFFS = np.arange(-150.0, 150.1, 15.0)
    O, A, F, J, rows = {}, [], [], [], []
    impossible = set(json.load(open(a.impossible))) if a.impossible else set()
    for jn, job in enumerate(json.load(open(a.jobs))):
        e = int(job["episode"]); s = sc[e]; c = np.asarray(s.center, float)
        # steer: aircraft -> route variant {clearance, clear_weight, lookahead, speed} or {"actions": [candidate index per decision]}
        steer = {int(kk): v for kk, v in job["steer"].items()} if "steer" in job else {int(job["aircraft"]): job}
        for kk, v in job.get("routes", {}).items():
            steer[int(kk)] = v
        hz = HazardField(c, [Polygon2D.from_latlon(c, o.vertices) for o in s.obstacles], Polygon2D.from_latlon(c, s.sector), 5.0)
        ctrl = {}
        for k, v in steer.items():
            ag = s.agents[k]; goal = np.array(latlon_to_nm(c, *ag.goal))
            if "track" in v and not a.open_loop:
                ctrl[k] = ("track", v["track"], goal)
            elif "actions" in v:
                ctrl[k] = ("actions", v["actions"], goal)
            elif "orbit" in v:
                ctrl[k] = ("orbit", v, goal)
            elif "direct_from" in v:
                ctrl[k] = ("direct", v, goal)
            elif "no_slow" in v:
                ctrl[k] = ("noslow", v, goal)
            else:
                hz_k = hz
                if v.get("enter_goal_area"):                  # route around every area except the one holding the goal
                    polys = [Polygon2D.from_latlon(c, o.vertices) for o in s.obstacles]
                    hz_k = HazardField(c, [P for P in polys if not P.contains(goal[0], goal[1])], Polygon2D.from_latlon(c, s.sector), 5.0)
                ctrl[k] = ("route", Field(hz_k, latlon_to_nm(c, *ag.start), goal, float(v["clearance"]), float(v.get("clear_weight", 0.0)), cap=v.get("approach_nm")), goal, v)
        env = AtcZooEnv(obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg); env._fixed_scenario = s
        obs, infos = env.reset(seed=None); done_info = {}; step = 0
        while env.agents:
            ids = list(env.agents)
            batch = {key: np.stack([obs[i][key] for i in ids]) for key in obs[ids[0]]}
            with torch.no_grad():
                idx = pol.model.logits({key: torch.as_tensor(v, dtype=torch.float32) for key, v in batch.items()}).argmax(1).numpy()
            for j, i in enumerate(ids):
                k = int(i[4:]) - 1
                if k not in ctrl:
                    continue
                if ctrl[k][0] == "actions":
                    if step < len(ctrl[k][1]):
                        idx[j] = int(ctrl[k][1][step])
                    continue
                if ctrl[k][0] == "noslow":                    # the network's heading, nominal speed instead of slow, first n decisions
                    if step < int(ctrl[k][1]["no_slow"]) and idx[j] % 3 == 0:
                        idx[j] += int(ctrl[k][1].get("speed_index", 1))
                    continue
                if ctrl[k][0] == "direct":                    # the network flies, then straight to the goal from decision k
                    v = ctrl[k][1]
                    if step >= int(v["direct_from"]):
                        idx[j] = int(np.argmin(np.abs(OFFS))) * 3 + int(v.get("speed_index", 1))
                    continue
                if ctrl[k][0] == "orbit":                     # circle near the spawn point, then the network flies
                    v = ctrl[k][1]
                    if step < int(v["orbit"]):
                        n = bs.traf.id2idx(i)
                        gb = float(bs.tools.geo.kwikqdrdist(bs.traf.lat[n], bs.traf.lon[n], s.agents[k].goal[0], s.agents[k].goal[1])[0])
                        want = (float(bs.traf.hdg[n]) + 90.0 * float(v.get("dir", 1)) - gb + 180.0) % 360.0 - 180.0
                        oi = int(np.argmin(np.abs(OFFS - want))); idx[j] = oi * 3 + int(v.get("speed_index", 0))
                    continue
                if ctrl[k][0] == "track":
                    _, tr, goal = ctrl[k]; n = bs.traf.id2idx(i)
                    x, y = latlon_to_nm(c, bs.traf.lat[n], bs.traf.lon[n])
                    gb = float(bs.tools.geo.kwikqdrdist(bs.traf.lat[n], bs.traf.lon[n], s.agents[k].goal[0], s.agents[k].goal[1])[0])
                    r1 = tr[min(step, len(tr) - 1)]; r2 = tr[min(step + 1, len(tr) - 1)]
                    idx[j] = track_action(float(x), float(y), float(bs.traf.hdg[n]), float(bs.traf.cas[n]), gb, goal, r1, r2)
                    if os.environ.get("TRACK_DEBUG"):
                        ref0 = tr[step - 1] if 0 < step <= len(tr) else tr[0]
                        print(f"  t {step * 10:5d}s off-track {np.hypot(x - ref0[0], y - ref0[1]):5.2f} NM, clearance "
                              f"{float(hz.obstacle_clearance(np.array([x]), np.array([y]))[0]):5.2f}, hdg {float(bs.traf.hdg[n]):6.1f}, cas {float(bs.traf.cas[n]):5.1f}, action {idx[j]}")
                    continue
                _, field, goal, v = ctrl[k]
                if step < int(v.get("route_from", 0)):       # the network flies until then
                    continue
                if step < len(v.get("opening", [])):         # fixed candidate actions right after spawn, then the route
                    idx[j] = int(v["opening"][step])
                    continue
                n = bs.traf.id2idx(i); x, y = latlon_to_nm(c, bs.traf.lat[n], bs.traf.lon[n])
                if v.get("approach_nm") and np.hypot(x - goal[0], y - goal[1]) <= float(v["approach_nm"]) + float(v.get("direct_pad", 0.5)):
                    idx[j] = int(np.argmin(np.abs(OFFS))) * 3 + int(round(float(v["speed"]))) + 1   # at the area edge: straight in, one entry
                    continue
                tx, ty = field.lookahead(float(x), float(y), float(v["lookahead"]))
                want = np.degrees(np.arctan2(ty - y, tx - x)); gb = np.degrees(np.arctan2(goal[1] - y, goal[0] - x))
                off = float(np.clip(((want - gb + 180) % 360) - 180, -150, 150))
                oi = int(np.argmin(np.abs(OFFS - off))); si = int(round(float(v["speed"]))) + 1      # speed index: slow, nominal, fast
                idx[j] = oi * 3 + si
            acts = pol.model.to_competition_action(torch.as_tensor(idx), pol.action_cfg).numpy()
            for key, v in batch.items():
                O.setdefault(key, []).append(v.astype(np.float32))
            A.append(idx.astype(np.int64)); F.append(np.asarray([e * 10 + int(i[4:]) - 1 for i in ids], np.int64)); J.append(np.full(len(ids), jn, np.int64))
            obs, rew, term, trunc, infos = env.step({i: acts[j] for j, i in enumerate(ids)}); step += 1
            for i in infos:
                if term.get(i) or trunc.get(i):
                    done_info[i] = infos[i]
        env.close()
        mine = []
        for i, info in done_info.items():
            mine.append({"job": jn, "episode": e, "agent_id": i, "flight": e * 10 + int(i[4:]) - 1, "routed": int(i[4:]) - 1 in steer,
                         **{key: float(info.get(key, 0.0)) for key in METRIC_KEYS}})
        rows += mine
        clean = {int(r["agent_id"][4:]) - 1: r["waypoint_reached"] > 0.5 and r["intrusion_events"] == 0 and r["restricted_area_events"] == 0
                 and r["sector_exit_events"] == 0 for r in mine}
        feas = [k for k in clean if f"{e},{k}" not in impossible]
        print(f"job {jn} episode {e}: steered {' '.join(f'KL{k + 1:02d}' + ('=CLEAN' if clean.get(k) else '=not clean') for k in sorted(steer))}; "
              f"feasible flights clean {sum(clean[k] for k in feas)}/{len(feas)}, not clean: {sorted(f'KL{k + 1:02d}' for k in feas if not clean[k])}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(f"{a.out}_w0.npz", **{f"obs_{key}": np.concatenate(v) for key, v in O.items()}, act=np.concatenate(A), flight=np.concatenate(F), job=np.concatenate(J))
    pd.DataFrame(rows).to_csv(f"{a.out}_flights.csv", index=False)
    print("saved", a.out)
