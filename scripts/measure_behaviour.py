"""Measure three behaviours on BlueSky flights: heading zigzags, stalls next to restricted areas, late reactions to traffic.

Flies seed-42 episodes with the curriculum-RL entry (legacy TQC, run-time margins as submitted), the final SA network and
the final MA network, recording every aircraft every 10 s decision, and checks each flight's metrics against the
official result file (so the flights are the submitted ones).

    python scripts/measure_behaviour.py --kind legacy_sa --episodes 200 --out results/behaviour/legacy_sa.csv
    python scripts/measure_behaviour.py --kind sa --episodes 200 --out results/behaviour/sa.csv
    python scripts/measure_behaviour.py --kind ma --episodes 100 --out results/behaviour/ma.csv

Definitions (per controlled flight, 10 s decisions):
All quantities are the aircraft's actual BlueSky state (heading, ground speed, position) read every 10 s, after the
simulator's own turn dynamics; nothing is taken from the network's outputs.
  turn          a 10 s step whose heading change (wrapped to +-180 deg) is >= 10 deg.
  reversals     a turn followed within 60 s by a turn the other way. This includes a correct avoid-and-return.
  oscillations  runs of >= 3 turns that alternate direction (L-R-L or R-L-R), each within 30 s of the previous one;
                counted once per run. An avoid-and-return is two turns and does not count. osc_s: seconds inside such
                runs; swing_deg: median size of their turns.
  hdg           the heading series itself (deg, every 10 s), so the definitions can be re-checked without re-flying.
  stall_s       seconds within 5 NM of a restricted area (or inside) while the distance to the goal fell by < 1 NM over the
                previous 60 s (cruise covers 3.9-5.3 NM in 60 s).
  conflicts     onsets of a predicted conflict with another aircraft: straight-line closest approach < 5 NM within 120 s,
                currently separated. For each: lead_s = predicted time to closest approach left when the aircraft first
                changes heading by >= 15 deg or speed by >= 10 m/s (0 if it does not before the closest approach), and
                los = separation lost within the predicted closest approach + 30 s.
"""
from __future__ import annotations
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

NM = 1852.0
OFFICIAL = {"legacy_sa": "legacy_rl/results/official_sa_seed42_760.csv", "sa": "results/official_sa_seed42.csv",
            "ma": "results/official_ma_seed42.csv"}
LEGACY_MARGINS = dict(obs_m=2.0 * NM, traffic_m=1.0 * NM, sector_m=6.0 * NM, cone_nm=2.0, tpz_s=0.0)


def wrap(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def snapshot(center):
    """Every aircraft now: id -> (north NM, east NM, heading deg, ground speed m/s, lat, lon)."""
    import bluesky as bs
    from atc_agent.geometry import latlon_to_nm
    x, y = latlon_to_nm(center, np.asarray(bs.traf.lat), np.asarray(bs.traf.lon))
    return {i: (float(a), float(b), float(h), float(g), float(la), float(lo))
            for i, a, b, h, g, la, lo in zip(bs.traf.id, x, y, bs.traf.hdg, bs.traf.gs, bs.traf.lat, bs.traf.lon)}


def sep_nm(p, q):
    """Separation exactly as the official metric measures it (core.tools.kwikqdrdist on lat/lon)."""
    from core.tools import kwikqdrdist
    return float(kwikqdrdist(p[4], p[5], q[4], q[5])[1])


def _fly(kind, items):
    import torch; torch.set_num_threads(1)
    from atc_agent.geometry import latlon_to_nm
    out = []
    if kind == "legacy_sa":
        sys.path[:0] = [str(ROOT / "legacy_rl"), str(ROOT)]
        from competition_entry.env import make_sa_env
        from competition_entry.policy import load_final_policy
        from competition_agent.inference.hazard_margin import inflate
        bundle = load_final_policy("sa", apply_margins=False); env = make_sa_env()
        act = lambda o, a: bundle.act(inflate(o, **LEGACY_MARGINS), deterministic=True)
    else:
        from atc_agent.student import StudentPolicy
        from atc_agent.config import ReplayConfig
        pol = StudentPolicy(str(ROOT / ("models/sa_final.pt" if kind == "sa" else "models/ma_final.pt")), device="cpu")
        if kind == "sa":
            env = pol.make_env(replay_cfg=ReplayConfig(enabled=False, skip_doomed=False))
        else:
            from atc_agent.ma_env import AtcZooEnv
            env = AtcZooEnv(obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg)
        act = lambda o, a: pol.act(o)
    for ep, sc in items:
        c = sc.center
        areas = [np.c_[latlon_to_nm(c, np.asarray(o.vertices, float)[:, 0], np.asarray(o.vertices, float)[:, 1])] for o in sc.obstacles]
        frames, infos = [], {}
        if kind == "ma":
            env._fixed_scenario = sc; obs, _ = env.reset(seed=None)
            goals = {a: tuple(np.ravel(latlon_to_nm(c, *env._goal[a]))) for a in env.agents}
            own = lambda: set(env.agents)
            frames.append((snapshot(c), own()))
            while env.agents:
                acts = {a: act(obs[a], a) for a in env.agents}
                obs, _, term, trunc, inf = env.step(acts)
                for a in inf:
                    if term.get(a) or trunc.get(a): infos[a] = inf[a]
                frames.append((snapshot(c), own()))
        else:
            env.unwrapped._fixed_scenario = sc; obs, _ = env.reset()
            goals = {"KL001": tuple(np.ravel(latlon_to_nm(c, *sc.agents[0].goal)))}
            frames.append((snapshot(c), {"KL001"})); done = False
            while not done:
                obs, _, term, trunc, info = env.step(act(obs, "KL001")); done = term or trunc
                frames.append((snapshot(c), set() if done else {"KL001"}))
            infos["KL001"] = info
        for a, info in infos.items():
            out.append(dict(episode=ep, agent_id=a, **flight_metrics(a, frames, goals[a], areas),
                            **{k: float(info[k]) for k in ("waypoint_reached", "flight_time", "intrusion_events",
                                                           "restricted_area_events", "sector_exit_events")}))
    env.close()
    return out


def area_distance(p, areas):
    from shapely.geometry import Point, Polygon
    pt = Point(p)
    return min((Polygon(a).distance(pt) for a in areas), default=np.inf)


def turn_stats(hdg, deg=10.0):
    """(reversals, oscillations, seconds oscillating, median swing deg) of a heading series sampled every 10 s.

    Seconds oscillating: from the first to the last turn of each oscillation run, plus the 10 s of the last step."""
    dh = wrap(np.diff(hdg)); turns = [(k, np.sign(d), abs(d)) for k, d in enumerate(dh) if abs(d) >= deg]
    rev = sum(1 for (k1, s1, _), (k2, s2, _) in zip(turns, turns[1:]) if s1 != s2 and k2 - k1 <= 6)
    osc, secs, swings, start = 0, 0, [], 0
    for i in range(1, len(turns) + 1):
        alt = i < len(turns) and turns[i][1] != turns[i - 1][1] and turns[i][0] - turns[i - 1][0] <= 3
        if not alt:                                          # run turns[start:i] has ended
            if i - start >= 3:
                osc += 1; secs += 10 * (turns[i - 1][0] - turns[start][0] + 1); swings += [t[2] for t in turns[start:i]]
            start = i
    return rev, osc, secs, (float(np.median(swings)) if swings else np.nan)


# self-check: avoid-and-return is a reversal but not an oscillation; L-R-L inside 30 s is one 30 s oscillation
assert turn_stats([0, 30, 30, 0])[:3] == (1, 0, 0)
assert turn_stats([0, 20, 0, 20, 20]) == (2, 1, 30, 20.0)


def flight_metrics(a, frames, goal, areas):
    T = [k for k, (s, act) in enumerate(frames) if a in s and (k == 0 or a in frames[k - 1][1])]
    S = np.array([frames[k][0][a] for k in T])                     # (n, 6) north, east, hdg, gs, lat, lon
    p, hdg, gs = S[:, :2], S[:, 2], S[:, 3]
    # zigzags
    rev, osc, osc_s, swing = turn_stats(hdg)
    # stalls next to areas
    gd = np.hypot(*(p - np.asarray(goal)).T)
    near = np.array([area_distance(q, areas) <= 5.0 for q in p]) if areas else np.zeros(len(p), bool)
    stall = sum(10 for k in range(6, len(p)) if near[k] and gd[k - 6] - gd[k] < 1.0)
    # conflicts
    leads, los, active = [], [], {}
    for k in range(len(T)):
        s = frames[T[k]][0]
        v0 = gs[k] / NM * np.array([np.cos(np.radians(hdg[k])), np.sin(np.radians(hdg[k]))])
        for j, (x, y, h, g, *_) in s.items():
            if j == a: continue
            r = np.array([x, y]) - p[k]; v = g / NM * np.array([np.cos(np.radians(h)), np.sin(np.radians(h))]) - v0
            vv = v @ v; tc = -(r @ v) / vv if vv > 1e-12 else np.inf
            conflict = 0 < tc <= 120 and np.linalg.norm(r + v * tc) < 5.0 and sep_nm(S[k], s[j]) >= 5.0
            if conflict and k - active.get(j, -99) > 3:
                kc = k + int(np.ceil(tc / 10))
                resp = next((m for m in range(k + 1, min(kc, len(T) - 1) + 1)
                             if abs(wrap(hdg[m] - hdg[k])) >= 15 or abs(gs[m] - gs[k]) >= 10), None)
                leads.append(max(0.0, tc - 10 * (resp - k)) if resp is not None else 0.0)
                hit = False
                for m in range(k, min(kc + 3, len(T) - 1) + 1):
                    q = frames[T[m]][0].get(j)
                    if q is not None and sep_nm(S[m], q) < 5.0: hit = True; break
                los.append(hit)
            if conflict: active[j] = k
    return dict(decisions=len(T) - 1, turns=int((np.abs(wrap(np.diff(hdg))) >= 10).sum()), reversals=rev,
                oscillations=osc, osc_s=osc_s, swing_deg=swing, stall_s=stall, hdg=";".join(f"{h:.1f}" for h in hdg), conflicts=len(leads),
                lead_s=";".join(f"{x:.0f}" for x in leads), los=";".join(str(int(x)) for x in los))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["legacy_sa", "sa", "ma"], required=True)
    p.add_argument("--episodes", type=int, default=200); p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", required=True)
    a = p.parse_args(); os.chdir(ROOT)
    if a.kind == "ma":
        from scripts.evaluate_ma import materialize_ma
        sc = materialize_ma(a.episodes, 42)
    else:
        from atc_agent.evaluation import materialize
        sc = materialize(a.episodes, 42, 10, 5)[0]
    items = list(enumerate(sc)); w = max(1, min(a.workers, len(items)))
    with ProcessPoolExecutor(w) as pool:
        rows = [r for part in pool.map(_fly, [a.kind] * w, [items[i::w] for i in range(w)]) for r in part]
    df = pd.DataFrame(rows).sort_values(["episode", "agent_id"])
    ref = pd.read_csv(OFFICIAL[a.kind]); ref = ref[ref.episode < a.episodes]
    m = df.merge(ref, on=["episode", "agent_id"], suffixes=("", "_ref"))
    same = np.isclose(m.flight_time, m.flight_time_ref) & (m.intrusion_events == m.intrusion_events_ref) & \
        (m.restricted_area_events == m.restricted_area_events_ref)
    print(f"{a.kind}: {len(df)} flights; identical to {OFFICIAL[a.kind]}: {int(same.sum())}/{len(ref)}")
    # every loss of separation found here (sampled every 10 s) must be one the official metric (every 1 s) also scores
    lost = df.los.fillna("").astype(str).str.contains("1")
    bad = df[lost & (df.intrusion_events == 0)]
    print(f"  flights with a measured loss of separation: {int(lost.sum())}; of these with no official intrusion: {len(bad)}")
    if len(bad):
        raise SystemExit(f"REFUSING to write: not reconciled with the official intrusion metric:\n{bad[['episode', 'agent_id']]}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); df.to_csv(a.out, index=False); print("wrote", a.out)
