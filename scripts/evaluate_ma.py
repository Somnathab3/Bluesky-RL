"""Multi-agent official protocol (CompetitionZooEnv, 10 aircraft, 5 obstacles, no scripted intruders):
the first N episodes of seed 42, one shared policy queried per aircraft on its own v2 observation.

    python scripts/evaluate_ma.py --model runs/student_v3_4M.pt --episodes 1000 --workers 4 --out runs/ma_eval/student_v3_4M

Writes episodes.csv (one row per aircraft, official columns) and summary.json (per-flight means, clean %).
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # core.scenario, bluesky_zoo
import numpy as np

METRIC_KEYS = ["waypoint_reached", "flight_time", "intrusion_events", "intrusion_time", "restricted_area_events",
               "time_in_restricted_area", "sector_exit_events", "time_outside_sector", "total_reward"]


def materialize_ma(n, seed, n_agents=10, n_obstacles=5):
    from core.scenario import ScenarioGenerator
    rng = np.random.default_rng(seed)
    gen = ScenarioGenerator(n_obstacles=n_obstacles, n_intruders=0, n_agents=n_agents, agent_speed=150.0, center=(52.0, 4.0))
    return [gen.generate(rng) for _ in range(n)]


def _worker(args):
    model, items = args
    import torch; torch.set_num_threads(1)
    from atc_agent.ma_env import AtcZooEnv
    from atc_agent.student import StudentPolicy
    pol = StudentPolicy(model, device="cpu")
    env = AtcZooEnv(obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg)
    rows = []
    for ep, sc in items:
        env._fixed_scenario = sc
        obs, infos = env.reset(seed=None)
        done_info = {}
        while env.agents:
            ids = list(env.agents)
            batch = {k: np.stack([obs[a][k] for a in ids]) for k in obs[ids[0]]}
            acts = pol.act(batch)
            actions = {a: acts[i] for i, a in enumerate(ids)}
            obs, rew, term, trunc, infos = env.step(actions)
            for a in infos:
                if term.get(a) or trunc.get(a):
                    done_info[a] = infos[a]
        for a, info in done_info.items():
            rows.append({"episode": ep, "agent_id": a, **{k: float(info.get(k, 0.0)) for k in METRIC_KEYS}})
    env.close()
    return rows


def summarize_ma(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    clean = (df.waypoint_reached > 0.5) & (df.intrusion_events == 0) & (df.restricted_area_events == 0) & (df.sector_exit_events == 0)
    return {"flights": int(len(df)), "episodes": int(df.episode.nunique()), "clean_pct": round(100 * clean.mean(), 2),
            "completion_pct": round(100 * df.waypoint_reached.mean(), 2), "flight_time": round(df.flight_time.mean(), 1),
            "intrusion_events": round(df.intrusion_events.mean(), 4), "intrusion_time": round(df.intrusion_time.mean(), 3),
            "restricted_events": round(df.restricted_area_events.mean(), 4), "restricted_time": round(df.time_in_restricted_area.mean(), 3),
            "sector_events": round(df.sector_exit_events.mean(), 4), "sector_time": round(df.time_outside_sector.mean(), 3),
            "all_ten_clean_pct": round(100 * clean.groupby(df.episode).all().mean(), 2)}, df


if __name__ == "__main__":
    from multiprocessing import Pool
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--episodes", type=int, default=1000); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4); p.add_argument("--out", required=True)
    a = p.parse_args()
    sc = materialize_ma(a.episodes, a.seed)
    items = list(enumerate(sc)); slices = [items[w::a.workers] for w in range(a.workers)]
    t0 = time.time(); rows = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(_worker, [(a.model, s) for s in slices if s]):
            rows += r; print(f"  {len(rows)} flights  {time.time() - t0:.0f}s", flush=True)
    summary, df = summarize_ma(rows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    df.sort_values(["episode", "agent_id"]).to_csv(Path(a.out) / "episodes.csv", index=False)
    (Path(a.out) / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
