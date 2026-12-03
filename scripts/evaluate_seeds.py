"""The official evaluation protocol on any scenario seed, in parallel BlueSky workers.

The official runner (scripts/evaluate_official.py) seeds the scenario generator on the first reset only, so episode k
depends on the k-1 resets before it and the run must be sequential. Here the scenarios of a seed are generated up front
from the same random stream, each worker flies its share with the official loop (same environment, same per-aircraft
policy call, same final `info`), and the rows come back in the official layout with the scenario fingerprint.
`check_sequential` compares the first episodes of a parallel run with the sequential official runner.

    python scripts/evaluate_seeds.py --env ma --seeds 510511 662607 --episodes 1000 --workers 14 --out results/seeds
    python scripts/evaluate_seeds.py --env sa --seeds 7 --out results/seeds

Writes <out>/<env>_<model name>_seed<seed>.csv per seed. The analysis helpers at the end (summary, failures,
same_flights) are used by notebooks/evaluate_seeds.ipynb.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

COLUMNS = ["episode", "agent_id", "scenario_hash", "waypoint_reached", "flight_time", "intrusion_events",
           "intrusion_time", "restricted_area_events", "time_in_restricted_area", "sector_exit_events",
           "time_outside_sector", "total_reward"]
SCORED = COLUMNS[:-1]                       # total_reward is our training reward, not a competition metric
DEFAULT_MODELS = {"sa": "models/sa_final.pt", "ma": "models/ma_final.pt"}   # the submitted networks


def scenarios(env_kind, seed, n_episodes):
    """The first n scenarios the official runner meets after reset(seed=seed): the environment's generator on a
    numpy Generator seeded with `seed` (gymnasium's np_random(seed) is np.random.default_rng(seed))."""
    import numpy as np
    from core.scenario import ScenarioGenerator
    rng = np.random.default_rng(seed)
    if env_kind == "sa":
        gen = ScenarioGenerator(n_intruders=10, n_obstacles=5, agent_speed=150.0, center=(52.0, 4.0))
    else:
        gen = ScenarioGenerator(n_obstacles=5, n_intruders=0, n_agents=10, agent_speed=150.0, center=(52.0, 4.0))
    return [gen.generate(rng) for _ in range(n_episodes)]


def make_env(env_kind, model, render_mode=None):
    """The official environment and policy of scripts/evaluate_official.py, optionally rendering frames."""
    from atc_agent.student import StudentPolicy
    pol = StudentPolicy(str(ROOT / model) if not os.path.isabs(model) else model, device="cpu")
    if env_kind == "sa":
        from atc_agent.config import ReplayConfig
        env = pol.make_env(render_mode=render_mode, replay_cfg=ReplayConfig(enabled=False, skip_doomed=False))
    else:
        from atc_agent.ma_env import AtcZooEnv
        env = AtcZooEnv(obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg, render_mode=render_mode)
    return env, pol


def fly(env_kind, env, pol, scenario, episode, on_step=None):
    """One episode with the official loop; returns its official rows. on_step(final_infos) is called after the reset
    and after each step (used to draw frames)."""
    from scripts.evaluate_official import scenario_hash
    (env.unwrapped if env_kind == "sa" else env)._fixed_scenario = scenario
    rows = []
    if env_kind == "sa":
        obs, info = env.reset()
        h = scenario_hash(env)
        if on_step:
            on_step({})
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(pol.act(obs))
            done = terminated or truncated
            if on_step:
                on_step({"KL001": info})
        rows.append({"episode": episode, "agent_id": "KL001", "scenario_hash": h, **info})
    else:
        obs, infos = env.reset()
        h = scenario_hash(env)
        if on_step:
            on_step({})
        final = {}
        while env.agents:
            actions = {a: pol.act(obs[a]) for a in env.agents}       # one call per aircraft, as the official runner
            obs, _, terms, truncs, infos = env.step(actions)
            for a in infos:
                if terms[a] or truncs[a]:
                    rows.append({"episode": episode, "agent_id": a, "scenario_hash": h, **infos[a]})
                final[a] = infos[a]
            if on_step:
                on_step(final)
    return rows


def _silence():
    """Pool initializer: BlueSky prints start-up messages in every worker; send them to /dev/null."""
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1); os.dup2(null, 2)


def _work(args):
    env_kind, model, seed, n_episodes, episodes = args
    import torch
    torch.set_num_threads(1)
    sc = scenarios(env_kind, seed, n_episodes)
    env, pol = make_env(env_kind, model)
    rows = []
    for ep in episodes:
        rows += fly(env_kind, env, pol, sc[ep], ep)
    env.close()
    return rows


def evaluate(env_kind, model=None, seed=42, n_episodes=1000, workers=None, episodes=None):
    """Fly episodes 0..n_episodes-1 (or the listed `episodes`) of `seed`; returns a DataFrame in the official layout."""
    import pandas as pd
    from multiprocessing import get_context
    model = model or DEFAULT_MODELS[env_kind]
    eps = list(episodes) if episodes is not None else list(range(n_episodes))
    n_total = max(eps) + 1
    workers = max(1, min(workers or os.cpu_count() or 1, len(eps)))
    jobs = [(env_kind, model, seed, n_total, eps[w::workers]) for w in range(workers)]
    if workers == 1:
        rows = _work(jobs[0])
    else:
        with get_context("spawn").Pool(workers, initializer=_silence) as pool:
            rows = [r for part in pool.map(_work, jobs) for r in part]
    df = pd.DataFrame(rows)
    seq = {(r["episode"], r["agent_id"]): k for k, r in enumerate(rows)}   # MA: keep each episode's finishing order
    df["_k"] = [seq[(e, a)] for e, a in zip(df.episode, df.agent_id)]
    df = df.sort_values(["episode", "_k"]).drop(columns="_k").reset_index(drop=True)
    return df[[c for c in COLUMNS if c in df.columns]]


def check_sequential(env_kind, model=None, seed=42, n_episodes=2, workers=2):
    """Fly the first episodes with the sequential official runner and with evaluate(); True if every scored metric,
    the scenario fingerprint and the order of the rows agree."""
    import pandas as pd
    from scripts import evaluate_official as lb
    model = model or DEFAULT_MODELS[env_kind]
    old_model, old_seed = lb._MODEL, lb.SEED
    lb._MODEL, lb.SEED = model, seed
    try:
        seq = pd.DataFrame((lb.run_single_agent if env_kind == "sa" else lb.run_multi_agent)(n_episodes, lb.load_policy(env_kind)))
    finally:
        lb._MODEL, lb.SEED = old_model, old_seed
    par = evaluate(env_kind, model, seed, n_episodes, workers)
    keys = [c for c in COLUMNS if c != "total_reward"]
    seq = seq[keys].reset_index(drop=True); par = par[keys].reset_index(drop=True)
    return bool(len(seq) == len(par) and (seq == par).all().all()), seq, par


def record_gif(env_kind, model, seed, episode, out_path, **gif_kwargs):
    """Fly episode `episode` of `seed` exactly as evaluate() does, drawing every decision with the competition
    environment's renderer, and save a GIF. Returns the episode's official rows (the same flight as in the CSV)."""
    import pandas as pd
    import torch
    from scripts.record_competition_gifs import counts, save_gif, tracker
    torch.set_num_threads(1)
    sc = scenarios(env_kind, seed, episode + 1)[episode]
    env, pol = make_env(env_kind, model, render_mode="rgb_array")
    track = "Single agent" if env_kind == "sa" else "Multi agent (10 aircraft)"
    title = f"{track}  |  {Path(model).stem}  |  seed {seed}, episode {episode}"
    frames, labels = [], []

    def draw(final):
        frames.append(env.render()); labels.append((title, *tracker(counts(final.values()))))

    rows = fly(env_kind, env, pol, sc, episode, on_step=draw)
    env.close()
    save_gif(frames, out_path, labels=labels, **gif_kwargs)
    return pd.DataFrame(rows)[COLUMNS]


# ------------------------------------------------------------------------------------------------ analysis
def is_clean(d):
    """Goal reached with no intrusion, restricted-area entry or sector exit (a derived summary, not a scored metric)."""
    return (d.waypoint_reached > 0.5) & (d.intrusion_events == 0) & (d.restricted_area_events == 0) \
        & (d.sector_exit_events == 0)


def same_flights(a, b):
    """True if two runs have the same rows in the same order: ids and fingerprints equal, the eight metrics exactly."""
    a, b = a[SCORED].reset_index(drop=True), b[SCORED].reset_index(drop=True)
    return len(a) == len(b) and bool((a[SCORED[:3]].astype(str) == b[SCORED[:3]].astype(str)).all().all()
                                     and (a[SCORED[3:]].astype(float) == b[SCORED[3:]].astype(float)).all().all())


def summary(d, n_boot=2000, rng_seed=0):
    """Per-flight official metrics of one run (columns `seed`, `episode` identify a scenario), with a 95% bootstrap
    interval of the clean rate over scenarios (the aircraft of one scenario are not independent)."""
    import numpy as np
    c = is_clean(d)
    by = c.groupby([d.seed, d.episode] if "seed" in d else d.episode)
    k, n = by.sum().to_numpy(float), by.size().to_numpy(float)
    idx = np.random.default_rng(rng_seed).integers(0, len(k), (n_boot, len(k)))
    lo, hi = 100 * np.percentile(k[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])
    out = {"flights": len(d), "clean (%)": round(100 * c.mean(), 2), "95% CI": f"{lo:.2f}–{hi:.2f}"}
    if (n > 1).any():
        out["all aircraft clean (%)"] = round(100 * by.all().mean(), 2)
    return {**out, "goal reached (%)": round(100 * d.waypoint_reached.mean(), 2),
            "flight time (s)": round(d.flight_time.mean(), 1),
            "intrusions": round(d.intrusion_events.mean(), 4), "intrusion time (s)": round(d.intrusion_time.mean(), 3),
            "area entries": round(d.restricted_area_events.mean(), 4),
            "area time (s)": round(d.time_in_restricted_area.mean(), 3),
            "sector exits": round(d.sector_exit_events.mean(), 4),
            "outside time (s)": round(d.time_outside_sector.mean(), 3)}


def failures(d):
    """What the non-clean flights did. The first four counts overlap; the 'only' counts do not."""
    bad = d[~is_clean(d)]
    kinds = {"intrusion": bad.intrusion_events > 0, "area entry": bad.restricted_area_events > 0,
             "sector exit": bad.sector_exit_events > 0, "goal missed": bad.waypoint_reached < 0.5}
    out = {"non-clean": len(bad), **{f"with {k}": int(m.sum()) for k, m in kinds.items()}}
    for k, m in kinds.items():
        others = [v for j, v in kinds.items() if j != k]
        out[f"{k} only"] = int((m & ~others[0] & ~others[1] & ~others[2]).sum())
    return out


def write_csv(df, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader(); w.writerows(df.to_dict("records"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", choices=["sa", "ma"], required=True)
    p.add_argument("--model", default=None, help="default: models/sa_final.pt or models/ma_final.pt")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default="results/seeds")
    a = p.parse_args()
    model = a.model or DEFAULT_MODELS[a.env]
    for seed in a.seeds:
        t0 = time.time()
        df = evaluate(a.env, model, seed, a.episodes, a.workers)
        path = os.path.join(a.out, f"{a.env}_{Path(model).stem}_seed{seed}.csv")
        write_csv(df, path)
        print(f"seed {seed}: {summary(df)}  ({time.time() - t0:.0f} s) -> {path}", flush=True)


if __name__ == "__main__":
    main()
