"""Pinned-scenario evaluation and paired comparison.

The official protocol seeds only the first reset, so the scenario at index i
depends on every action taken before it: two policies evaluated that way see
different scenario sets and cannot be compared episode by episode. For
development we materialise the scenario list up front from a seeded
generator (identical to the official generator and its default parameters),
hash it, and hand every worker a fixed slice. Two arms then share scenarios
exactly, and McNemar's test on the per-scenario clean flag is valid.

The official sequential protocol lives in scripts/evaluate_competition.py and
is only ever run on seed 42 for the final report.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from core.scenario import ScenarioGenerator

from .config import assert_seed_allowed

METRIC_KEYS = [
    "waypoint_reached", "flight_time",
    "intrusion_events", "intrusion_time",
    "restricted_area_events", "time_in_restricted_area",
    "sector_exit_events", "time_outside_sector",
]


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def scenario_id(scenario):
    return hashlib.sha256(_canonical(asdict(scenario)).encode()).hexdigest()[:16]


def materialize(n_episodes, seed, n_intruders=10, n_obstacles=5):
    rng = np.random.default_rng(seed)
    gen = ScenarioGenerator(n_intruders=n_intruders, n_obstacles=n_obstacles,
                            agent_speed=150.0, center=(52.0, 4.0))
    scenarios = [gen.generate(rng) for _ in range(n_episodes)]
    from .scenarios import doomed_reasons
    doomed = [doomed_reasons(s) for s in scenarios]
    manifest = {
        "seed": seed, "episodes": n_episodes,
        "n_intruders": n_intruders, "n_obstacles": n_obstacles,
        "scenario_ids": [scenario_id(s) for s in scenarios],
        "doomed": [bool(d) for d in doomed],
        "doomed_count": int(sum(bool(d) for d in doomed)),
        "manifest_sha256": hashlib.sha256(_canonical([asdict(s) for s in scenarios]).encode()).hexdigest(),
    }
    return scenarios, manifest


class ScenarioSequenceEnv(gym.Wrapper):
    """Plays a fixed list of (index, scenario); idles once exhausted."""

    def __init__(self, env, sequence):
        super().__init__(env)
        self.sequence = sequence
        self.cursor = 0
        self.current = None
        self.last_obs = None

    def reset(self, *, seed=None, options=None):
        if self.cursor >= len(self.sequence):
            self.current = None
            return self.last_obs, {"exhausted": True}
        index, scenario = self.sequence[self.cursor]
        self.cursor += 1
        self.env.unwrapped._fixed_scenario = scenario
        obs, info = self.env.reset()
        self.current = (index, scenario_id(scenario))
        self.last_obs = obs
        return obs, {**info, "scenario_index": index, "scenario_id": self.current[1]}

    def step(self, action):
        if self.current is None:
            return self.last_obs, 0.0, False, False, {"exhausted": True}
        obs, r, term, trunc, info = self.env.step(action)
        self.last_obs = obs
        index, sid = self.current
        return obs, r, term, trunc, {**info, "scenario_index": index, "scenario_id": sid}


def _worker(make_env_fn, env_kwargs, sequence):
    def thunk():
        import torch
        torch.set_num_threads(1)
        return ScenarioSequenceEnv(make_env_fn(**env_kwargs), sequence)
    return thunk


def evaluate(policy, n_episodes, seed, n_workers=4, env_kwargs=None, mode="dev",
             scenarios=None, manifest=None, verbose=True):
    """Run ``policy`` (atc_agent.policy.Policy) over pinned scenarios.

    Returns a DataFrame with one row per episode (official metrics plus
    scenario index / id) and the manifest.
    """
    assert_seed_allowed(seed, mode)
    env_kwargs = dict(env_kwargs or {})
    if scenarios is None:
        scenarios, manifest = materialize(n_episodes, seed,
                                          env_kwargs.get("n_intruders", 10),
                                          env_kwargs.get("n_obstacles", 5))
    indexed = list(enumerate(scenarios))
    slices = [indexed[w::n_workers] for w in range(n_workers)]
    fns = [_worker(policy.make_env, env_kwargs, s) for s in slices if s]
    vec = DummyVecEnv(fns) if len(fns) == 1 else SubprocVecEnv(fns, start_method="spawn")
    rows = []
    t0 = time.monotonic()
    last = 0.0
    try:
        obs = vec.reset()
        while len(rows) < n_episodes:
            actions = policy.act(obs)
            obs, _, dones, infos = vec.step(actions)
            for done, info in zip(dones, infos):
                if done and "scenario_index" in info:
                    row = {k: float(info[k]) for k in METRIC_KEYS}
                    row["total_reward"] = float(info.get("total_reward", float("nan")))   # our training reward, not scored
                    row["episode_index"] = int(info["scenario_index"])
                    row["scenario_id"] = info["scenario_id"]
                    rows.append(row)
            if verbose and time.monotonic() - last > 30:
                last = time.monotonic()
                print(f"  eval {len(rows)}/{n_episodes}  {time.monotonic() - t0:.0f}s", flush=True)
    finally:
        vec.close()
    df = pd.DataFrame(rows).sort_values("episode_index").reset_index(drop=True)
    return df, manifest


def clean_flags(df):
    return ((df.waypoint_reached > 0) & (df.intrusion_events == 0)
            & (df.restricted_area_events == 0) & (df.sector_exit_events == 0))


def summarize(df, manifest=None):
    n = len(df)
    clean = clean_flags(df)
    out = {
        "episodes": n,
        "clean": int(clean.sum()),
        "clean_rate": float(clean.mean()),
        "completion": float(df.waypoint_reached.mean()),
        "intrusion_episodes": int((df.intrusion_events > 0).sum()),
        "restricted_episodes": int((df.restricted_area_events > 0).sum()),
        "sector_episodes": int((df.sector_exit_events > 0).sum()),
        "mean_intrusion_time": float(df.intrusion_time.mean()),
        "mean_restricted_time": float(df.time_in_restricted_area.mean()),
        "mean_outside_time": float(df.time_outside_sector.mean()),
        "mean_flight_time": float(df.flight_time.mean()),
    }
    if manifest is not None and "doomed" in manifest:
        doomed = np.asarray(manifest["doomed"], dtype=bool)[df.episode_index.to_numpy()]
        out["doomed"] = int(doomed.sum())
        out["ceiling"] = int(n - doomed.sum())
        out["clean_of_feasible"] = float(clean[~doomed].mean()) if (~doomed).any() else 0.0
        out["clean_on_doomed"] = int(clean[doomed].sum())
    return out


def mcnemar(baseline_df, candidate_df):
    """Paired clean-episode comparison on shared scenario ids."""
    a = baseline_df.set_index("scenario_id")
    b = candidate_df.set_index("scenario_id")
    shared = a.index.intersection(b.index)
    ca = clean_flags(a.loc[shared])
    cb = clean_flags(b.loc[shared])
    fixed = int((~ca & cb).sum())
    broken = int((ca & ~cb).sum())
    n = fixed + broken
    if n == 0:
        p = 1.0
    else:
        from math import comb
        k = min(fixed, broken)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"shared": int(len(shared)), "fixed": fixed, "broken": broken, "net": fixed - broken, "p": p}


def save_result(out_dir, df, manifest, summary):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "episodes.csv", index=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
