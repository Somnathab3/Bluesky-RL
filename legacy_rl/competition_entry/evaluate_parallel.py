"""Hash-verified single-stream evaluation; one BlueSky simulator per process."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from sb3_contrib import TQC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from competition_entry.config import CSV_KEYS, OFFICIAL_METRIC_KEYS, REPO_ROOT
from competition_entry.env import make_sa_env
from core.scenario import ScenarioGenerator

# The tqc-v1-c2 anchor. This is NOT "the shipped entry" -- it is the fixed
# historical baseline that train_c3's parity gate checks its smoke run against
# ("Need a completed passing smoke from the current source"). It must keep
# pointing at v1 regardless of what currently ships, or that gate stops meaning
# anything. For the shipped checkpoint, use shipped_paths() below.
DEFAULT_MODEL = REPO_ROOT / "artifacts/final/models/single_agent/tqc_v1_c2.zip"
DEFAULT_NORM = REPO_ROOT / "artifacts/final/models/single_agent/tqc_v1_c2_vecnorm.pkl"


def shipped_paths():
    """(checkpoint, vecnormalize) for the currently shipped policy.

    Resolved through configs/final_models.json rather than hardcoded, so this
    harness follows a promotion instead of silently evaluating a stale
    checkpoint.
    """
    from competition_agent.inference.registry import resolve_entry

    entry = resolve_entry("sa")
    return (REPO_ROOT / entry["checkpoint"], REPO_ROOT / entry["normalization"])


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def scenario_id(scenario):
    return hashlib.sha256(canonical(asdict(scenario)).encode()).hexdigest()[:16]


def materialize(n_episodes=1000, seed=42):
    if n_episodes < 1:
        raise ValueError("episodes must be positive")
    rng = np.random.default_rng(seed)
    generator = ScenarioGenerator(
        n_intruders=10, n_obstacles=5, agent_speed=150.0, center=(52.0, 4.0)
    )
    scenarios = [generator.generate(rng) for _ in range(n_episodes)]
    manifest = {
        "seed": seed,
        "episodes": n_episodes,
        "scenario_ids": [scenario_id(s) for s in scenarios],
        "scenario_manifest_sha256": hashlib.sha256(
            canonical([asdict(s) for s in scenarios]).encode()
        ).hexdigest(),
    }
    return scenarios, manifest


class ScenarioSequenceEnv(gym.Wrapper):
    """VecEnv autoreset alone advances the assigned sequence; exhausted workers idle."""

    def __init__(self, env, sequence):
        super().__init__(env)
        self.sequence = sequence
        self.cursor = 0
        self.current = None
        self.last_obs = None

    def reset(self, *, seed=None, options=None):
        if self.cursor >= len(self.sequence):
            self.current = None
            return self.last_obs, {"sequence_exhausted": True}
        index, scenario = self.sequence[self.cursor]
        self.cursor += 1
        self.current = (index, scenario_id(scenario))
        self.env.unwrapped._fixed_scenario = scenario
        obs, info = self.env.reset()
        self.last_obs = obs
        assert scenario_id(self.env.unwrapped.scenario) == self.current[1]
        return obs, {**info, "scenario_index": index, "scenario_id": self.current[1]}

    def step(self, action):
        if self.current is None:
            return self.last_obs, 0.0, False, False, {"sequence_exhausted": True}
        obs, reward, term, trunc, info = self.env.step(action)
        self.last_obs = obs
        index, fingerprint = self.current
        if term or trunc:
            assert scenario_id(self.env.unwrapped.scenario) == fingerprint
        return (
            obs,
            reward,
            term,
            trunc,
            {
                **info,
                "scenario_index": index,
                "scenario_id": fingerprint,
                "worker_pid": os.getpid(),
            },
        )


def _make_sequence(sequence):
    def thunk():
        torch.set_num_threads(1)
        return ScenarioSequenceEnv(make_sa_env(), sequence)

    return thunk


def summarize(df):
    unsafe = np.zeros(len(df), dtype=bool)
    summary = {"n_episodes": len(df)}
    for label, key in [
        ("intrusion", "intrusion_events"),
        ("restricted", "restricted_area_events"),
        ("sector", "sector_exit_events"),
    ]:
        hit = df[key].to_numpy() > 0
        unsafe |= hit
        summary[label + "_episode_count"] = int(hit.sum())
        summary[label + "_episode_rate"] = float(hit.mean())
    reached = df.waypoint_reached.to_numpy() > 0
    for label, hit in [
        ("completion", reached),
        ("failure", ~reached),
        ("any_violation", unsafe),
        ("clean_completion", reached & ~unsafe),
        ("unsafe_completion", reached & unsafe),
    ]:
        summary[label + "_count"] = int(hit.sum())
        summary[label + "_rate"] = float(hit.mean())
    summary.update({"mean_" + k: float(df[k].mean()) for k in OFFICIAL_METRIC_KEYS})
    return summary


def verify_rows(df, manifest):
    if df.episode_index.duplicated().any() or sorted(df.episode_index.tolist()) != list(
        range(manifest["episodes"])
    ):
        raise RuntimeError("Missing or duplicate evaluation scenario indices")
    ordered = df.sort_values("episode_index")
    if ordered.scenario_id.tolist() != manifest["scenario_ids"]:
        raise RuntimeError("Evaluation scenario hashes do not match manifest")
    return ordered.reset_index(drop=True)


def compare_rows(baseline, candidate, exact=False):
    b = baseline.sort_values("episode_index").reset_index(drop=True)
    c = candidate.sort_values("episode_index").reset_index(drop=True)
    if b.episode_index.tolist() != c.episode_index.tolist():
        raise RuntimeError("Scenario index mismatch")
    if (
        "scenario_id" in b
        and "scenario_id" in c
        and b.scenario_id.tolist() != c.scenario_id.tolist()
    ):
        raise RuntimeError("Paired scenario hash mismatch")
    mismatch = {
        k: int(np.count_nonzero(b[k].to_numpy() != c[k].to_numpy()))
        for k in OFFICIAL_METRIC_KEYS
    }
    if exact and any(mismatch.values()):
        raise RuntimeError(f"Per-episode metric parity failed: {mismatch}")
    br = b.waypoint_reached.to_numpy() > 0
    cr = c.waypoint_reached.to_numpy() > 0
    bu = (
        (b[["intrusion_events", "restricted_area_events", "sector_exit_events"]] > 0)
        .any(axis=1)
        .to_numpy()
    )
    cu = (
        (c[["intrusion_events", "restricted_area_events", "sector_exit_events"]] > 0)
        .any(axis=1)
        .to_numpy()
    )
    transitions = {
        "unsafe_to_clean_completion": bu & cr & ~cu,
        "clean_completion_to_unsafe": br & ~bu & cu,
        "nonclean_to_clean_completion": ~(br & ~bu) & cr & ~cu,
        "clean_completion_to_nonclean": br & ~bu & ~(cr & ~cu),
        "failure_to_success": ~br & cr,
        "success_to_failure": br & ~cr,
    }
    return {
        "metric_mismatch_counts": mismatch,
        "exact_metrics_match": not any(mismatch.values()),
        **{key: int(mask.sum()) for key, mask in transitions.items()},
        "transition_episode_indices": {
            key: b.loc[mask, "episode_index"].astype(int).tolist()
            for key, mask in transitions.items()
        },
    }


def evaluate_parallel_1000(
    model,
    n_episodes=1000,
    seed=42,
    n_workers=2,
    device="cuda",
    *,
    vecnorm_path=DEFAULT_NORM,
    out_dir=None,
    sequential=False,
    scenarios=None,
    manifest=None,
):
    if n_workers < 1:
        raise ValueError("workers must be positive")
    if (scenarios is None) != (manifest is None):
        raise ValueError("Provide both scenarios and manifest")
    if scenarios is None:
        scenarios, manifest = materialize(n_episodes, seed)
    assert manifest["episodes"] == n_episodes and manifest["seed"] == seed
    assert manifest["scenario_ids"] == [scenario_id(s) for s in scenarios]
    if not Path(vecnorm_path).is_file():
        raise FileNotFoundError(vecnorm_path)
    out = Path(out_dir) if out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        if (out / "episodes.jsonl").exists():
            raise FileExistsError(out / "episodes.jsonl")
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    start = time.monotonic()
    last_report = 0.0
    records = []

    def record(info):
        nonlocal last_report
        r = {k: float(info[k]) for k in CSV_KEYS}
        r.update(
            episode_index=int(info["scenario_index"]),
            scenario_id=info["scenario_id"],
            worker_pid=int(info["worker_pid"]),
        )
        if r["scenario_id"] != manifest["scenario_ids"][r["episode_index"]]:
            raise RuntimeError("Worker scenario drift")
        records.append(r)
        if out:
            with (out / "episodes.jsonl").open("a") as f:
                f.write(json.dumps(r) + "\n")
        now = time.monotonic()
        if now - last_report >= 20 or len(records) == n_episodes:
            last_report = now
            elapsed = now - start
            p = {
                "completed": len(records),
                "total": n_episodes,
                "elapsed_s": elapsed,
                "eta_s": elapsed / max(len(records), 1) * (n_episodes - len(records)),
                "worker_pids": sorted({v["worker_pid"] for v in records}),
            }
            if out:
                (out / "progress.json").write_text(json.dumps(p, indent=2))
            print(
                f"EVAL {len(records)}/{n_episodes} elapsed={elapsed:.0f}s ETA={p['eta_s']:.0f}s PIDs={p['worker_pids']}",
                flush=True,
            )

    vec = None
    try:
        if sequential:
            env = make_sa_env()
            vec = VecNormalize.load(str(vecnorm_path), DummyVecEnv([lambda: env]))
            vec.training = False
            vec.norm_reward = False
            for index in range(n_episodes):
                obs, _ = env.reset(seed=seed if index == 0 else None)
                actual = scenario_id(env.scenario)
                if actual != manifest["scenario_ids"][index]:
                    raise RuntimeError(f"Sequential stream mismatch at {index}")
                while True:
                    action, _ = model.predict(
                        vec.normalize_obs(obs), deterministic=True
                    )
                    obs, _, term, trunc, info = env.step(action)
                    if term or trunc:
                        break
                record(
                    {
                        **info,
                        "scenario_index": index,
                        "scenario_id": actual,
                        "worker_pid": os.getpid(),
                    }
                )
        else:
            workers = min(n_workers, n_episodes)
            base = SubprocVecEnv(
                [
                    _make_sequence(list(enumerate(scenarios))[w::workers])
                    for w in range(workers)
                ],
                start_method="spawn",
            )
            vec = VecNormalize.load(str(vecnorm_path), base)
            vec.training = False
            vec.norm_reward = False
            if (
                vec.observation_space != model.observation_space
                or vec.action_space != model.action_space
            ):
                raise RuntimeError("Model/environment space mismatch")
            obs = vec.reset()
            while len(records) < n_episodes:
                # Match official batch-size-one CUDA numerics. Attention/GEMM
                # batching can perturb actions enough to change trajectories.
                actions = np.stack(
                    [
                        model.predict(
                            {k: v[i] for k, v in obs.items()}, deterministic=True
                        )[0]
                        for i in range(workers)
                    ]
                )
                obs, _, dones, infos = vec.step(actions)
                for done, info in zip(dones, infos):
                    if done:
                        record(info)
    finally:
        if vec is not None:
            vec.close()
    df = verify_rows(pd.DataFrame(records), manifest)
    summary = {
        **summarize(df),
        "seed": seed,
        "seed_mode": "single_official_stream",
        "sequential": sequential,
        "scenario_manifest_sha256": manifest["scenario_manifest_sha256"],
        "scenario_hashes_verified": True,
        "vecnormalize_sha256": file_sha(vecnorm_path),
        "wall_time_s": time.monotonic() - start,
    }
    if out:
        df.to_csv(out / "episodes.csv", index=False)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary, df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=None,
                   help="default: the shipped checkpoint from configs/final_models.json")
    p.add_argument("--vecnorm", type=Path, default=None,
                   help="default: the shipped VecNormalize from configs/final_models.json")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--sequential", action="store_true")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--reference-csv", type=Path)
    a = p.parse_args()
    if a.model is None or a.vecnorm is None:
        shipped_model, shipped_norm = shipped_paths()
        a.model = a.model or shipped_model
        a.vecnorm = a.vecnorm or shipped_norm
    print(f"evaluating {a.model}", flush=True)
    torch.set_num_threads(1)
    m = TQC.load(str(a.model), device=a.device, custom_objects={"buffer_size": 1})
    summary, df = evaluate_parallel_1000(
        m,
        a.episodes,
        a.seed,
        a.workers,
        a.device,
        vecnorm_path=a.vecnorm,
        out_dir=a.out_dir,
        sequential=a.sequential,
    )
    if a.reference_csv:
        parity = compare_rows(
            pd.read_csv(a.reference_csv).iloc[: a.episodes], df, exact=True
        )
        (a.out_dir / "parity.json").write_text(json.dumps(parity, indent=2))
    (a.out_dir / "provenance.json").write_text(
        json.dumps(
            {
                "model_sha256": file_sha(a.model),
                "vecnormalize_sha256": file_sha(a.vecnorm),
            },
            indent=2,
        )
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
