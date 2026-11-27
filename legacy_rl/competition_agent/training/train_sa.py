"""A0-SA — the real single-agent competition baseline.

Not a smoke test (that's the root-level train_sa.py, a learnability sanity
check analogous to train_zoo.py's role). This is the reference every later
single-agent improvement (A1-SA onward) gets compared against, per the
SA-first execution plan in AGENTS.md: stock CompetitionEnv-v0 (one
controlled aircraft, 10 scripted intruders, 5 obstacles), stock
observation, stock reward, stock action mapping, plain PPO — the actual
competition config, not a scaled-down one.

Held-out evaluation reports the full official metric set (not just episode
return): waypoint completion, intrusion events/time, restricted-area
events/time, sector-exit events/time, flight time, plus training return and
measured throughput. Held-out seeds are a fixed development block
(SEED_EVAL_START..+N-1), deliberately not the official seed-42/1000-episode
stream (docs/research/competition_contract.md's seed hygiene) — that stream
is reserved for after architecture/hyperparameters are frozen.

Run (from repo root, so `import checkpoint_utils` resolves):
    .venv/bin/python -m competition_agent.training.train_sa [total_timesteps] [n_envs]
    .venv/bin/python -m competition_agent.training.train_sa replay [model_path]
    .venv/bin/python -m competition_agent.training.train_sa benchmark

Checkpointing follows the same runs/<timestamp>_<name>/ convention as the
other training scripts (checkpoint_utils.py) under name "a0_sa".

Parallelism: BlueSky is a process-global singleton (AGENTS.md section 23) —
one instance per OS process, never more than one per process. n_envs > 1
uses SB3's SubprocVecEnv with start_method="spawn" (never "fork" — a forked
child would inherit a half-initialized BlueSky/Qt/pygame state from the
parent) so each worker gets a completely fresh interpreter and its own
BlueSky instance. Held-out evaluation always runs on a single non-vectorized
env regardless of n_envs — it's a small fixed 100-episode block, not worth
parallelizing, and keeping it simple avoids VecEnv reset/info-array
bookkeeping for something that only runs twice per training run. Run
`benchmark` first to pick n_envs empirically (transitions/s, not a guess)
before committing to a real training run.
"""

import os
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gymnasium as gym
import numpy as np
import torch
import bluesky_gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

import checkpoint_utils
from competition_agent.logging import TelemetryCallback, BestModelCallback

bluesky_gym.register_envs()

SEED = 0
RUN_NAME = "a0_sa"

N_INTRUDERS = 10   # official single-agent config
N_OBSTACLES = 5

EVAL_EPISODES = 100          # held-out development stream size
SEED_EVAL_START = 1000       # fixed block, disjoint from training and from official seed 42

METRIC_KEYS = [
    "waypoint_reached", "flight_time",
    "intrusion_events", "intrusion_time",
    "restricted_area_events", "time_in_restricted_area",
    "sector_exit_events", "time_outside_sector",
    "total_reward",
]


def make_env(render_mode=None):
    return gym.wrappers.FlattenObservation(gym.make(
        "CompetitionEnv-v0", render_mode=render_mode,
        n_intruders=N_INTRUDERS, n_obstacles=N_OBSTACLES,
    ))


def make_train_env(n_envs=1):
    """n_envs=1 -> DummyVecEnv (single process, current behaviour).
    n_envs>1 -> SubprocVecEnv, one BlueSky instance per worker process.
    """
    env_fns = [make_env for _ in range(n_envs)]
    if n_envs == 1:
        return DummyVecEnv(env_fns)
    return SubprocVecEnv(env_fns, start_method="spawn")


def evaluate_full_metrics(env, model, n_episodes, seed_start):
    """Run n_episodes with a fixed seed block and collect the full official
    metric set (matches scripts/evaluate_competition.py's METRIC_KEYS), not
    just episode return. Returns {metric: (mean, std)}."""
    records = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed_start + ep)
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
        records.append(info)
    summary = {}
    for key in METRIC_KEYS:
        vals = np.array([r[key] for r in records], dtype=float)
        summary[key] = (float(vals.mean()), float(vals.std()))
    return summary


def print_summary(label, summary):
    print(f"\n{label}")
    for key in METRIC_KEYS:
        mean, std = summary[key]
        print(f"  {key:28s} {mean:10.3f} +/- {std:.3f}")


def main(total_timesteps, n_envs=1, eval_episodes=10):
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    run_dir = checkpoint_utils.new_run_dir(RUN_NAME)
    print(f"\nInitialized run directory: {run_dir}")

    train_env = make_train_env(n_envs)
    model = PPO("MlpPolicy", train_env, verbose=1, seed=SEED, device="cpu")

    # Phase 1: Pre-training evaluation on an isolated eval_env
    eval_env = make_env()
    print(f"\nEvaluating untrained policy over {eval_episodes} held-out episodes "
          f"(seeds {SEED_EVAL_START}-{SEED_EVAL_START + eval_episodes - 1})...")
    before = evaluate_full_metrics(eval_env, model, eval_episodes, SEED_EVAL_START)
    print_summary("BEFORE (untrained policy):", before)
    eval_env.close()
    del eval_env

    # Phase 2: Training with SubprocVecEnv + CSV Telemetry & Best Model Checkpointing
    telemetry_cb = TelemetryCallback(csv_filepath=run_dir / "telemetry.csv")
    best_model_cb = BestModelCallback(
        eval_env_fn=make_env,
        run_dir=run_dir,
        eval_freq=max(4096, (total_timesteps // 20) // 4096 * 4096),
        n_eval_episodes=5,
    )

    print(f"\ntraining with n_envs={n_envs} "
          f"({'single process' if n_envs == 1 else 'SubprocVecEnv, spawn'})")
    print(f"Logging step telemetry to: {run_dir / 'telemetry.csv'}")
    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, progress_bar=False, callback=[telemetry_cb, best_model_cb])
    elapsed = time.time() - t0
    fps = total_timesteps / elapsed

    # Phase 3: Post-training evaluation on a fresh isolated eval_env
    eval_env = make_env()
    print(f"\nEvaluating trained policy over {eval_episodes} held-out episodes...")
    after = evaluate_full_metrics(eval_env, model, eval_episodes, SEED_EVAL_START)
    print_summary("AFTER (trained policy):", after)
    print(f"\ntraining throughput: {fps:.1f} fps ({elapsed:.1f}s for {total_timesteps} timesteps, n_envs={n_envs})")

    model_path = checkpoint_utils.save_run(run_dir, model, {
        "name": RUN_NAME,
        "total_timesteps": total_timesteps, "seed": SEED, "n_envs": n_envs,
        "n_intruders": N_INTRUDERS, "n_obstacles": N_OBSTACLES,
        "eval_episodes": eval_episodes, "eval_seed_start": SEED_EVAL_START,
        "throughput_fps": fps, "train_wall_clock_s": elapsed,
        "before": before, "after": after,
    })
    print(f"\nsaved final policy to {model_path}  "
          f"(replay: python -m competition_agent.training.train_sa replay)")

    eval_env.close()
    train_env.close()


def benchmark(bench_timesteps=8192, worker_counts=(2, 4, 6, 8)):
    """Measure real transitions/s per worker count -- per AGENTS.md section
    23, do not assume linear scaling, measure it. Prints a table; does not
    save any checkpoint.
    """
    results = {1: None}
    for n_envs in (1,) + tuple(worker_counts):
        env = make_train_env(n_envs)
        model = PPO("MlpPolicy", env, verbose=0, seed=SEED, n_steps=max(256, bench_timesteps // n_envs))
        t0 = time.time()
        model.learn(total_timesteps=bench_timesteps, progress_bar=False)
        elapsed = time.time() - t0
        fps = bench_timesteps / elapsed
        results[n_envs] = fps
        print(f"n_envs={n_envs:2d}: {fps:7.1f} fps  ({elapsed:.1f}s for {bench_timesteps} timesteps)")
        env.close()

    print("\nsummary:")
    base = results[1]
    for n_envs, fps in sorted(results.items()):
        print(f"  n_envs={n_envs:2d}: {fps:7.1f} fps  ({fps / base:.2f}x single-process)")
    best_n = max(results, key=results.get)
    print(f"\nbest: n_envs={best_n} ({results[best_n]:.1f} fps)")
    return results


def replay(model_path=None, n_episodes=3, seed=SEED_EVAL_START):
    os.environ.pop("SDL_VIDEODRIVER", None)
    model_path = checkpoint_utils.resolve_model_path(model_path or checkpoint_utils.latest_model_path(RUN_NAME))
    checkpoint_utils.print_metadata(model_path)
    model = PPO.load(str(model_path))
    env = make_env(render_mode="human")
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
        print(f"episode {ep}: terminated={terminated} truncated={truncated} info={info}")
    env.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "replay":
        model_path = args[1] if len(args) > 1 else None
        print(f"replaying trained model: {model_path or '(most recent run)'}")
        replay(model_path)
    elif args and args[0] == "benchmark":
        benchmark()
    else:
        total_timesteps = int(args[0]) if len(args) > 0 else 1_000_000
        n_envs = int(args[1]) if len(args) > 1 else 1
        main(total_timesteps, n_envs)
