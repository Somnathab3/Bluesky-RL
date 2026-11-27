"""Training entry point for the competition policy.

Default (the competition path) is the controlled reward ablation of Gate 16:
warm-start from the frozen TQC-v1 C2 checkpoint, swap in one challenger reward,
change nothing else, and run a short C2 comparison against fixed development
scenarios.

    python -m competition_entry.train --variant B
    python -m competition_entry.train --variant C --steps 300000

Candidate A is the protected reference and is never retrained -- asking for it
is refused. The frozen checkpoint is only ever read, never written.

Everything except _get_reward is held fixed across candidates: the same
initial weights, observation space, action mapping, TQC architecture and
hyperparameters, C2 scenario distribution (10 intruders, 5 obstacles),
VecNormalize configuration and optimizer setup. Each challenger starts from a
fresh replay buffer, since the transitions in the old buffer carry candidate
A's reward labels and would otherwise confound the comparison.

Seeds: training runs on 1042, development evaluation on 2042. Seed 42 is
refused everywhere in this file.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from competition_entry.config import (  # noqa: E402
    DEV_EVAL_SEED,
    DEV_TRAIN_SEED,
    MDP,
    OFFICIAL,
    OFFICIAL_METRIC_KEYS,
    REPO_ROOT,
    assert_seed_allowed,
)
from competition_entry.reward import REWARD_CONFIGS, REWARD_ENVS, describe  # noqa: E402

DEFAULT_STEPS = 300_000
EVAL_EVERY = 50_000
EVAL_EPISODES = 50
WARMUP_STEPS = 10_000          # fresh-buffer refill before gradient steps resume

# Gate 17: completion is the first hard gate.
COMPLETION_GATE = 0.99
# Gate 18: fail-fast thresholds, checked from 100k steps onward.
FAIL_FAST_AFTER_STEPS = 100_000
FAIL_FAST_COMPLETION = 0.95
FAIL_FAST_MIN_SPEED_FRACTION = 0.60   # fraction of steps pinned at minimum speed


def _speed_kwargs(variant, delta_v_max, v_min=None, v_max=None):
    """Variant S uses an asymmetric [v_min, v_max] envelope; the others use the
    symmetric 150 +/- delta_v_max mapping."""
    if variant == "S":
        return {"v_min_ms": 100.0 if v_min is None else v_min,
                "v_max_ms": 163.0 if v_max is None else v_max}
    return {"delta_v_max": delta_v_max}


def _make_env_fn(variant, n_intruders, n_obstacles, delta_v_max, v_min=None, v_max=None):
    from stable_baselines3.common.monitor import Monitor

    def _thunk():
        return Monitor(REWARD_ENVS[variant](
            reward_config=REWARD_CONFIGS[variant](),
            max_intruders=MDP["max_intruders"],
            n_intruders=n_intruders,
            n_obstacles=n_obstacles,
            **_speed_kwargs(variant, delta_v_max, v_min, v_max),
        ))
    return _thunk


def _make_vec_env(variant, n_envs, n_intruders, n_obstacles, delta_v_max,
                  v_min=None, v_max=None):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    fns = [_make_env_fn(variant, n_intruders, n_obstacles, delta_v_max, v_min, v_max)
           for _ in range(n_envs)]
    base = DummyVecEnv(fns) if n_envs == 1 else SubprocVecEnv(fns, start_method="spawn")
    # Exactly the configuration the frozen checkpoint trained behind:
    # observations are NOT normalized, only the reward is.
    return VecNormalize(base, norm_obs=False, norm_reward=True,
                        clip_reward=10.0, gamma=REWARD_CONFIGS[variant]().gamma)


def evaluate_development(variant, model, n_episodes=EVAL_EPISODES, seed=DEV_EVAL_SEED,
                         delta_v_max=MDP["delta_v_max_ms"], v_min=None, v_max=None):
    """Fixed development scenario set, official metrics, deterministic actions.

    Reseeds every episode with seed+ep so all candidates and all checkpoints
    face the byte-identical scenario set. This is a DEVELOPMENT protocol, not
    the official one (which seeds only the first reset).
    """
    assert_seed_allowed(seed, "development")
    env = REWARD_ENVS[variant](
        reward_config=REWARD_CONFIGS[variant](),
        max_intruders=MDP["max_intruders"],
        n_intruders=OFFICIAL["sa_n_intruders"],
        n_obstacles=OFFICIAL["sa_n_obstacles"],
        **_speed_kwargs(variant, delta_v_max, v_min, v_max),
    )
    records, speed_actions = [], []
    timeouts = 0
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            speed_actions.append(float(np.clip(np.asarray(action).ravel()[1], -1.0, 1.0)))
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        records.append({k: float(info[k]) for k in OFFICIAL_METRIC_KEYS})
        # Every failure in the official run was a 3000 s timeout, so track it
        # directly rather than inferring it from the completion rate.
        if info["waypoint_reached"] < 1.0 and info["flight_time"] >= 3000.0:
            timeouts += 1
    env.close()

    out = {"n_episodes": n_episodes, "eval_seed_start": seed}
    for k in OFFICIAL_METRIC_KEYS:
        out[f"mean_{k}"] = float(np.mean([r[k] for r in records]))
    out["completion_rate"] = out["mean_waypoint_reached"]
    # Degenerate-behaviour probes (Gate 18): a policy that parks itself at the
    # speed floor is exploiting the action mapping, not solving the task.
    sa = np.asarray(speed_actions)
    out["min_speed_action_fraction"] = float((sa <= -0.99).mean())
    out["max_speed_action_fraction"] = float((sa >= 0.99).mean())
    out["mean_speed_action"] = float(sa.mean())
    out["timeout_rate"] = float(timeouts / n_episodes)
    out["speed_envelope_ms"] = [float(env.v_min_ms), float(env.v_max_ms)]         if variant == "S" else [150.0 - delta_v_max, 150.0 + delta_v_max]
    return out


def _fail_fast_reason(step, ev, completion_floor=FAIL_FAST_COMPLETION):
    """Abort only on unambiguous failure.

    The development evaluation is small, so a completion figure of 0.94 is
    three episodes against one -- nowhere near significant. Set the floor low
    (or 0.0 to disable) for long runs, where an early dip is expected while the
    policy re-adapts; both reward challengers dipped hard at 50k and recovered
    by 250k.
    """
    if step < FAIL_FAST_AFTER_STEPS or completion_floor <= 0.0:
        return None
    if ev["completion_rate"] < completion_floor:
        return (f"completion collapse: {ev['completion_rate']:.3f} < {completion_floor} "
                f"at {step:,} steps")
    if ev["min_speed_action_fraction"] > FAIL_FAST_MIN_SPEED_FRACTION:
        return (f"near-zero-speed exploitation: {ev['min_speed_action_fraction']:.2%} of "
                f"steps pinned at the speed floor at {step:,} steps")
    if not np.isfinite(ev["mean_flight_time"]):
        return f"non-finite metrics at {step:,} steps"
    return None


def train_variant(variant, steps, n_envs, device, run_dir, warmstart, train_seed,
                  delta_v_max=MDP["delta_v_max_ms"],
                  completion_floor=FAIL_FAST_COMPLETION,
                  eval_episodes=EVAL_EPISODES, v_min=None, v_max=None):
    from sb3_contrib import TQC

    assert_seed_allowed(train_seed, "train")
    run_dir.mkdir(parents=True, exist_ok=True)
    if variant == "S":
        envelope = f"[{100.0 if v_min is None else v_min:.0f},{163.0 if v_max is None else v_max:.0f}] m/s"
        kind = "SPEED-ENVELOPE EXPERIMENT (asymmetric, capped at the A320 limit)"
    else:
        envelope = f"[{150 - delta_v_max:.0f},{150 + delta_v_max:.0f}] m/s"
        kind = ("REWARD ABLATION" if delta_v_max == MDP["delta_v_max_ms"]
                else "SPEED-ENVELOPE EXPERIMENT")
    print(f"\n{'=' * 70}\n  {kind} -- reward {variant}, speed envelope {envelope}\n"
          f"  steps={steps:,}  n_envs={n_envs}  train_seed={train_seed}\n"
          f"  delta_v_max={delta_v_max} (frozen checkpoint trained with "
          f"{MDP['delta_v_max_ms']})\n"
          f"  warm start: {warmstart}\n{'=' * 70}")
    print(json.dumps(describe(variant), indent=2))

    train_env = _make_vec_env(variant, n_envs, OFFICIAL["sa_n_intruders"],
                              OFFICIAL["sa_n_obstacles"], delta_v_max, v_min, v_max)
    # A fresh replay buffer: TQC.load() does not restore one, and the frozen
    # buffer's transitions carry candidate A's reward labels anyway.
    model = TQC.load(
        str(warmstart), env=train_env, device=device,
        custom_objects={"learning_starts": WARMUP_STEPS, "batch_size": 256,
                        "learning_rate": 3e-4, "train_freq": (1, "step"),
                        "gradient_steps": 1},
    )
    model.set_env(train_env)
    model.set_random_seed(train_seed)
    train_env.ret_rms.mean = 0.0
    train_env.ret_rms.var = 1.0
    train_env.ret_rms.count = 1

    history, t0 = [], time.time()
    done_steps, stopped_early = 0, None
    while done_steps < steps:
        chunk = min(EVAL_EVERY, steps - done_steps)
        model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
        done_steps += chunk

        ckpt = run_dir / f"step_{done_steps}.zip"
        model.save(str(ckpt))
        train_env.save(str(run_dir / f"step_{done_steps}_vecnorm.pkl"))

        ev = evaluate_development(variant, model, n_episodes=eval_episodes,
                                  delta_v_max=delta_v_max, v_min=v_min, v_max=v_max)
        ev.update(variant=variant, step=done_steps,
                  wall_time_s=round(time.time() - t0, 1), checkpoint=str(ckpt))
        history.append(ev)
        with (run_dir / "development_evaluations.jsonl").open("a") as f:
            f.write(json.dumps(ev) + "\n")
        print(f"\n  [{variant} @ {done_steps:,}] completion={ev['completion_rate']:.3f}  "
              f"intrusion_t={ev['mean_intrusion_time']:.2f}s  "
              f"restricted_t={ev['mean_time_in_restricted_area']:.2f}s  "
              f"outside_t={ev['mean_time_outside_sector']:.2f}s  "
              f"flight_t={ev['mean_flight_time']:.1f}s", flush=True)

        reason = _fail_fast_reason(done_steps, ev, completion_floor)
        if reason is not None:
            stopped_early = reason
            print(f"\n  !! EARLY STOP ({variant}): {reason}")
            break

    train_env.close()
    meta = {
        "variant": variant,
        "delta_v_max": None if variant == "S" else delta_v_max,
        "speed_envelope_ms": ([100.0 if v_min is None else v_min,
                               163.0 if v_max is None else v_max] if variant == "S"
                              else [150 - delta_v_max, 150 + delta_v_max]),
        "frozen_checkpoint_delta_v_max": MDP["delta_v_max_ms"],
        "reward_definition": describe(variant),
        "warmstart_checkpoint": str(warmstart),
        "requested_steps": steps,
        "completed_steps": done_steps,
        "n_envs": n_envs,
        "train_seed": train_seed,
        "dev_eval_seed_start": DEV_EVAL_SEED,
        "dev_eval_episodes": eval_episodes,
        "fail_fast_completion_floor": completion_floor,
        "stopped_early": stopped_early,
        "wall_time_s": round(time.time() - t0, 1),
        "history": history,
        "algorithm": "TQC (sb3_contrib)",
        "note": ("observation, action mapping, architecture, hyperparameters and "
                 "scenario distribution identical to candidate A; only _get_reward differs"),
    }
    (run_dir / "ablation_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nwrote {run_dir / 'ablation_meta.json'}")
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v-min", type=float, default=None,
                   help="variant S only: lower speed bound in m/s (default 100)")
    p.add_argument("--v-max", type=float, default=None,
                   help="variant S only: upper speed bound in m/s (default 163, "
                        "the A320 performance ceiling)")
    p.add_argument("--variant", default="B", choices=["A", "B", "C", "S"],
                   help="reward candidate to train. A is the protected reference and "
                        "may only be trained when --delta-v-max differs from the frozen "
                        "value, which makes it a different experiment (speed envelope) "
                        "rather than retraining the reference.")
    p.add_argument("--delta-v-max", type=float, default=MDP["delta_v_max_ms"],
                   help=f"speed authority in m/s about the 150 m/s nominal "
                        f"(default {MDP['delta_v_max_ms']} -> [135,165]; "
                        f"50 -> [100,200])")
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--train-seed", type=int, default=DEV_TRAIN_SEED)
    p.add_argument("--warmstart", default=None,
                   help="checkpoint to warm-start from (default: the frozen final SA policy)")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES,
                   help="development evaluation size at each checkpoint")
    p.add_argument("--fail-fast-completion", type=float, default=FAIL_FAST_COMPLETION,
                   help="abort if completion falls below this after 100k steps; "
                        "0 disables (a small eval makes this figure very noisy)")
    args = p.parse_args()

    if args.variant != "S" and (args.v_min is not None or args.v_max is not None):
        raise SystemExit("--v-min/--v-max apply only to --variant S")
    if args.variant == "A" and args.delta_v_max == MDP["delta_v_max_ms"]:
        raise SystemExit(
            "Refusing to retrain candidate A at the frozen speed envelope: that is "
            "the protected reference. Train A only with a different --delta-v-max "
            "(a speed-envelope experiment), or pass --variant B/C.")

    if args.warmstart is None:
        from competition_agent.inference.registry import resolve_entry
        args.warmstart = str(REPO_ROOT / resolve_entry("sa")["checkpoint"])

    if args.variant == "S":
        tag = (f"speed_envelope_v{100.0 if args.v_min is None else args.v_min:g}"
               f"_{163.0 if args.v_max is None else args.v_max:g}")
    elif args.delta_v_max != MDP["delta_v_max_ms"]:
        tag = f"speed_envelope_d{args.delta_v_max:g}_reward{args.variant}"
    else:
        tag = f"reward_ablation_{args.variant}"
    run_dir = Path(args.run_dir) if args.run_dir else (
        REPO_ROOT / "runs" / "finalization" / f"{tag}_{datetime.now():%Y%m%d_%H%M%S}")
    train_variant(args.variant, args.steps, args.n_envs, args.device,
                  run_dir, args.warmstart, args.train_seed, args.delta_v_max,
                  args.fail_fast_completion, args.eval_episodes,
                  args.v_min, args.v_max)


if __name__ == "__main__":
    main()
