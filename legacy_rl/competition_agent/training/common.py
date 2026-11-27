"""Shared training/evaluation machinery for the A3/A4/A5-SA ablation
sequence (competition_agent/training/train_a{3,4,5}_sa.py). Each script
only defines its own env-construction function and policy_kwargs; this
module owns evaluation, diagnostics, checkpointing, and the PPO run loop so
the three stages stay genuinely comparable (same eval protocol, same PPO
config, same rollout-size discipline) rather than silently drifting apart.
"""

import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

import checkpoint_utils
from competition_agent.logging import TelemetryCallback, BestModelCallback

SEED = 0
GAMMA = 0.995

EVAL_EPISODES = 10
SEED_EVAL_START = 1000

GLOBAL_ROLLOUT_SIZE = 4096
BATCH_SIZE = 256

PPO_KWARGS = dict(
    gamma=GAMMA, gae_lambda=0.95, learning_rate=3e-4, clip_range=0.2,
    n_epochs=5, ent_coef=0.005, vf_coef=0.5, max_grad_norm=0.5, target_kl=0.02,
    device="cpu",
)

METRIC_KEYS = [
    "waypoint_reached", "flight_time",
    "intrusion_events", "intrusion_time",
    "restricted_area_events", "time_in_restricted_area",
    "sector_exit_events", "time_outside_sector",
    "total_reward",
]


def compute_clean_n_steps(n_envs, target_rollout=GLOBAL_ROLLOUT_SIZE, batch_size=BATCH_SIZE):
    """Find n_steps such that total rollout (n_steps * n_envs) is a clean multiple
    of batch_size, eliminating SB3 truncated mini-batch warnings.
    """
    raw_n_steps = max(64, target_rollout // n_envs)
    for candidate in range(raw_n_steps, raw_n_steps + 500):
        if (candidate * n_envs) % batch_size == 0:
            return candidate
    return raw_n_steps


def make_train_env(make_env_fn, n_envs=1):
    env_fns = [make_env_fn for _ in range(n_envs)]
    if n_envs == 1:
        return DummyVecEnv(env_fns)
    return SubprocVecEnv(env_fns, start_method="spawn")


def evaluate_full_metrics(env, model, n_episodes=EVAL_EPISODES, seed_start=SEED_EVAL_START):
    """Official-protocol-style seeding (seed once, then continue the same
    RNG stream) plus action/reward-component diagnostics where the env
    supports them (PhysicsRewardEnv-derived envs expose
    _last_reward_components and _prev_goal_distance_for_reward; stock/
    observation-only envs won't, and diagnostics degrade gracefully).
    """
    records = []
    heading_actions, speed_actions, action_tv = [], [], []
    reward_component_sums = {}
    has_reward_components = hasattr(env, "_last_reward_components")
    has_goal_tracking = hasattr(env, "_prev_goal_distance_for_reward")
    goal_distance_deltas = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed_start if ep == 0 else None)
        start_goal_dist = env._prev_goal_distance_for_reward if has_goal_tracking else None
        terminated = truncated = False
        prev_action = np.zeros(2)
        ep_tv = 0.0
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            heading_actions.append(float(action[0]))
            speed_actions.append(float(action[1]))
            ep_tv += float(np.sum(np.abs(action - prev_action)))
            prev_action = action
            obs, _, terminated, truncated, info = env.step(action)
            if has_reward_components:
                for k, v in env._last_reward_components.items():
                    reward_component_sums[k] = reward_component_sums.get(k, 0.0) + v
        action_tv.append(ep_tv)
        if has_goal_tracking:
            goal_distance_deltas.append(start_goal_dist - env._prev_goal_distance_for_reward)
        records.append(info)

    summary = {}
    for key in METRIC_KEYS:
        vals = np.array([r[key] for r in records], dtype=float)
        summary[key] = (float(vals.mean()), float(vals.std()))

    diagnostics = {
        "mean_heading_action": float(np.mean(heading_actions)),
        "mean_abs_heading_action": float(np.mean(np.abs(heading_actions))),
        "mean_speed_action": float(np.mean(speed_actions)),
        "mean_abs_speed_action": float(np.mean(np.abs(speed_actions))),
        "mean_action_total_variation": float(np.mean(action_tv)),
    }
    if has_goal_tracking:
        diagnostics["mean_goal_distance_progress_m"] = float(np.mean(goal_distance_deltas))
    if has_reward_components:
        diagnostics["reward_components_mean_per_episode"] = {
            k: v / n_episodes for k, v in reward_component_sums.items()
        }
    return summary, diagnostics


def print_summary(label, summary, diagnostics):
    print(f"\n{label}")
    for key in METRIC_KEYS:
        mean, std = summary[key]
        print(f"  {key:28s} {mean:10.3f} +/- {std:.3f}")
    print("  -- diagnostics --")
    for key, val in diagnostics.items():
        if key == "reward_components_mean_per_episode":
            print("  reward components (mean per episode):")
            for ck, cv in val.items():
                print(f"    {ck:24s} {cv:10.3f}")
        else:
            print(f"  {key:32s} {val:10.4f}")


def run_training(run_name, make_env_fn, total_timesteps, n_envs=1, policy_kwargs=None,
                  extra_metadata=None, eval_episodes=None, eval_seed_start=None,
                  model_init_path=None):
    """Shared A3/A4/A5/A6/C0-SA run loop.

    Parameters
    ----------
    model_init_path : str or Path or None
        If provided, load this checkpoint and continue training from its
        weights rather than starting from random initialisation. Used for
        curriculum handoff (C0 -> C1 -> ... -> C4).
    """
    eval_episodes = EVAL_EPISODES if eval_episodes is None else eval_episodes
    eval_seed_start = SEED_EVAL_START if eval_seed_start is None else eval_seed_start

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    run_dir = checkpoint_utils.new_run_dir(run_name)
    print(f"\nInitialized run directory: {run_dir}")

    n_steps = compute_clean_n_steps(n_envs)

    train_env = make_train_env(make_env_fn, n_envs)
    if model_init_path is not None:
        # Warm-start: load weights from an existing checkpoint.
        # PPO must still be constructed with the correct n_envs/n_steps
        # before loading -- set_parameters replaces only the network weights.
        model = PPO("MultiInputPolicy", train_env, verbose=0, seed=SEED,
                    policy_kwargs=policy_kwargs or {}, n_steps=n_steps,
                    batch_size=BATCH_SIZE, **PPO_KWARGS)
        model = PPO.load(
            str(model_init_path), env=train_env,
            custom_objects={"n_steps": n_steps, "batch_size": BATCH_SIZE},
        )
        model.set_env(train_env)
        print(f"  Warm-started from: {model_init_path}")
    else:
        model = PPO("MultiInputPolicy", train_env, verbose=0, seed=SEED,
                    policy_kwargs=policy_kwargs or {}, n_steps=n_steps,
                    batch_size=BATCH_SIZE, **PPO_KWARGS)

    eval_env = make_env_fn()
    print(f"\nEvaluating untrained {run_name} policy over {eval_episodes} held-out episodes "
          f"(official-protocol seeding, first seed {eval_seed_start})...")
    before, before_diag = evaluate_full_metrics(eval_env, model, eval_episodes, eval_seed_start)
    print_summary(f"BEFORE (untrained {run_name} policy):", before, before_diag)
    eval_env.close()

    telemetry_cb = TelemetryCallback(csv_filepath=run_dir / "telemetry.csv")
    best_model_cb = BestModelCallback(
        eval_env_fn=make_env_fn,
        run_dir=run_dir,
        eval_freq=max(4096, (total_timesteps // 20) // 4096 * 4096),
        n_eval_episodes=5,
    )

    print(f"\ntraining {run_name} with n_envs={n_envs}, n_steps={n_steps} "
          f"(rollout={n_steps * n_envs}, target={GLOBAL_ROLLOUT_SIZE})")
    print(f"Logging step telemetry to: {run_dir / 'telemetry.csv'}")
    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, progress_bar=False, callback=[telemetry_cb, best_model_cb])
    elapsed = time.time() - t0
    fps = total_timesteps / elapsed
    train_env.close()

    eval_env2 = make_env_fn()
    print(f"\nEvaluating trained {run_name} policy over {eval_episodes} held-out episodes...")
    after, after_diag = evaluate_full_metrics(eval_env2, model, eval_episodes, eval_seed_start)
    print_summary(f"AFTER (trained {run_name} policy):", after, after_diag)
    print(f"\ntraining throughput: {fps:.1f} fps ({elapsed:.1f}s for {total_timesteps} timesteps, n_envs={n_envs})")

    metadata = {
        "name": run_name, "total_timesteps": total_timesteps, "seed": SEED,
        "n_envs": n_envs, "n_steps": n_steps, "gamma": GAMMA,
        "eval_episodes": eval_episodes, "eval_seed_start": eval_seed_start,
        "throughput_fps": fps, "train_wall_clock_s": elapsed,
        "before": before, "before_diagnostics": before_diag,
        "after": after, "after_diagnostics": after_diag,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    model_path = checkpoint_utils.save_run(run_dir, model, metadata)
    print(f"\nsaved policy to {model_path}")

    eval_env2.close()
    return before, before_diag, after, after_diag, model_path
