"""Fixed C0 -> C1 -> C1.5 -> C2 Curriculum Pipeline.

Mirrors the old working curriculum approach (train_c0_sa -> train_c1_sa -> train_c1_5_sa -> train_c2_sa)
but uses the current MarginRewardEnv + VecNormalize reward system.

Stage structure:
  C0  -- 0 intruders, 0 obstacles   -- learn navigation
  C1  -- 0 intruders, 5 obstacles   -- learn obstacle avoidance
  C1.5-- 4 intruders, 5 obstacles   -- learn moderate traffic avoidance
  C2  -- 10 intruders, 5 obstacles  -- learn full competition

Each stage warm-starts from the best checkpoint of the previous stage.
VecNormalize statistics are reset at each stage transition to avoid stale stats.

Run:
    uv run python -m competition_agent.training.train_fixed_curriculum [--n-envs 8] [--total-steps 2000000]
    uv run python -m competition_agent.training.train_fixed_curriculum --resume-from-c1 runs/<c0_run>
    uv run python -m competition_agent.training.train_fixed_curriculum --resume-from-c2 runs/<c1_5_run>
"""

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

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

import bluesky_gym
from competition_agent.models.entity_attention import EntityAttentionExtractor
from competition_agent.curriculum.config import RewardConfig
from competition_agent.curriculum.margin_reward import MarginRewardEnv

bluesky_gym.register_envs()
SEED = 42

STAGES = [
    dict(name="C0",  n_intruders=0,  n_obstacles=0,  label="Navigation Only"),
    dict(name="C1",  n_intruders=0,  n_obstacles=5,  label="Navigation + Obstacles"),
    dict(name="C15", n_intruders=4,  n_obstacles=5,  label="Moderate Traffic (4 intruders)"),
    dict(name="C2",  n_intruders=10, n_obstacles=5,  label="Full Competition (10 intruders)"),
]

POLICY_KWARGS = dict(
    features_extractor_class=EntityAttentionExtractor,
    features_extractor_kwargs=dict(),
    net_arch=dict(pi=[256, 256], vf=[256, 256]),
)

PPO_KWARGS = dict(
    gamma=0.995,
    gae_lambda=0.95,
    learning_rate=2.5e-4,
    clip_range=0.15,
    batch_size=256,
    n_epochs=6,
    ent_coef=0.02,
    vf_coef=0.5,
    max_grad_norm=0.5,
    target_kl=None,
    verbose=1,
)


def make_env_fn(n_intruders, n_obstacles, reward_cfg):
    def _thunk():
        return Monitor(MarginRewardEnv(
            reward_config=reward_cfg,
            max_intruders=10,
            n_intruders=n_intruders,
            n_obstacles=n_obstacles,
        ))
    return _thunk


def create_vec_env(n_intruders, n_obstacles, n_envs, reward_cfg):
    fns = [make_env_fn(n_intruders, n_obstacles, reward_cfg) for _ in range(n_envs)]
    base = DummyVecEnv(fns) if n_envs == 1 else SubprocVecEnv(fns, start_method="spawn")
    return VecNormalize(base, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=reward_cfg.gamma)


def compute_n_steps(n_envs, target=4096, batch_size=256):
    raw = max(64, target // n_envs)
    for c in range(raw, raw + 500):
        if (c * n_envs) % batch_size == 0:
            return c
    return raw


def quick_eval(n_intruders, n_obstacles, reward_cfg, model_path, n_episodes=50, seed=1000):
    env = MarginRewardEnv(reward_config=reward_cfg, max_intruders=10,
                          n_intruders=n_intruders, n_obstacles=n_obstacles)
    model = PPO.load(str(model_path))
    reached = 0
    total_intrusion_time = 0.0
    total_obs_events = 0
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed if ep == 0 else None)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        reached += int(info.get("waypoint_reached", 0))
        total_intrusion_time += float(info.get("intrusion_time", 0.0))
        total_obs_events += int(info.get("restricted_area_events", 0))
    env.close()
    cr = reached / n_episodes
    print(f"  Quick eval ({n_episodes} eps): completion={cr*100:.1f}%  "
          f"mean_intrusion={total_intrusion_time/n_episodes:.1f}s  "
          f"total_obs_events={total_obs_events}")
    return cr


def train_stage(stage_cfg, timesteps, n_envs, reward_cfg, run_dir, warmstart_path=None, device="auto"):
    name = stage_cfg["name"]
    n_intruders = stage_cfg["n_intruders"]
    n_obstacles = stage_cfg["n_obstacles"]
    label = stage_cfg["label"]

    print(f"\n{'='*70}")
    print(f"  STAGE {name}: {label}  ({n_intruders} intruders, {n_obstacles} obstacles)")
    print(f"  Timesteps: {timesteps:,}  n_envs={n_envs}  warmstart={warmstart_path or 'None'}")
    print(f"{'='*70}")

    stage_dir = run_dir / name
    stage_dir.mkdir(parents=True, exist_ok=True)

    train_env = create_vec_env(n_intruders, n_obstacles, n_envs, reward_cfg)
    n_steps = compute_n_steps(n_envs)

    if warmstart_path is not None:
        print(f"  Loading weights from: {warmstart_path}")
        model = PPO.load(
            str(warmstart_path),
            env=train_env,
            custom_objects={"n_steps": n_steps, "batch_size": 256,
                            "clip_range": 0.15, "n_epochs": 6,
                            "ent_coef": 0.02, "learning_rate": 2.5e-4,
                            "target_kl": None},
            device=device,
        )
        model.set_env(train_env)
        # Reset VecNormalize running stats -- old stage stats are stale
        train_env.ret_rms.mean = 0.0
        train_env.ret_rms.var = 1.0
        train_env.ret_rms.count = 1
        print("  VecNormalize stats reset for new stage.")
    else:
        model = PPO(
            "MultiInputPolicy", train_env,
            n_steps=n_steps, seed=SEED,
            policy_kwargs=POLICY_KWARGS,
            device=device,
            **PPO_KWARGS,
        )

    t0 = time.time()
    model.learn(total_timesteps=timesteps, progress_bar=False)
    elapsed = time.time() - t0
    fps = timesteps / elapsed

    ckpt_path = stage_dir / "best.zip"
    model.save(str(ckpt_path))
    train_env.save(str(stage_dir / "vecnorm.pkl"))
    train_env.close()

    print(f"\n  [{name}] Done in {elapsed:.0f}s ({fps:.0f} fps) -- saved to {ckpt_path}")
    cr = quick_eval(n_intruders, n_obstacles, reward_cfg, ckpt_path)

    meta = {
        "stage": name, "label": label, "n_intruders": n_intruders,
        "n_obstacles": n_obstacles, "timesteps": timesteps, "n_envs": n_envs,
        "completion_rate": cr, "fps": fps, "wall_time_s": elapsed,
        "warmstart": str(warmstart_path) if warmstart_path else None,
    }
    with open(stage_dir / "stage_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    return ckpt_path, cr


def parse_args():
    p = argparse.ArgumentParser(description="Fixed C0->C1->C1.5->C2 Curriculum")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--total-steps", type=int, default=2_000_000)
    p.add_argument("--device", default="auto")
    p.add_argument("--resume-from-c1",  type=str, default=None,
                   help="Path to run dir containing C0/best.zip to skip C0")
    p.add_argument("--resume-from-c15", type=str, default=None,
                   help="Path to run dir containing C1/best.zip to skip C0 and C1")
    p.add_argument("--resume-from-c2",  type=str, default=None,
                   help="Path to run dir containing C15/best.zip to skip C0, C1, and C1.5")
    p.add_argument("--c0-steps",  type=int, default=None)
    p.add_argument("--c1-steps",  type=int, default=None)
    p.add_argument("--c15-steps", type=int, default=None)
    p.add_argument("--c2-steps",  type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    reward_cfg = RewardConfig()

    budgets = {
        "C0":  args.c0_steps  or 100_000,
        "C1":  args.c1_steps  or 500_000,
        "C15": args.c15_steps or 500_000,
        "C2":  args.c2_steps  or 1_000_000,
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(f"runs/{ts}_fixed_curriculum")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[Fixed Curriculum] Run dir: {run_dir}")
    print(f"[Fixed Curriculum] Budgets: {budgets}  n_envs={args.n_envs}  device={args.device}")

    ckpt = None
    start_stage_idx = 0

    if args.resume_from_c2:
        start_stage_idx = 3
        ckpt = Path(args.resume_from_c2) / "C15" / "best.zip"
        if not ckpt.exists():
            ckpt = Path(args.resume_from_c2) / "best.zip"
        print(f"[Resume] Starting at C2, warmstart: {ckpt}")
    elif args.resume_from_c15:
        start_stage_idx = 2
        ckpt = Path(args.resume_from_c15) / "C1" / "best.zip"
        if not ckpt.exists():
            ckpt = Path(args.resume_from_c15) / "best.zip"
        print(f"[Resume] Starting at C1.5, warmstart: {ckpt}")
    elif args.resume_from_c1:
        start_stage_idx = 1
        ckpt = Path(args.resume_from_c1) / "C0" / "best.zip"
        if not ckpt.exists():
            ckpt = Path(args.resume_from_c1) / "best.zip"
        print(f"[Resume] Starting at C1, warmstart: {ckpt}")

    results = {}
    for stage_cfg in STAGES[start_stage_idx:]:
        stage_name = stage_cfg["name"]
        ckpt, cr = train_stage(
            stage_cfg=stage_cfg,
            timesteps=budgets[stage_name],
            n_envs=args.n_envs,
            reward_cfg=reward_cfg,
            run_dir=run_dir,
            warmstart_path=ckpt,
            device=args.device,
        )
        results[stage_name] = {"completion_rate": cr, "checkpoint": str(ckpt)}
        print(f"\n  [{stage_name}] completion={cr*100:.1f}%")

    print(f"\n{'='*70}")
    print("  FIXED CURRICULUM PIPELINE COMPLETE")
    for sn, r in results.items():
        print(f"  {sn}: completion={r['completion_rate']*100:.1f}%  -> {r['checkpoint']}")
    print(f"  Best competition model: {run_dir}/C2/best.zip")
    with open(run_dir / "pipeline_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
