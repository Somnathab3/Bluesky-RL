"""Main entry point for training the performance-driven adaptive curriculum trainer.

Usage:
    python -m competition_agent.training.train_ppo_adaptive_sa --from-scratch [--n-envs 8]
    python -m competition_agent.training.train_ppo_adaptive_sa --resume runs/<run>/curriculum_state.json
    python -m competition_agent.training.train_ppo_adaptive_sa --smoke-test
    python -m competition_agent.training.train_ppo_adaptive_sa --from-scratch --stress-max-intruders 15
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

import bluesky_gym
from checkpoint_utils import new_run_dir
from stable_baselines3.common.monitor import Monitor
from competition_agent.models.entity_attention import EntityAttentionExtractor
from competition_agent.curriculum.config import CurriculumConfig, RewardConfig, compute_clean_n_steps
from competition_agent.curriculum.margin_reward import MarginRewardEnv
from competition_agent.curriculum.scheduler import CurriculumScheduler
from competition_agent.curriculum.evaluation import evaluate_curriculum_deterministic
from competition_agent.curriculum.callbacks import CheckpointManager
from competition_agent.curriculum.telemetry import CurriculumTelemetryLogger
from competition_agent.logging.csv_logger import TelemetryCallback

bluesky_gym.register_envs()
SEED = 42


def make_env_fn(n_intruders: int, n_obstacles: int, reward_cfg: RewardConfig, max_intruders: int):
    def _thunk():
        env = MarginRewardEnv(
            reward_config=reward_cfg,
            max_intruders=max_intruders,
            n_intruders=n_intruders,
            n_obstacles=n_obstacles,
        )
        return Monitor(env)
    return _thunk


def create_train_vec_env(n_intruders: int, n_obstacles: int, n_envs: int, reward_cfg: RewardConfig, max_intruders: int):
    env_fns = [make_env_fn(n_intruders, n_obstacles, reward_cfg, max_intruders) for _ in range(n_envs)]
    base_env = DummyVecEnv(env_fns) if n_envs == 1 else SubprocVecEnv(env_fns, start_method="spawn")
    return VecNormalize(base_env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=reward_cfg.gamma)


def get_stage_lr(stage: int) -> float:
    if stage <= 3:
        return 2.5e-4
    elif stage <= 7:
        return 2.0e-4
    else:
        return 1.5e-4


def parse_args():
    parser = argparse.ArgumentParser(description="Adaptive Curriculum Trainer for AI4REAL-NET")
    parser.add_argument("--from-scratch", action="store_true", help="Start fresh curriculum training from Stage 0")
    parser.add_argument("--resume", type=str, default=None, help="Path to curriculum_state.json to resume")
    parser.add_argument("--stress-max-intruders", type=int, default=None, help="Optional stress curriculum limit (e.g. 15)")
    parser.add_argument("--n-envs", type=int, default=8, help="Number of parallel environments")
    parser.add_argument("--total-timesteps", type=int, default=None, help="Max global timesteps limit")
    parser.add_argument("--smoke-test", action="store_true", help="Run 100k Stage 0 smoke test and exit")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Device for model computation")
    return parser.parse_args()


def main():
    args = parse_args()

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    reward_cfg = RewardConfig()
    max_obs_traffic = CurriculumConfig.MAX_OBS_TRAFFIC
    max_scenario_intruders = CurriculumConfig.MAX_SCENARIO_INTRUDERS
    n_steps = compute_clean_n_steps(args.n_envs, target_rollout=4096, batch_size=256)

    device_choice = "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    print(f"[Device] Using PyTorch device: {device_choice}")

    if args.resume:
        state_path = Path(args.resume)
        run_dir = state_path.parent
        scheduler, state_data = CurriculumScheduler.load_state(state_path)
        if "reward_weights" in state_data:
            reward_cfg = RewardConfig(**state_data["reward_weights"])
        print(f"[Resume] Loaded curriculum state from {state_path}")
        print(f"[Resume] Stage={scheduler.stage}, Intruders={scheduler.current_intruders}, Global Timesteps={scheduler.global_timesteps}")
    else:
        run_dir = new_run_dir("ppo_adaptive_sa")
        scheduler = CurriculumScheduler(
            initial_stage=0,
            stress_max_intruders=args.stress_max_intruders,
            max_intruders=max_scenario_intruders,
        )
        print(f"[New Run] Initialized run directory: {run_dir}")

    # Create initial persistent vector environment after scheduler is initialized
    init_spec = scheduler.get_stage_spec()
    train_env = create_train_vec_env(
        n_intruders=init_spec.n_intruders,
        n_obstacles=init_spec.n_obstacles,
        n_envs=args.n_envs,
        reward_cfg=reward_cfg,
        max_intruders=max_obs_traffic,
    )
    current_env_intruders = init_spec.n_intruders
    current_env_obstacles = init_spec.n_obstacles

    if args.resume:
        # Load PPO model
        model_path = run_dir / "latest.zip"
        if not model_path.exists():
            model_path = run_dir / "model.zip"
        vec_norm_path = run_dir / "vec_normalize.pkl"
        if vec_norm_path.exists():
            train_env = VecNormalize.load(str(vec_norm_path), venv=train_env.venv)
            train_env.training = True
            train_env.norm_obs = False
            train_env.norm_reward = True
        model = PPO.load(str(model_path), env=train_env, device=device_choice)
        assert abs(model.gamma - reward_cfg.gamma) < 1e-12, f"PPO gamma ({model.gamma}) != reward gamma ({reward_cfg.gamma})"
        print(f"[Resume] Loaded policy weights from {model_path}")

    else:
        policy_kwargs = dict(
            features_extractor_class=EntityAttentionExtractor,
            features_extractor_kwargs=dict(),
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
        )

        model = PPO(
            "MultiInputPolicy",
            train_env,
            gamma=reward_cfg.gamma,
            gae_lambda=0.95,
            learning_rate=2.5e-4,
            clip_range=0.15,
            n_steps=n_steps,
            batch_size=256,
            n_epochs=6,
            ent_coef=0.02,
            vf_coef=0.5,
            max_grad_norm=0.5,
            target_kl=None,
            seed=SEED,
            tensorboard_log=str(run_dir / "tb"),
            policy_kwargs=policy_kwargs,
            verbose=1,
            device=device_choice,
        )
        print(f"[New Run] Initialized monolithic PPO policy (n_steps={n_steps}, batch_size=256, rollout={n_steps * args.n_envs}, seed={SEED}).")

    checkpoint_mgr = CheckpointManager(run_dir)
    telemetry_logger = CurriculumTelemetryLogger(run_dir / "eval_telemetry.csv")
    telemetry_cb = TelemetryCallback(
        csv_filepath=run_dir / "step_telemetry.csv",
        scheduler=scheduler,
        telemetry_logger=telemetry_logger,
    )

    max_global_timesteps = args.total_timesteps or (100_000 if args.smoke_test else 20_000_000)

    print("\n============================================================")
    print(f"Starting Training-Driven Adaptive Curriculum (Stage {scheduler.stage}, {init_spec.n_intruders} Intruders, {init_spec.n_obstacles} Obstacles)")
    print("============================================================\n")

    while scheduler.global_timesteps < max_global_timesteps:
        current_stage = scheduler.stage
        current_lr = get_stage_lr(current_stage)
        if hasattr(model, "policy") and hasattr(model.policy, "optimizer"):
            for param_group in model.policy.optimizer.param_groups:
                param_group["lr"] = current_lr

        spec = scheduler.get_stage_spec()
        chunk_size = spec.chunk_timesteps
        if args.smoke_test:
            chunk_size = 100_000

        # Re-create vector env ONLY when stage intruder or obstacle count changes upon promotion
        if spec.n_intruders != current_env_intruders or spec.n_obstacles != current_env_obstacles:
            print(f"[Curriculum] Updating train_env for stage {current_stage}: {spec.n_intruders} Intruders, {spec.n_obstacles} Obstacles")
            old_ret_rms = train_env.ret_rms
            train_env.close()
            train_env = create_train_vec_env(
                n_intruders=spec.n_intruders,
                n_obstacles=spec.n_obstacles,
                n_envs=args.n_envs,
                reward_cfg=reward_cfg,
                max_intruders=max_obs_traffic,
            )
            train_env.ret_rms = old_ret_rms
            current_env_intruders = spec.n_intruders
            current_env_obstacles = spec.n_obstacles
            model.set_env(train_env)

        print(f"\n--- Training Stage {current_stage} ({spec.n_intruders} Intruders, {spec.n_obstacles} Obstacles) | Target Chunk {chunk_size} steps ---")
        
        before_steps = model.num_timesteps
        model.learn(
            total_timesteps=chunk_size,
            reset_num_timesteps=False,
            callback=telemetry_cb,
        )
        scheduler.global_timesteps = model.num_timesteps
        scheduler.save_state(run_dir / "curriculum_state.json", reward_cfg)

        if args.smoke_test or scheduler.stage == 99:
            break

    train_env.close()

    # Final Deterministic Validation Evaluation (200 episodes)
    final_stage = min(scheduler.stage, 10)
    final_spec = scheduler.get_stage_spec()
    print(f"\n============================================================")
    print(f"Running Final Deterministic Validation (Stage {final_stage}, {final_spec.n_intruders} Intruders, {final_spec.n_obstacles} Obstacles, 200 episodes)...")
    print(f"============================================================\n")
    eval_env = MarginRewardEnv(
        reward_config=reward_cfg,
        max_intruders=max_obs_traffic,
        n_intruders=final_spec.n_intruders,
        n_obstacles=final_spec.n_obstacles,
    )
    final_metrics = evaluate_curriculum_deterministic(
        eval_env, model,
        n_episodes=200 if not args.smoke_test else 20,
        seed_start=scheduler.eval_seed,
    )
    eval_env.close()

    print(f"Final Eval Completion: {final_metrics['completion_rate']:.2f} | Intrusion Events: {final_metrics['intrusion_events']} | Intrusion Time: {final_metrics['intrusion_time']:.1f}s | Restricted: {final_metrics['restricted_area_events']} | Sector: {final_metrics['sector_exit_events']} | Min Sep: {final_metrics['mean_min_separation_nm']:.2f} NM")
    telemetry_logger.log_evaluation(final_stage, scheduler.current_intruders, scheduler.global_timesteps, final_metrics)
    checkpoint_mgr.update(model, final_metrics, scheduler, True, final_stage)
    scheduler.save_state(run_dir / "curriculum_state.json", reward_cfg)

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()
