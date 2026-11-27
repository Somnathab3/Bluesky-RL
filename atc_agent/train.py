"""Curriculum trainer: C0 -> C1 -> C15 -> C2 with pinned development evaluation.

    python -m atc_agent.train --run-name v2_base
    python -m atc_agent.train --run-name v2_bc --init-actor runs/distill/actor_bc.pt
    python -m atc_agent.train --run-name v2_delta --heading-mode delta   # ablation

Each stage warm-starts from the previous stage's final checkpoint. Every
``eval_every`` steps the current policy is evaluated on the pinned scenario
list of the development seed (never 42) and the checkpoint, metrics and a
running "best by clean count" pointer are written to the run directory.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
from sb3_contrib import TQC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from .config import (CURRICULUM, DEFAULT_MIX, ActionConfig, ObsConfig, ReplayConfig, RewardConfig, TrainConfig,
                     assert_seed_allowed)
from .env import make_env
from .evaluation import evaluate, materialize, save_result, summarize
from .model import policy_kwargs
from .algo import TQCBC
from .policy import Policy


def _env_thunk(stage, obs_cfg, action_cfg, reward_cfg, replay_cfg, teacher_labels=False):
    def thunk():
        torch.set_num_threads(1)
        return Monitor(make_env(n_intruders=stage.n_intruders, n_obstacles=stage.n_obstacles,
                                scenario_mix=stage.scenario_mix, obs_cfg=obs_cfg,
                                action_cfg=action_cfg, reward_cfg=reward_cfg, replay_cfg=replay_cfg,
                                teacher_labels=teacher_labels))
    return thunk


def _write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))


def _save(model, vec, path_stem):
    model.save(str(path_stem) + ".zip")
    vec.save(str(path_stem) + "_vecnorm.pkl")


def _eval(model_stem, stage, tcfg, run_dir, tag, pinned, seed=None, mode=None):
    pol = Policy(str(model_stem) + ".zip", str(model_stem) + "_vecnorm.pkl", device=tcfg.device)
    scenarios, manifest = pinned
    seed = tcfg.eval_seed if seed is None else seed
    df, _ = evaluate(pol, len(scenarios), seed, n_workers=tcfg.eval_workers,
                     mode=(mode or ("official" if seed == 42 else "dev")),
                     env_kwargs=dict(n_intruders=stage.n_intruders, n_obstacles=stage.n_obstacles),
                     scenarios=scenarios, manifest=manifest, verbose=False)
    summary = summarize(df, manifest)
    save_result(run_dir / "eval" / tag, df, manifest, summary)
    return summary


def train(args):
    if args.bc_weight_final is None:
        args.bc_weight_final = args.bc_weight
    if args.official_selection:
        args.eval_seed = 42
    tcfg = TrainConfig(n_envs=args.n_envs, eval_every=args.eval_every, eval_seed=args.eval_seed,
                       device=args.device, init_actor=args.init_actor, gradient_steps=args.gradient_steps,
                       ent_coef=args.ent_coef, batch_size=args.batch_size, learning_rate=args.lr)
    assert_seed_allowed(tcfg.eval_seed, "official" if args.official_selection else "dev")
    obs_cfg = ObsConfig(use_intruder_routes=not args.no_routes, rich_fan=args.rich_fan)
    action_cfg = ActionConfig(heading_mode=args.heading_mode)
    reward_cfg = RewardConfig(terminate_on_violation=args.terminate_on_violation)
    replay_cfg = ReplayConfig(enabled=not args.no_replay)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path("runs") / f"{stamp}_{args.run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env_config = {"obs": asdict(obs_cfg), "action": asdict(action_cfg), "reward": asdict(reward_cfg),
                  "replay": asdict(replay_cfg), "train": asdict(tcfg)}
    _write(run_dir / "env_config.json", env_config)
    print(f"[train] run dir {run_dir}", flush=True)

    if args.ramp is not None:
        from .config import StageSpec
        stages = [StageSpec(f"R{k}", k, 5, args.ramp_steps, DEFAULT_MIX if k >= args.ramp_mix_from else None, 100 if k < 10 else 200)
                  for k in range(args.ramp_from, args.ramp + 1)]
        print(f"[train] intruder ramp: {[s.name for s in stages]} ({args.ramp_steps:,} steps each, rehearsal from {args.rehearsal_min})", flush=True)
    else:
        stages = [s for s in CURRICULUM if s.name in args.stages]
    budgets = {s.name: (args.budget.get(s.name) or s.timesteps) for s in stages}
    warmstart = Path(args.resume) if args.resume else None
    history = []
    best = {"clean": -1, "path": None, "stage": None}

    for stage in stages:
        print(f"\n===== stage {stage.name}: {stage.n_intruders} intruders, {stage.n_obstacles} obstacles, "
              f"{budgets[stage.name]:,} steps =====", flush=True)
        stage_dir = run_dir / stage.name
        stage_dir.mkdir(exist_ok=True)
        (stage_dir / "env_config.json").write_text((run_dir / "env_config.json").read_text())
        replay_here = replay_cfg if stage.name >= tcfg.replay_from_stage or stage.name in ("C15", "C2") else ReplayConfig(enabled=False)
        if args.fastsim > 0:
            from .fastvec import FastVecEnv
            pool_kwargs = {}
            if args.seed42_pool > 0:
                pool_sc, _ = materialize(1000, 42, 10, 5)
                pool_kwargs = dict(pool=pool_sc, pool_prob=args.seed42_pool)
                print(f"  training pool: official seed-42 scenarios with probability {args.seed42_pool} (doomed excluded)", flush=True)
            vec = FastVecEnv(args.fastsim, device="cuda", teacher_labels=args.teacher_labels, **pool_kwargs,
                             train_margins=args.train_margins,
                             obs_cfg=obs_cfg, action_cfg=action_cfg, reward_cfg=reward_cfg, replay_cfg=replay_here,
                             n_intruders=stage.n_intruders, n_obstacles=stage.n_obstacles, scenario_mix=stage.scenario_mix,
                             seed=tcfg.train_seed + hash(stage.name) % 1000,
                             rehearsal_min_intruders=(args.rehearsal_min if args.ramp is not None else None))
            n_envs_here = args.fastsim
        else:
            vec = SubprocVecEnv([_env_thunk(stage, obs_cfg, action_cfg, reward_cfg, replay_here, args.teacher_labels)
                                 for _ in range(tcfg.n_envs)], start_method="spawn")
            n_envs_here = tcfg.n_envs
        # No running reward normalisation: the reward carries a fixed scale
        # (RewardConfig.reward_scale). VecNormalize is kept only so the
        # checkpoint format stays uniform (norm_obs=False, norm_reward=False).
        vec = VecNormalize(vec, norm_obs=False, norm_reward=False, gamma=reward_cfg.gamma)

        algo_cls = TQCBC if args.bc_weight > 0 else TQC
        if warmstart is not None:
            model = algo_cls.load(str(warmstart), env=vec, device=tcfg.device,
                                  custom_objects={"learning_rate": tcfg.learning_rate,
                                                  "learning_starts": tcfg.learning_starts,
                                                  "bc_weight": args.bc_weight})
            model.set_env(vec)
            if args.teacher_labels:
                from .teacher_buffer import TeacherDictReplayBuffer
                model.replay_buffer_class = TeacherDictReplayBuffer
                model.replay_buffer = TeacherDictReplayBuffer(model.buffer_size, model.observation_space,
                                                              model.action_space, device=model.device, n_envs=n_envs_here)
            if args.bc_weight > 0:
                model.bc_weight = args.bc_weight
                model.set_teacher_from_actor()
                print(f"  BC regulariser toward the stage-start actor, weight {args.bc_weight}", flush=True)
            vec.ret_rms.mean, vec.ret_rms.var, vec.ret_rms.count = 0.0, 1.0, 1
            print(f"  warm start from {warmstart}", flush=True)
        else:
            extra = {"bc_weight": args.bc_weight} if args.bc_weight > 0 else {}
            if args.teacher_labels:
                from .teacher_buffer import TeacherDictReplayBuffer
                extra["replay_buffer_class"] = TeacherDictReplayBuffer
            model = algo_cls("MultiInputPolicy", vec, seed=tcfg.train_seed, gamma=reward_cfg.gamma, **extra,
                        learning_rate=tcfg.learning_rate, buffer_size=tcfg.buffer_size,
                        learning_starts=tcfg.learning_starts, batch_size=tcfg.batch_size,
                        train_freq=(1, "step"), gradient_steps=tcfg.gradient_steps, tau=tcfg.tau,
                        ent_coef=tcfg.ent_coef, top_quantiles_to_drop_per_net=tcfg.top_quantiles_to_drop,
                        policy_kwargs=policy_kwargs(tcfg.net_arch, tcfg.n_quantiles, tcfg.n_critics),
                        device=tcfg.device, verbose=0)
            if tcfg.init_actor:
                state = torch.load(tcfg.init_actor, map_location=model.device)
                missing, unexpected = model.actor.load_state_dict(state, strict=False)
                print(f"  actor initialised from {tcfg.init_actor} (missing {len(missing)}, unexpected {len(unexpected)})", flush=True)
                if args.bc_weight > 0:
                    model.set_teacher_from_actor()
                    print(f"  BC regulariser toward the cloned actor, weight {args.bc_weight}", flush=True)
                # SB3 resets every optimizer's lr from the schedule on each train() call;
                # disable that so per-optimizer rates below stick.
                model._update_learning_rate = lambda optimizers: None
                for g in model.actor.optimizer.param_groups:
                    g["lr"] = 0.0 if args.actor_freeze_steps > 0 else args.actor_lr
                if model.ent_coef_optimizer is not None:
                    for g in model.ent_coef_optimizer.param_groups:
                        g["lr"] = 0.0 if args.actor_freeze_steps > 0 else tcfg.learning_rate
                print(f"  actor frozen for the first {args.actor_freeze_steps:,} steps, then actor lr {args.actor_lr}", flush=True)

        print(f"  model device: {model.device}  (cuda available: {torch.cuda.is_available()})", flush=True)
        # training-time logging (episode return, lengths, losses, bc term) to <stage_dir>/progress.csv
        from stable_baselines3.common.logger import configure as _configure
        model.set_logger(_configure(str(stage_dir), ["csv"]))
        if warmstart is not None and args.warmup_steps > 0:
            # Fill the fresh replay buffer with the current policy before any
            # gradient step. Updating a loaded critic on batches drawn from a
            # few dozen transitions is what eroded C1's obstacle skill at the
            # start of C15 (restricted 6 -> 31 while traffic was learned).
            model.gradient_steps = 0
            model.learn(total_timesteps=args.warmup_steps, reset_num_timesteps=False, progress_bar=False)
            model.gradient_steps = tcfg.gradient_steps
            print(f"  buffer warm-up: {args.warmup_steps:,} steps, no gradients", flush=True)
        n_eval = args.eval_episodes or stage.eval_episodes
        pinned = materialize(n_eval, tcfg.eval_seed, stage.n_intruders, stage.n_obstacles)
        total = budgets[stage.name]
        done_steps = 0
        t0 = time.time()
        chunk_i = 0
        stage_best = (-1, None)
        while done_steps < total:
            chunk = min(tcfg.eval_every, total - done_steps)
            if args.bc_weight > 0 and hasattr(model, "bc_weight"):
                frac = done_steps / max(total, 1)
                model.bc_weight = args.bc_weight + (args.bc_weight_final - args.bc_weight) * frac
            model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
            done_steps += chunk
            if tcfg.init_actor and warmstart is None and 0 < args.actor_freeze_steps <= done_steps and not getattr(model, "_actor_unfrozen", False):
                for g in model.actor.optimizer.param_groups:
                    g["lr"] = args.actor_lr
                if model.ent_coef_optimizer is not None:
                    for g in model.ent_coef_optimizer.param_groups:
                        g["lr"] = tcfg.learning_rate
                model._actor_unfrozen = True
                print(f"  actor unfrozen at {done_steps:,} steps (lr {args.actor_lr})", flush=True)
            chunk_i += 1
            stem = stage_dir / f"step_{done_steps:08d}"
            _save(model, vec, stem)
            fps = done_steps / max(time.time() - t0, 1e-6)
            summary = _eval(stem, stage, tcfg, run_dir, f"{stage.name}_{done_steps:08d}", pinned)
            row = {"stage": stage.name, "steps": done_steps, "fps": round(fps, 1),
                   "bc_weight": getattr(model, "bc_weight", None), **summary}
            history.append(row)
            _write(run_dir / "history.json", history)
            print(f"  [{stage.name} {done_steps:>9,}] fps {fps:5.0f}  clean {summary['clean']}/{summary['episodes']}"
                  f"  comp {summary['completion']:.3f}  intr {summary['intrusion_episodes']}"
                  f"  rest {summary['restricted_episodes']}  sect {summary['sector_episodes']}"
                  f"  ft {summary['mean_flight_time']:.0f}", flush=True)
            sim = getattr(getattr(vec, "venv", None), "sim", None)
            ps = sim.pool_stats() if sim is not None and hasattr(sim, "pool_stats") else None
            if ps:
                np.save(stage_dir / f"pool_fail_{done_steps:08d}.npy", sim.pool_fail)
                print(f"  [{stage.name} pool] {ps['failing']}/{ps['pool']} scenarios with failure score >= 1, "
                      f"{ps['hard']} >= 3, mean sampling weight {ps['mean_weight']:.2f}, max score {ps['max_score']:.1f}", flush=True)
            if summary["clean"] > stage_best[0]:
                stage_best = (summary["clean"], stem)
            if stage.name == stages[-1].name and summary["clean"] > best["clean"]:
                best = {"clean": summary["clean"], "path": str(stem), "stage": stage.name}
                _write(run_dir / "best.json", best)

        _save(model, vec, stage_dir / "final")
        # hand the BEST checkpoint of the stage to the next one, not the last
        # (C15 lost 30 clean episodes in its final chunk on 2026-10-15)
        warmstart = Path(str(stage_best[1]) + ".zip") if stage_best[1] is not None else stage_dir / "final.zip"
        print(f"  stage {stage.name} best checkpoint: {warmstart} ({stage_best[0]} clean)", flush=True)
        if args.hidden_proxy_eval > 0 and stage_best[1] is not None:
            # the organisers re-evaluate leading entries on hidden seeds: score the selected checkpoint on
            # an untouched seed as a proxy, so a drop relative to the selection seed is visible early
            proxy = materialize(args.hidden_proxy_eval, 3042, stage.n_intruders, stage.n_obstacles)
            sp = _eval(stage_best[1], stage, tcfg, run_dir, f"{stage.name}_proxy3042", proxy, seed=3042, mode="dev")
            history.append({"stage": stage.name, "steps": done_steps, "proxy_seed": 3042, **sp})
            _write(run_dir / "history.json", history)
            print(f"  [{stage.name} hidden-proxy seed3042/{args.hidden_proxy_eval}] clean {sp['clean']}/{sp['episodes']} (ceiling {sp['ceiling']})"
                  f"  comp {sp['completion']:.3f}  intr {sp['intrusion_episodes']}  rest {sp['restricted_episodes']}  sect {sp['sector_episodes']}", flush=True)
        if args.seed42_eval > 0:
            # progress report on the official set (first N scenarios of seed 42, 10 intruders / 5 obstacles).
            # Reported, never used for selection: selection stays on the development seed above.
            pol42 = Policy(str(warmstart), str(warmstart).replace(".zip", "_vecnorm.pkl"), device=tcfg.device)
            sc42, man42 = materialize(args.seed42_eval, 42, 10, 5)
            df42, _ = evaluate(pol42, args.seed42_eval, 42, n_workers=tcfg.eval_workers, mode="official",
                               env_kwargs=dict(n_intruders=10, n_obstacles=5), scenarios=sc42, manifest=man42, verbose=False)
            s42 = summarize(df42, man42)
            save_result(run_dir / "eval" / f"{stage.name}_seed42", df42, man42, s42)
            history.append({"stage": stage.name, "steps": done_steps, "seed42": True, **s42})
            _write(run_dir / "history.json", history)
            print(f"  [{stage.name} seed42/{args.seed42_eval}] clean {s42['clean']}/{s42['episodes']} (ceiling {s42['ceiling']})  comp {s42['completion']:.3f}"
                  f"  intr {s42['intrusion_episodes']}  rest {s42['restricted_episodes']}  sect {s42['sector_episodes']}", flush=True)
        vec.close()
        del model

    print(f"\n[train] done. best final-stage checkpoint: {best}", flush=True)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=100_000)
    p.add_argument("--eval-seed", type=int, default=2042)
    p.add_argument("--device", default="auto")
    p.add_argument("--gradient-steps", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--stages", nargs="+", default=["C0", "C1", "C15", "C2"])
    p.add_argument("--budget", type=json.loads, default={}, help='e.g. \'{"C2": 2000000}\'')
    p.add_argument("--resume", default=None, help="checkpoint .zip to warm-start the first listed stage from")
    p.add_argument("--init-actor", default=None)
    p.add_argument("--heading-mode", choices=["residual", "delta"], default="residual")
    p.add_argument("--no-routes", action="store_true")
    p.add_argument("--rich-fan", action="store_true", help="add the MPC teacher's forecast (mpc_fan) to the observation")
    p.add_argument("--no-replay", action="store_true")
    p.add_argument("--terminate-on-violation", action="store_true")
    p.add_argument("--actor-freeze-steps", type=int, default=0,
                   help="with --init-actor: keep the cloned actor fixed while the critic learns its values")
    p.add_argument("--bc-weight", type=float, default=0.0,
                   help="> 0 uses TQCBC: actor loss gets bc_weight * ||pi - pi_teacher||^2 (TD3+BC style)")
    p.add_argument("--seed42-eval", type=int, default=0,
                   help="after each stage, score its best checkpoint on the first N official seed-42 scenarios (report only)")
    p.add_argument("--train-margins", type=json.loads, default={},
                   help='FastSim only: inflate training observations, e.g. {"obstacle_nm": 2.0, "traffic_nm": 1.0, "cone_nm": 2.0}')
    p.add_argument("--seed42-pool", type=float, default=0.0,
                   help="FastSim only: probability that a training reset draws from the official seed-42 scenario pool (user decision)")
    p.add_argument("--eval-episodes", type=int, default=0, help="override the per-stage number of pinned evaluation scenarios")
    p.add_argument("--official-selection", action="store_true",
                   help="evaluate and select checkpoints on the official seed-42 scenario set (user decision; see docs)")
    p.add_argument("--hidden-proxy-eval", type=int, default=0,
                   help="after each stage, also score the selected checkpoint on N scenarios of seed 3042 (report only)")
    p.add_argument("--ramp", type=int, default=None, help="intruder ramp curriculum up to this many intruders (stages R0..Rk)")
    p.add_argument("--ramp-from", type=int, default=0)
    p.add_argument("--ramp-steps", type=int, default=1_000_000)
    p.add_argument("--ramp-mix-from", type=int, default=10, help="ramp: use the hard-case scenario mix from this intruder count on")
    p.add_argument("--lr", type=float, default=3e-4, help="learning rate for all optimizers (actor lr after an --init-actor freeze is --actor-lr)")
    p.add_argument("--rehearsal-min", type=int, default=0, help="ramp: each scenario keeps uniform[min, k] of the k intruders")
    p.add_argument("--fastsim", type=int, default=0,
                   help="> 0: train in the GPU replica with this many environments (evaluation stays on BlueSky)")
    p.add_argument("--teacher-labels", action="store_true",
                   help="label every visited state with the MPC decision and regularise toward it (DAgger inside RL)")
    p.add_argument("--bc-weight-final", type=float, default=None,
                   help="anneal bc_weight linearly to this value over each stage (default: constant)")
    p.add_argument("--ent-coef", default="auto_0.1",
                   help="SB3 ent_coef; a fixed small value (e.g. 0.005) protects a cloned actor from noise growth")
    p.add_argument("--actor-lr", type=float, default=1e-4, help="actor learning rate after the freeze (with --init-actor)")
    p.add_argument("--warmup-steps", type=int, default=20_000,
                   help="steps collected without gradient updates after each warm start")
    return p.parse_args()


if __name__ == "__main__":
    train(parse())
