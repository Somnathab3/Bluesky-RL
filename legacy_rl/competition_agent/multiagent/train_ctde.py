"""Command-line entry point for MA zero-shot evaluation and gated CTDE training."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from competition_agent.multiagent.env import MultiAgentMarginEnv
from competition_agent.multiagent.evaluation import (
    evaluate_mappo_checkpoint,
    evaluate_matqc_checkpoint,
    evaluate_zero_shot,
    load_frozen_baselines,
)
from competition_agent.multiagent.mappo import MAPPOConfig, MAPPOTrainer
from competition_agent.multiagent.matqc import MATQCConfig, MATQCTrainer


ALGORITHMS = ("mappo", "masac", "matqc", "matd3", "matd7", "macrossq", "all")
ALL_ZERO_SHOT = [
    "ppo-c2", "sac-c2", "td3-c2", "tqc-v1-c2", "tqc-v2-c2hard", "crossq-c2"
]
DEFAULT_WARMSTART = {
    "mappo": ["ppo-c2"],
    "masac": ["sac-c2"],
    "matqc": ["tqc-v1-c2", "tqc-v2-c2hard"],
    "matd3": ["td3-c2"],
    "matd7": ["td7-c2"],
    "macrossq": ["crossq-c2"],
    "all": ALL_ZERO_SHOT,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=ALGORITHMS, default="mappo")
    parser.add_argument("--zero-shot", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--warmstart", default="auto")
    parser.add_argument("--training-seed", type=int, default=12345)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--agent-transition-budget", type=int, default=250000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--resume")
    parser.add_argument("--team-reward-mix", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output-dir")
    parser.add_argument("--evaluate-checkpoint")
    parser.add_argument("--evaluation-seed", type=int, default=1042)
    parser.add_argument(
        "--zero-shot-policies",
        nargs="+",
        choices=ALL_ZERO_SHOT,
        help="Explicit frozen policies; defaults to the algorithm-matched source(s)",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.training_seed == 42:
        raise SystemExit("training/development seed 42 is forbidden; it is final-report-only")
    if not 0.0 <= args.team_reward_mix <= 1.0:
        raise SystemExit("--team-reward-mix must be in [0, 1]")
    if args.evaluation_seed == 42:
        raise SystemExit("development evaluation seed 42 is final-report-only")
    if args.evaluate_checkpoint:
        if args.algo not in ("mappo", "matqc"):
            raise SystemExit(
                "custom checkpoint evaluation is currently implemented for MAPPO and MATQC"
            )
        if args.algo == "mappo":
            summary = evaluate_mappo_checkpoint(
                args.evaluate_checkpoint,
                scenario_count=args.eval_episodes,
                seed=args.evaluation_seed,
                device=args.device,
                output_dir=args.output_dir or "runs/multiagent_mappo/evaluation",
                workers=args.workers,
            )
        else:
            summary = evaluate_matqc_checkpoint(
                args.evaluate_checkpoint,
                scenario_count=args.eval_episodes,
                seed=args.evaluation_seed,
                device=args.device,
                output_dir=args.output_dir or "runs/multiagent_matqc/evaluation",
                workers=args.workers,
            )
        print(json.dumps(summary, indent=2), flush=True)
        return 0
    if args.zero_shot:
        policies = args.zero_shot_policies or DEFAULT_WARMSTART[args.algo]
        episodes = min(args.eval_episodes, 2) if args.smoke_test else args.eval_episodes
        summary = evaluate_zero_shot(
            policies,
            scenario_count=episodes,
            seed=args.training_seed,
            device=args.device,
            output_dir=args.output_dir or "runs/multiagent_zero_shot",
            workers=args.workers,
        )
        print(json.dumps(summary, indent=2), flush=True)
        return 0
    if args.algo not in ("mappo", "matqc"):
        raise SystemExit(
            f"{args.algo} training remains gated until MAPPO/MATQC smoke/pilot acceptance"
        )
    baselines = load_frozen_baselines()
    default_warmstart_id = "ppo-c2" if args.algo == "mappo" else "tqc-v1-c2"
    if args.warmstart == "auto":
        warmstart = baselines[default_warmstart_id]["model_path"]
    else:
        warmstart = args.warmstart
    run_dir = Path(args.output_dir) if args.output_dir else Path(
        f"runs/multiagent_{args.algo}"
    ) / datetime.now().strftime("%Y%m%d_%H%M%S")
    env = MultiAgentMarginEnv(n_agents=10, n_obstacles=5, max_intruders=10)
    try:
        if args.algo == "mappo":
            if args.smoke_test:
                config = MAPPOConfig(
                    rollout_steps=16, minibatch_timesteps=8, update_epochs=1,
                    team_reward_mix=args.team_reward_mix,
                )
                budget = min(args.agent_transition_budget, 10_000)
            else:
                config = MAPPOConfig(team_reward_mix=args.team_reward_mix)
                budget = args.agent_transition_budget
            trainer = MAPPOTrainer(
                env, warmstart_checkpoint=warmstart, config=config,
                device=args.device, training_seed=args.training_seed,
            )
            if args.resume:
                trainer.load(args.resume)
            summary = trainer.train(budget, run_dir)
            acceptance = {
                "finite_final_losses": all(
                    __import__("math").isfinite(summary["history"][-1][key])
                    for key in ("policy_loss", "value_loss", "entropy", "clip_fraction")
                ),
            }
        else:  # matqc
            if args.smoke_test:
                config = MATQCConfig(
                    learning_starts=200, batch_size=16, critic_warmup_transitions=500,
                    checkpoint_interval_transitions=2_000,
                )
                budget = min(args.agent_transition_budget, 10_000)
            else:
                config = MATQCConfig()
                budget = args.agent_transition_budget
            trainer = MATQCTrainer(
                env, warmstart_checkpoint=warmstart, config=config,
                device=args.device, training_seed=args.training_seed,
            )
            if args.resume:
                trainer.load(args.resume)
            summary = trainer.train(budget, run_dir)
            acceptance = {
                "finite_final_losses": summary["nan_count"] == 0 and summary["inf_count"] == 0,
            }

        actor_before = {
            key: value.detach().cpu().clone()
            for key, value in trainer.actor.state_dict().items()
        }
        trainer.load(run_dir / "final.pt")
        reload_exact = all(
            torch.equal(actor_before[key], value.detach().cpu())
            for key, value in trainer.actor.state_dict().items()
        )
        acceptance = {
            "actor_transfer_exact": bool(trainer.transfer_report["exact"]),
            "save_reload_actor_exact": reload_exact,
            **acceptance,
            "decentralized_actor_inputs": "local_observation_only",
            "centralized_critic_inputs": "masked aircraft observation set; training only",
        }
        (run_dir / "acceptance.json").write_text(
            json.dumps(acceptance, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({"run_dir": str(run_dir), **acceptance}, indent=2), flush=True)
        if not all(value is True for value in acceptance.values() if isinstance(value, bool)):
            return 1
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
