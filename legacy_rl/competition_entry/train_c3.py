"""C3 hardening with frozen-v1 parity gates and an explicit full-run switch.

Seed 42 is a repeatedly inspected readiness benchmark here, not an unseen test.
Training uses seed 1042. This entry point never promotes a checkpoint over v1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from sb3_contrib import TQC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit
from stable_baselines3.common.utils import FloatSchedule
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from competition_agent.curriculum.c3_scenarios import (
    C3_PHASE_B_MIX,
    C3_PHASE_C_MIX,
    C3_PHASE_D_MIX,
    C3InfoWrapper,
    C3ScenarioGenerator,
)
from competition_agent.curriculum.margin_reward import MarginRewardEnv
from competition_entry.config import MDP, OFFICIAL, REPO_ROOT, assert_seed_allowed
from competition_entry.evaluate_parallel import (
    DEFAULT_MODEL,
    DEFAULT_NORM,
    compare_rows,
    evaluate_parallel_1000,
    file_sha,
    materialize,
    summarize,
    verify_rows,
)

TOTAL_STEPS = 900_000
WARMUP_STEPS = EVAL_EVERY = 75_000
V1_LINEAGE_STEPS = 2_100_000
V1_BASELINE_CSV = (
    REPO_ROOT / "artifacts/final/results/single_agent/official_seed42_1000.csv"
)
SOURCE_PATHS = (
    "competition_entry/train_c3.py",
    "competition_entry/evaluate_parallel.py",
    "competition_entry/env.py",
    "competition_entry/config.py",
    "core/scenario.py",
    "competition_agent/curriculum/c3_scenarios.py",
    "competition_agent/curriculum/margin_reward.py",
    "competition_agent/curriculum/config.py",
    "competition_agent/env/observation_wrapper.py",
    "competition_agent/features/entity_builder.py",
    "bluesky_gym/envs/competition_env.py",
)


@dataclass(frozen=True)
class C3Schedule:
    total: int = TOTAL_STEPS

    def __post_init__(self):
        if self.total <= 0 or self.total % 12:
            raise ValueError(
                "C3 steps must be a positive multiple of 12 for exact proportional milestones"
            )

    @property
    def interval(self):
        return self.total // 12

    def phase(self, completed):
        if completed < self.interval:
            return "A", C3_PHASE_B_MIX
        if completed < self.total // 2:
            return "B", C3_PHASE_B_MIX
        if completed < self.total * 5 // 6:
            return "C", C3_PHASE_C_MIX
        return "D", C3_PHASE_D_MIX

    def manifest(self):
        return {
            "total_steps": self.total,
            "warmup_steps": self.interval,
            "phase_c_start": self.total // 2,
            "phase_d_start": self.total * 5 // 6,
            "eval_every": self.interval,
            "checkpoint_every": self.interval,
            "milestones": list(range(self.interval, self.total + 1, self.interval)),
        }


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def source_hashes():
    return {p: file_sha(REPO_ROOT / p) for p in SOURCE_PATHS}


def policy_digest(model):
    """All actor, critic, target critic tensors and learned entropy coefficient."""
    digest = hashlib.sha256()
    for name, value in sorted(model.policy.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    digest.update(model.log_ent_coef.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def optimizer_rates(model):
    return {
        name: [float(g["lr"]) for g in opt.param_groups]
        for name, opt in (
            ("actor", model.actor.optimizer),
            ("critic", model.critic.optimizer),
            ("entropy", model.ent_coef_optimizer),
        )
    }


def set_constant_lr(model, lr):
    model.learning_rate = float(lr)
    model.lr_schedule = FloatSchedule(float(lr))
    for opt in (
        model.actor.optimizer,
        model.critic.optimizer,
        model.ent_coef_optimizer,
    ):
        for group in opt.param_groups:
            group["lr"] = float(lr)


class C3MarginRewardEnv(MarginRewardEnv):
    def __init__(self, **kwargs):
        mixture = kwargs.pop("mixture")
        super().__init__(**kwargs)
        self.scenario_generator = C3ScenarioGenerator(mixture)


def make_c3_env(mixture):
    def thunk():
        torch.set_num_threads(1)
        env = C3MarginRewardEnv(
            mixture=mixture,
            max_intruders=MDP["max_intruders"],
            n_intruders=OFFICIAL["sa_n_intruders"],
            n_obstacles=OFFICIAL["sa_n_obstacles"],
        )
        return Monitor(C3InfoWrapper(env))

    return thunk


class ExactMilestone(BaseCallback):
    """Shorten only the last rollout to hit a milestone without losing transitions.

    Returning False in on_step would stop before SB3 stores that transition.
    Rollout-end adjustment keeps all transitions and the normal update cadence.
    """

    def __init__(self, target, origin, path):
        super().__init__()
        self.target, self.origin, self.path = target, origin, Path(path)
        self.types = Counter()
        self.started = time.monotonic()
        self.last_report = 0

    def set_next_rollout(self):
        remaining = self.target - self.model.num_timesteps
        if remaining > 0:
            if remaining % self.training_env.num_envs:
                raise RuntimeError(
                    "Milestone cannot be represented by this vector environment"
                )
            self.model.train_freq = TrainFreq(
                min(64, remaining // self.training_env.num_envs),
                TrainFrequencyUnit.STEP,
            )

    def _on_training_start(self):
        self.set_next_rollout()

    def _on_rollout_end(self):
        self.set_next_rollout()

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if info.get("scenario_type") not in C3ScenarioGenerator.categories:
                raise RuntimeError("Worker did not preserve C3 scenario type")
            if done:
                self.types[info["scenario_type"]] += 1
        now = time.monotonic()
        if now - self.last_report >= 20 or self.model.num_timesteps == self.target:
            self.last_report = now
            progress = {
                "native_steps": self.model.num_timesteps,
                "c3_steps": self.model.num_timesteps - self.origin,
                "target_c3_steps": self.target - self.origin,
                "elapsed_chunk_s": now - self.started,
                "gradient_steps": self.model.gradient_steps,
                "updates": self.model._n_updates,
                "completed_scenario_types": dict(self.types),
            }
            write_json(self.path, progress)
            print("TRAIN " + json.dumps(progress), flush=True)
        return True


def load_parity_gate(
    directory, model_path, norm_path, scenarios, manifest, *, require_receipt=True
):
    """Require both full independent evaluations, matching provenance and all rows."""
    directory = Path(directory)
    if require_receipt:
        receipt = json.loads((directory / "gate_receipt.json").read_text())
        if receipt["source_sha256"] != source_hashes():
            raise RuntimeError(
                "Source changed after validated smoke/parity gate; revalidate before training"
            )
        for name, digest in receipt["evidence_sha256"].items():
            if file_sha(directory / name) != digest:
                raise RuntimeError("Parity evidence changed after validation")
    reference = pd.read_csv(V1_BASELINE_CSV)
    frames = []
    for name, sequential in (("parallel_v1_1000", False), ("sequential_v1_1000", True)):
        folder = directory / name
        provenance = json.loads((folder / "provenance.json").read_text())
        if provenance["model_sha256"] != file_sha(model_path) or provenance[
            "vecnormalize_sha256"
        ] != file_sha(norm_path):
            raise RuntimeError("Parity gate model/normalization provenance mismatch")
        summary = json.loads((folder / "summary.json").read_text())
        if (
            summary["sequential"] != sequential
            or summary["seed"] != 42
            or summary["scenario_manifest_sha256"]
            != manifest["scenario_manifest_sha256"]
        ):
            raise RuntimeError("Wrong evaluation stream in parity gate")
        df = verify_rows(pd.read_csv(folder / "episodes.csv"), manifest)
        compare_rows(reference, df, exact=True)
        frames.append(df)
    compare_rows(*frames, exact=True)
    return frames[0]


def seal_parity_gate(directory, smoke_directory):
    """Seal existing evaluation and smoke evidence; this does not train a model."""
    directory, smoke_directory = Path(directory), Path(smoke_directory)
    smoke = json.loads((smoke_directory / "completion.json").read_text())
    smoke_manifest = json.loads((smoke_directory / "run_manifest.json").read_text())
    if (
        smoke["status"] != "passed"
        or smoke["mode"] != "smoke"
        or not smoke["warmup_exact_parity"]
        or not smoke["policy_changed_after_unlock"]
        or smoke_manifest["source_sha256"] != source_hashes()
    ):
        raise RuntimeError("Need a completed passing smoke from the current source")
    for key, path in (
        ("model_sha256", DEFAULT_MODEL),
        ("vecnormalize_sha256", DEFAULT_NORM),
    ):
        if smoke_manifest[key] != file_sha(path):
            raise RuntimeError("Smoke did not start from the canonical v1 artifacts")
    scenarios, manifest = materialize(1000, 42)
    baseline = load_parity_gate(
        directory,
        DEFAULT_MODEL,
        DEFAULT_NORM,
        scenarios,
        manifest,
        require_receipt=False,
    )
    evidence = {}
    for name in ("parallel_v1_1000", "sequential_v1_1000"):
        for filename in (
            "episodes.csv",
            "manifest.json",
            "summary.json",
            "provenance.json",
        ):
            relative = name + "/" + filename
            evidence[relative] = file_sha(directory / relative)
    receipt = {
        "status": "passed",
        "source_sha256": source_hashes(),
        "evidence_sha256": evidence,
        "model_sha256": file_sha(DEFAULT_MODEL),
        "vecnormalize_sha256": file_sha(DEFAULT_NORM),
        "smoke_directory": str(smoke_directory),
        "smoke_completion_sha256": file_sha(smoke_directory / "completion.json"),
        "scenario_manifest_sha256": manifest["scenario_manifest_sha256"],
        "counts": summarize(baseline),
        "full_training_started": False,
    }
    write_json(directory / "gate_receipt.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def train_c3(
    *,
    smoke=False,
    execute_full_run=False,
    steps=None,
    n_envs=None,
    eval_workers=6,
    train_seed=1042,
    lr=3e-5,
    device="cuda",
    warmstart=DEFAULT_MODEL,
    vecnorm_path=DEFAULT_NORM,
    run_dir,
    parity_dir=None,
    non_v1_lineage=False,
):
    if not smoke and not execute_full_run:
        raise ValueError(
            "Full training requires --execute-full-run after user authorization"
        )
    if smoke and execute_full_run:
        raise ValueError("Choose smoke or full run")
    steps = steps if steps is not None else (960 if smoke else TOTAL_STEPS)
    n_envs = n_envs if n_envs is not None else (2 if smoke else 6)
    if smoke and steps > 12_000:
        raise ValueError("Smoke is capped at 12,000 transitions")
    if not smoke and steps != TOTAL_STEPS:
        raise ValueError("The approved full schedule is exactly 900,000 added steps")
    schedule = C3Schedule(steps)
    if n_envs < 1 or schedule.interval % n_envs:
        raise ValueError("n_envs must divide the evaluation interval exactly")
    if lr != 3e-5:
        raise ValueError("C3 contract requires constant learning rate 3e-5")
    if device != "cuda":
        raise ValueError("Archived v1 parity requires batch-size-one CUDA inference")
    assert_seed_allowed(train_seed, "train")
    if train_seed in (2042,):
        raise ValueError("2042 is reserved for the development evaluation panel")
    torch.set_num_threads(1)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    n_eval, n_dev = (4, 4) if smoke else (1000, 200)
    scenarios, manifest = materialize(n_eval, 42)
    dev_scenarios, dev_manifest = materialize(n_dev, 2042)
    hero = TQC.load(str(warmstart), device=device, custom_objects={"buffer_size": 1})
    if smoke:
        _, baseline = evaluate_parallel_1000(
            hero,
            n_eval,
            42,
            eval_workers,
            device,
            vecnorm_path=vecnorm_path,
            out_dir=run_dir / "baseline_parallel",
        )
        _, sequential = evaluate_parallel_1000(
            hero,
            n_eval,
            42,
            1,
            device,
            vecnorm_path=vecnorm_path,
            out_dir=run_dir / "baseline_sequential",
            sequential=True,
        )
        # parallel vs sequential is a check on OUR evaluation path and holds
        # for any lineage; the comparison against the v1 baseline is an
        # identity claim about the checkpoint and holds only for v1.
        compare_rows(baseline, sequential, exact=True)
        if not non_v1_lineage:
            compare_rows(pd.read_csv(V1_BASELINE_CSV).iloc[:n_eval], baseline,
                         exact=True)
    elif non_v1_lineage:
        # The gate exists to establish what the warm-start scores before
        # training touches it. For a lineage with no sealed evidence, measure
        # it here rather than skipping the baseline altogether.
        _, baseline = evaluate_parallel_1000(
            hero,
            n_eval,
            42,
            eval_workers,
            device,
            vecnorm_path=vecnorm_path,
            out_dir=run_dir / "baseline_parallel",
        )
    else:
        if parity_dir is None:
            raise ValueError(
                "Full run requires --parity-dir with completed 1,000-episode parallel and sequential v1 checks"
            )
        baseline = load_parity_gate(
            parity_dir, warmstart, vecnorm_path, scenarios, manifest
        )
    _, dev_baseline = evaluate_parallel_1000(
        hero,
        n_dev,
        2042,
        eval_workers,
        device,
        vecnorm_path=vecnorm_path,
        out_dir=run_dir / "baseline_dev",
        scenarios=dev_scenarios,
        manifest=dev_manifest,
    )
    hero_digest, hero_alpha = policy_digest(hero), float(hero.log_ent_coef.exp().item())
    del hero
    base = SubprocVecEnv(
        [make_c3_env(C3_PHASE_B_MIX) for _ in range(n_envs)], start_method="spawn"
    )
    train_env = None
    try:
        train_env = VecNormalize.load(str(vecnorm_path), base)
        if train_env.norm_obs:
            raise RuntimeError("V1 expects norm_obs=False")
        train_env.training = True
        train_env.norm_reward = True
        model = TQC.load(
            str(warmstart),
            env=train_env,
            device=device,
            custom_objects={
                "learning_rate": lr,
                "buffer_size": 1_000_000,
                "learning_starts": 0,
                "train_freq": (64, "step"),
                "gradient_steps": 0,
                "batch_size": 256,
                "tau": 0.005,
                "gamma": 0.995,
            },
        )
        set_constant_lr(model, lr)
        model.set_random_seed(train_seed)
        if (
            policy_digest(model) != hero_digest
            or float(model.log_ent_coef.exp().item()) != hero_alpha
        ):
            raise RuntimeError("Warm-start did not preserve exact policy and alpha")
        if (
            float(model.target_entropy) != -2
            or model.critic.n_critics != 2
            or model.critic.n_quantiles != 25
            or model.top_quantiles_to_drop_per_net != 2
            or sum(
                int(np.prod(v.shape)) for v in model.observation_space.spaces.values()
            )
            != MDP["observation_dim"]
            or model.action_space.shape != (2,)
        ):
            raise RuntimeError(
                f"Architecture/observation/action/entropy contract violated: "
                f"expected {MDP['observation_dim']} observation values from the "
                f"live environment"
            )
        if model.replay_buffer.size() != 0:
            raise RuntimeError("Expected an explicitly fresh replay buffer")
        origin, initial_updates = model.num_timesteps, model._n_updates
        metadata = {
            "mode": "smoke" if smoke else "full",
            "schedule": schedule.manifest(),
            "model_sha256": file_sha(warmstart),
            "vecnormalize_sha256": file_sha(vecnorm_path),
            "source_sha256": source_hashes(),
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
            ).strip(),
            "train_seed": train_seed,
            "readiness_seed": 42,
            "development_seed": 2042,
            "readiness_label": "Repeated benchmark inspection; not an unseen holdout",
            "native_start_steps": origin,
            "lineage_start_steps": V1_LINEAGE_STEPS,
            "initial_alpha": hero_alpha,
            "target_entropy": float(model.target_entropy),
            "optimizer_rates": optimizer_rates(model),
            "learning_starts": model.learning_starts,
            "train_freq": 64,
            "post_warmup_gradient_steps": 1,
            "batch_size": 256,
            "gamma": model.gamma,
            "tau": model.tau,
            "n_envs": n_envs,
            "replay": {
                "mode": "fresh",
                "capacity": 1_000_000,
                "reason": "No saved replay buffer accompanies canonical v1; no relabelled old rewards",
            },
            "mdp": MDP,
            "lineage": "non-v1" if non_v1_lineage else "v1",
            "v1_parity_gate": (
                "not applicable: warm-start is not the frozen v1 checkpoint; "
                "baseline measured from the warm-start instead"
                if non_v1_lineage else "sealed"
            ),
            "baseline_counts": summarize(baseline),
            "scenario_manifest_sha256": manifest["scenario_manifest_sha256"],
            "development_manifest_sha256": dev_manifest["scenario_manifest_sha256"],
        }
        write_json(run_dir / "run_manifest.json", metadata)
        baseline.to_csv(run_dir / "baseline.csv", index=False)
        completed = 0
        progression = []
        best = None
        for milestone in schedule.manifest()["milestones"]:
            phase, mixture = schedule.phase(completed)
            train_env.env_method("set_c3_mixture", mixture)
            model.gradient_steps = 0 if phase == "A" else 1
            callback = ExactMilestone(
                origin + milestone, origin, run_dir / "training_progress.json"
            )
            print(
                f"PHASE {phase}: C3 {completed:,} -> {milestone:,}; gradients={model.gradient_steps}",
                flush=True,
            )
            model.learn(
                total_timesteps=milestone - completed,
                reset_num_timesteps=False,
                callback=callback,
            )
            completed = model.num_timesteps - origin
            if completed != milestone:
                raise RuntimeError("Training overshot an exact C3 milestone")
            model.train_freq = TrainFreq(64, TrainFrequencyUnit.STEP)
            rates = optimizer_rates(model)
            if any(rate != lr for values in rates.values() for rate in values):
                raise RuntimeError("Optimizer learning rate drifted")
            unchanged = policy_digest(model) == hero_digest
            if milestone == schedule.interval and (
                not unchanged or model._n_updates != initial_updates
            ):
                raise RuntimeError(
                    "Zero-gradient warmup changed v1 weights/alpha/update counter"
                )
            checkpoint = run_dir / f"c3_step_{milestone}.zip"
            norm = run_dir / f"c3_step_{milestone}_vecnorm.pkl"
            model.save(str(checkpoint))
            train_env.save(str(norm))
            evaluation_model = TQC.load(
                str(checkpoint), device=device, custom_objects={"buffer_size": 1}
            )
            if policy_digest(evaluation_model) != policy_digest(model):
                raise RuntimeError("Saved checkpoint changed policy/alpha on reload")
            # The same frozen observation normalization is required; reward
            # normalization is disabled in evaluation and may evolve in training.
            result, rows = evaluate_parallel_1000(
                evaluation_model,
                n_eval,
                42,
                eval_workers,
                device,
                vecnorm_path=norm,
                out_dir=run_dir / f"eval_{milestone}",
                scenarios=scenarios,
                manifest=manifest,
            )
            paired = compare_rows(baseline, rows, exact=milestone == schedule.interval)
            dev_result, dev_rows = evaluate_parallel_1000(
                evaluation_model,
                n_dev,
                2042,
                eval_workers,
                device,
                vecnorm_path=norm,
                out_dir=run_dir / f"dev_{milestone}",
                scenarios=dev_scenarios,
                manifest=dev_manifest,
            )
            dev_paired = compare_rows(
                dev_baseline, dev_rows, exact=milestone == schedule.interval
            )
            del evaluation_model
            checkpoint_meta = {
                "c3_step": milestone,
                "native_steps": model.num_timesteps,
                "lineage_steps": V1_LINEAGE_STEPS + milestone,
                "phase": phase,
                "model_sha256": file_sha(checkpoint),
                "vecnormalize_sha256": file_sha(norm),
                "source_sha256": metadata["source_sha256"],
                "git_commit": metadata["git_commit"],
                "scenario_manifest_sha256": manifest["scenario_manifest_sha256"],
                "optimizer_rates": rates,
                "alpha": float(model.log_ent_coef.exp().item()),
                "updates_added": model._n_updates - initial_updates,
                "replay_transitions": model.replay_buffer.size() * n_envs,
                "policy_unchanged_from_v1": unchanged,
                "paired": paired,
                "development_paired": dev_paired,
                "readiness": result,
                "development": dev_result,
                "completed_scenario_types": dict(callback.types),
            }
            write_json(run_dir / f"c3_step_{milestone}_metadata.json", checkpoint_meta)
            with (run_dir / "evaluation_history.jsonl").open(
                "a", encoding="utf-8"
            ) as handle:
                handle.write(json.dumps(checkpoint_meta) + "\n")
            progression.append(
                {
                    "c3_step": milestone,
                    "phase": phase,
                    **result,
                    **paired,
                    **{"dev_" + k: v for k, v in dev_result.items()},
                }
            )
            pd.json_normalize(progression).to_csv(
                run_dir / "seed42_progression.csv", index=False
            )
            baseline_counts = summarize(baseline)
            promising = (
                result["completion_rate"] >= 0.99
                and result["clean_completion_count"]
                > baseline_counts["clean_completion_count"]
                and all(
                    result[k] <= baseline_counts[k]
                    for k in (
                        "intrusion_episode_count",
                        "restricted_episode_count",
                        "sector_episode_count",
                    )
                )
            )
            # Keep all checkpoints; this is a transparent readiness filter, not
            # a claim that the repeatedly inspected benchmark is unbiased.
            rank = (
                result["clean_completion_count"],
                result["completion_count"],
                -result["mean_intrusion_time"],
                -result["mean_time_in_restricted_area"],
            )
            if promising and (best is None or rank > best[0]):
                best = (rank, milestone, checkpoint, norm, rows.copy())
                write_json(
                    run_dir / "best_candidate.json",
                    {
                        "c3_step": milestone,
                        "rank": rank,
                        "checkpoint": str(checkpoint),
                        "selection_panel": "seed42 inspected readiness benchmark",
                        "development": dev_result,
                        "sequential_verified": False,
                        "hero_replaced": False,
                    },
                )
        if model._n_updates <= initial_updates or policy_digest(model) == hero_digest:
            raise RuntimeError("No effective gradient updates after warmup")
        # Independently verify the strongest passing candidate, which need not be
        # the final checkpoint. Never silently promote it to the canonical hero.
        if best is not None and not smoke:
            _, _best_step, best_checkpoint, best_norm, best_rows = best
            best_model = TQC.load(
                str(best_checkpoint), device=device, custom_objects={"buffer_size": 1}
            )
            _, final_sequential = evaluate_parallel_1000(
                best_model,
                n_eval,
                42,
                1,
                device,
                vecnorm_path=best_norm,
                out_dir=run_dir / "final_sequential",
                sequential=True,
            )
            compare_rows(best_rows, final_sequential, exact=True)
            best_info = json.loads((run_dir / "best_candidate.json").read_text())
            best_info["sequential_verified"] = True
            write_json(run_dir / "best_candidate.json", best_info)
        write_json(
            run_dir / "completion.json",
            {
                "status": "passed",
                "mode": "smoke" if smoke else "full",
                "c3_steps": completed,
                "updates_added": model._n_updates - initial_updates,
                "warmup_exact_parity": True,
                "policy_changed_after_unlock": True,
                "best_candidate_step": best[1] if best is not None else None,
                "hero_replaced": False,
            },
        )
    finally:
        (train_env if train_env is not None else base).close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument(
        "--verify-parity",
        action="store_true",
        help="Seal completed parity and smoke evidence without training",
    )
    mode.add_argument(
        "--execute-full-run",
        action="store_true",
        help="Use only after explicit user authorization",
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--n-envs", type=int, help="Default: 6 for full training, 2 for smoke"
    )
    parser.add_argument("--eval-workers", type=int, default=6)
    parser.add_argument("--train-seed", type=int, default=1042)
    parser.add_argument("--warmstart-model", type=Path,
                        help="checkpoint to continue; defaults to the v1 C2")
    parser.add_argument("--warmstart-vecnorm", type=Path,
                        help="its VecNormalize statistics")
    parser.add_argument("--non-v1-lineage", action="store_true",
                        help="the warm-start is not the frozen v1 checkpoint: "
                             "measure the baseline from it and skip the v1 "
                             "identity assertions")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--parity-dir", type=Path)
    parser.add_argument("--smoke-dir", type=Path)
    args = parser.parse_args()
    if args.verify_parity:
        if args.parity_dir is None or args.smoke_dir is None:
            parser.error("--verify-parity requires --parity-dir and --smoke-dir")
        seal_parity_gate(args.parity_dir, args.smoke_dir)
        return
    if args.run_dir is None:
        parser.error("training/smoke requires --run-dir")
    train_c3(
        smoke=args.smoke,
        execute_full_run=args.execute_full_run,
        steps=args.steps,
        n_envs=args.n_envs,
        eval_workers=args.eval_workers,
        train_seed=args.train_seed,
        device=args.device,
        run_dir=args.run_dir,
        parity_dir=args.parity_dir,
        non_v1_lineage=args.non_v1_lineage,
        **({"warmstart": args.warmstart_model} if args.warmstart_model else {}),
        **({"vecnorm_path": args.warmstart_vecnorm} if args.warmstart_vecnorm else {}),
    )


if __name__ == "__main__":
    main()
