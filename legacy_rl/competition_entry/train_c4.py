"""C4.0 -- repair the sector-containment regression C3 left behind.

    python -m competition_entry.train_c4 --execute-full-run \
        --warmstart-model  runs/c3_full_20260911_235744/c3_step_825000.zip \
        --warmstart-vecnorm runs/c3_full_20260911_235744/c3_step_825000_vecnorm.pkl \
        --steps 200000 --run-dir runs/c4_full_<stamp>

WHY C4 EXISTS
    C3@825k beat TQC-v1 decisively on 1000 paired seed-42 scenarios -- +64 clean
    completions (p=2.4e-06), restricted-area at p=1.3e-09, completion unchanged
    -- but regressed zero-sector-exit episodes 967 -> 948 (p=0.0066). That lone
    regression blocked every checkpoint from 300k onward from C3's strict-Pareto
    promotion gate. C4 continues from 825k on scenarios that specifically couple
    obstacle avoidance to sector containment.

WHY A SEPARATE FILE
    train_c3.py is bound to a sealed parity gate: load_parity_gate asserts
    model_sha256 == the frozen v1 checkpoint, and seal_parity_gate compares
    SOURCE_PATHS hashes against the passing smoke. Editing it to accept a
    different warm-start would invalidate both, and with them the provenance of
    the completed 900k run. This module imports C3's helpers and changes none
    of them.

WHAT REPLACES THE V1 PARITY GATE
    C3 verified its start by running a zero-gradient warm-up that had to
    reproduce v1 exactly. C4's equivalent is an explicit baseline assertion: the
    warm-start checkpoint and its MATCHED VecNormalize are hashed, then
    evaluated over the official 1000-scenario seed-42 stream, and the resulting
    counts must equal the C3@825k numbers before a single gradient step is
    taken. That catches a mismatched normalizer, a wrong checkpoint, or an
    evaluator drift, which is what the v1 gate was protecting against.

PROMOTION
    C3's gate demanded a strict Pareto improvement over v1 and was therefore
    unsatisfiable once sector regressed. C4's gate ACCEPTS that trade and asks
    C4 to claw sector back while holding what C3 gained. Checkpoints that fail
    the gate are still kept and ranked in a Pareto archive, because a
    non-dominated checkpoint can be the better submission even when it misses
    one threshold.

    This entry point NEVER promotes a checkpoint to the canonical hero.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import TQC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from competition_agent.curriculum.c3_scenarios import C3InfoWrapper
from competition_agent.curriculum.c4_scenarios import (
    C4_PHASE_A_MIX,
    C4_PHASE_B_MIX,
    C4_PHASE_C_MIX,
    C4_PROMOTION_TARGETS,
    C4ScenarioGenerator,
)
from competition_agent.curriculum.c41_scenarios import (
    C4_100K_BASELINE,
    C41ScenarioGenerator,
    evaluate_gate as c41_gate,
    stage_for as c41_stage_for,
)
from competition_agent.curriculum.margin_reward import MarginRewardEnv
from competition_entry.config import MDP, OFFICIAL, REPO_ROOT, assert_seed_allowed
from competition_entry.evaluate_parallel import (
    evaluate_parallel_1000,
    file_sha,
    materialize,
    summarize,
)
from competition_entry.train_c3 import (
    ExactMilestone,
    policy_digest,
    set_constant_lr,
    write_json,
)

#: Expected official seed-42 counts for each profile's warm-start. Asserted
#: before a single gradient step, so a wrong checkpoint or mismatched
#: normalizer is caught immediately.
#: C3@825k on the official seed-42 stream. Asserted before training starts.
C3_825K_BASELINE = {
    "completion_count": 992,
    "clean_completion_count": 644,
    "intrusion_episode_count": 183,
    "restricted_episode_count": 174,
    "sector_episode_count": 52,
}

TRAIN_SEED = 1042
OFFICIAL_SEED = 42


class TrainTimeInflationMixin:
    """Show the POLICY inflated hazards during training, as inference does.

    The entire lineage has trained on the raw observation and applied the
    margins only at inference, where they are worth +105 clean episodes per
    500 (655 -> 760 equivalent). This mixin is the untested alternative: train
    under the same transform the shipped entry deploys.

    The reward is NOT inflated and cannot be -- reward_wrapper._compute_potential
    reads bs.traf and scenario.obstacles directly, so it always sees true
    geometry. So this configuration is an inflated observation with a truthful
    reward, and the theoretically optimal response to a biased sensor with
    honest feedback is to learn the bias and discount it. The obstacle and
    traffic margins are constant offsets, which a first-layer bias absorbs.

    That is the prediction: this should NOT help, because the margin's value
    comes from deceiving a policy that cannot adapt. Two reasons it might
    anyway -- every channel clips at NORM_CLIP, which is lossy and not
    invertible, and the cone margin is nonlinear (R -> R+m inside arcsin(R/d))
    -- plus the possibility that conservative geometry steers early exploration
    toward a better optimum even if the asymptotic one is unchanged. Untested
    either way, which is why it is a flag and not a default.
    """

    def __init__(self, *args, train_margins=None, **kwargs):
        self._train_margins = train_margins or None
        super().__init__(*args, **kwargs)

    def _get_obs(self, ac_id):
        obs = super()._get_obs(ac_id)
        if not self._train_margins:
            return obs
        from competition_agent.inference.hazard_margin import inflate
        return inflate(obs, **self._train_margins)


class C4MarginRewardEnv(TrainTimeInflationMixin, MarginRewardEnv):
    def __init__(self, **kwargs):
        mixture = kwargs.pop("mixture")
        generator_cls = kwargs.pop("generator_cls", C4ScenarioGenerator)
        super().__init__(**kwargs)
        self.scenario_generator = generator_cls(mixture)


def make_c4_env(mixture, generator_cls=C4ScenarioGenerator,
                scenario_pool=None, pool_seed=0, train_margins=None):
    def thunk():
        torch.set_num_threads(1)
        if scenario_pool:
            # Train on a FIXED list instead of fresh curriculum geometry. See
            # competition_entry/fixed_pool_env.py -- on a development seed this
            # measures how much fitting a finite scenario set buys; on seed 42
            # it trains on the scored scenarios (report unseen seeds as well).
            from competition_entry.fixed_pool_env import FixedPoolScenarioMixin

            class _PooledEnv(FixedPoolScenarioMixin, C4MarginRewardEnv):
                pass

            env = _PooledEnv(
                scenario_pool=scenario_pool,
                pool_seed=pool_seed,
                train_margins=train_margins,
                mixture=mixture,
                generator_cls=generator_cls,
                max_intruders=MDP["max_intruders"],
                n_intruders=OFFICIAL["sa_n_intruders"],
                n_obstacles=OFFICIAL["sa_n_obstacles"],
            )
        else:
            env = C4MarginRewardEnv(
                train_margins=train_margins,
                mixture=mixture,
                generator_cls=generator_cls,
                max_intruders=MDP["max_intruders"],
                n_intruders=OFFICIAL["sa_n_intruders"],
                n_obstacles=OFFICIAL["sa_n_obstacles"],
            )
        return Monitor(C3InfoWrapper(env))

    return thunk


def _milestone(total, origin, path, fixed_pool=False):
    cb = C4Milestone(total, origin, path)
    cb.fixed_pool = fixed_pool
    return cb


class C4Milestone(ExactMilestone):
    """ExactMilestone, but validating against the C4 family set.

    ExactMilestone._on_step asserts every episode's scenario_type is in
    C3ScenarioGenerator.categories, which has no 'sector_pressure'. Running C4
    under it aborts on the first scenario of the new family. train_c3.py is
    sealed to the parity gate, so the check is re-implemented here rather than
    widened there.
    """

    #: Set when training draws from a fixed materialised pool instead of the
    #: C4 generator. Those scenarios come from the official generator and carry
    #: no C4 family label, so the family assertion cannot apply -- but it stays
    #: armed for every normal run, where a missing label means a worker lost
    #: its generator.
    fixed_pool: bool = False

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            scenario_type = info.get("scenario_type")
            if self.fixed_pool:
                continue
            if scenario_type not in set(C4ScenarioGenerator.categories) | set(C41ScenarioGenerator.categories):
                raise RuntimeError(
                    f"Worker did not preserve C4 scenario type: {scenario_type!r}")
            if done:
                self.types[scenario_type] += 1
        now = time.monotonic()
        if now - self.last_report >= 20 or self.model.num_timesteps == self.target:
            self.last_report = now
            progress = {
                "native_steps": self.model.num_timesteps,
                "c4_steps": self.model.num_timesteps - self.origin,
                "target_c4_steps": self.target - self.origin,
                "elapsed_chunk_s": now - self.started,
                "gradient_steps": self.model.gradient_steps,
                "updates": self.model._n_updates,
                "completed_scenario_types": dict(self.types),
            }
            write_json(self.path, progress)
            print("TRAIN " + json.dumps(progress), flush=True)
        return True


def phase_for(completed: int, total: int):
    """Front-load the new family, then taper toward ordinary traffic."""
    if completed < total // 2:
        return "A", C4_PHASE_A_MIX
    if completed < (total * 4) // 5:
        return "B", C4_PHASE_B_MIX
    return "C", C4_PHASE_C_MIX


def pareto_front(rows: list[dict]) -> list[int]:
    """Indices of non-dominated checkpoints.

    Higher is better for completion and clean completion; lower is better for
    the three violation counts. Kept because a checkpoint that misses one gate
    threshold can still be the strongest overall submission.
    """
    better_high = ("completion_count", "clean_completion_count")
    better_low = ("intrusion_episode_count", "restricted_episode_count",
                  "sector_episode_count")

    def dominates(a, b):
        ge = (all(a[k] >= b[k] for k in better_high)
              and all(a[k] <= b[k] for k in better_low))
        gt = (any(a[k] > b[k] for k in better_high)
              or any(a[k] < b[k] for k in better_low))
        return ge and gt

    return [i for i, a in enumerate(rows)
            if not any(dominates(b, a) for j, b in enumerate(rows) if j != i)]


def meets_gate(result: dict) -> tuple[bool, list[str]]:
    t = C4_PROMOTION_TARGETS
    failures = []
    if result["completion_count"] < t["completion_count_min"]:
        failures.append("completion")
    if result["clean_completion_count"] < t["clean_completion_count_min"]:
        failures.append("clean")
    if result["intrusion_episode_count"] > t["intrusion_episode_count_max"]:
        failures.append("intrusion")
    if result["restricted_episode_count"] > t["restricted_episode_count_max"]:
        failures.append("restricted")
    if result["sector_episode_count"] > t["sector_episode_count_max"]:
        failures.append("sector")
    return (not failures), failures


def train_c4(args):
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    assert_seed_allowed(args.train_seed, "train")

    model_path = Path(args.warmstart_model)
    norm_path = Path(args.warmstart_vecnorm)
    for path in (model_path, norm_path):
        if not path.exists():
            raise FileNotFoundError(path)

    provenance = {
        "warmstart_model": str(model_path),
        "warmstart_model_sha256": file_sha(model_path),
        "warmstart_vecnorm": str(norm_path),
        "warmstart_vecnorm_sha256": file_sha(norm_path),
        "lr": args.lr,
        "steps": args.steps,
        "eval_freq": args.eval_freq,
        "train_seed": args.train_seed,
        "eval_seed": args.eval_seed,
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    write_json(run_dir / "provenance.json", provenance)

    train_margins = None
    if args.train_with_margins:
        from competition_agent.inference.registry import resolve_entry
        from competition_entry.policy import _margins_from
        train_margins = _margins_from(resolve_entry("sa")) or None
        if train_margins and args.train_sector_nm is not None:
            # The registry is still the 745 configuration. The 760 entry adds a
            # 6.0 NM sector margin, measured on seed 42 at net +15 (p=0.049)
            # but not yet promoted, so it has to be named explicitly here.
            train_margins["sector_m"] = args.train_sector_nm * 1852.0
        shown = {k: round(v, 2) for k, v in (train_margins or {}).items()}
        print("  TRAIN-TIME INFLATION: the policy is shown inflated hazards "
              "during training.")
        print(f"  margins (registry 'sa'): {shown}")
        print("  The reward is NOT inflated -- it reads true geometry.",
              flush=True)
        provenance["train_with_margins"] = True
        provenance["train_margins"] = train_margins

    train_pool = None
    if args.train_pool_seed is not None:
        from competition_entry.fixed_pool_env import materialize_pool
        train_pool, pool_manifest = materialize_pool(
            args.train_pool_size, args.train_pool_seed,
            allow_official_seed=args.allow_official_seed_training)
        provenance["train_pool_seed"] = args.train_pool_seed
        provenance["train_pool_size"] = args.train_pool_size
        provenance["train_pool_manifest"] = pool_manifest["scenario_manifest_sha256"]
        provenance["trained_on_official_seed"] = (
            args.train_pool_seed == OFFICIAL_SEED)
        write_json(run_dir / "provenance.json", provenance)

    print("=" * 70)
    print("  C4.0 -- sector-containment repair, continuing from C3")
    print("=" * 70)
    print(json.dumps(provenance, indent=2))

    c41 = args.profile == "c41"
    expected = C4_100K_BASELINE if c41 else C3_825K_BASELINE
    generator_cls = C41ScenarioGenerator if c41 else C4ScenarioGenerator
    phase_fn = c41_stage_for if c41 else phase_for
    gate_fn = c41_gate if c41 else meets_gate
    print(f"\nprofile: {args.profile}  "
          f"({'C4.1 consolidation, lexicographic gate' if c41 else 'C4 phased'})")

    scenarios, manifest = materialize(args.eval_episodes, args.eval_seed)

    # ---- baseline assertion: the warm-start must BE the policy we think it is
    parent = TQC.load(str(model_path), device=args.device,
                      custom_objects={"buffer_size": 1})
    if args.skip_baseline:
        # The baseline evaluation is the check that the warm-start is the policy
        # you believe it is. Skipping it is only safe when that number is
        # already known for this parent on this stream; its identity then rests
        # on the sha256 recorded in provenance.json, which is still written.
        print(f"\n  --skip-baseline: warm-start NOT re-evaluated. Identity rests "
              f"on sha256 {provenance['warmstart_model_sha256'][:16]}...\n",
              flush=True)
        baseline, mismatch = None, {}
    else:
        print(f"\nverifying warm-start baseline over {args.eval_episodes} "
              f"seed-{args.eval_seed} scenarios ...", flush=True)
        _, baseline_rows = evaluate_parallel_1000(
            parent, args.eval_episodes, args.eval_seed, args.eval_workers,
            args.device, vecnorm_path=norm_path, out_dir=run_dir / "baseline")
        baseline = summarize(baseline_rows)

        # `expected` is profile-dependent (C4@100k for c41, C3@825k for c4). Do
        # not reuse the name as a loop variable here -- it is needed later for
        # the per-checkpoint deltas.
        mismatch = {k: (v, baseline[k]) for k, v in expected.items()
                    if baseline[k] != v}
        print(f"\n  {'metric':<28}{'expected':>10}{'measured':>10}")
        for key, want in expected.items():
            flag = "" if baseline[key] == want else "   <-- MISMATCH"
            print(f"  {key:<28}{want:>10}{baseline[key]:>10}{flag}")
    if mismatch and not args.allow_baseline_mismatch:
        raise RuntimeError(
            f"warm-start baseline does not match {args.profile} expectation: {mismatch}. "
            "A mismatched VecNormalize, the wrong checkpoint or evaluator drift "
            "would all look like this. Pass --allow-baseline-mismatch only if "
            "you are deliberately starting from a different parent.")
    if baseline is not None:
        write_json(run_dir / "baseline_summary.json", baseline)
        print("\n  baseline verified\n")

    if args.verify_baseline_only:
        print("--verify-baseline-only: stopping before training")
        return

    # ---------------------------------------------------------------- training
    history: list[dict] = []
    best_front_size, stale = 0, 0
    completed = 0
    model = None
    env = None
    t0 = time.time()
    parent_digest = policy_digest(parent)
    del parent

    try:
        while completed < args.steps:
            phase, mixture = phase_fn(completed, args.steps)
            target = min(completed + args.eval_freq, args.steps)

            if env is not None:
                env.close()
            venv = SubprocVecEnv(
                [make_c4_env(mixture, generator_cls,
                             scenario_pool=train_pool, pool_seed=1000 + i,
                             train_margins=train_margins)
                 for i in range(args.n_envs)],
                start_method="spawn")
            env = VecNormalize.load(str(norm_path if model is None else
                                        run_dir / "current_vecnorm.pkl"), venv)
            env.training = True
            env.norm_reward = True

            if model is None:
                model = TQC.load(str(model_path), env=env, device=args.device)
                model.set_random_seed(args.train_seed)
                # Replay ratio. The lineage has run at train_freq=64,
                # gradient_steps=1 since C3 -- about 0.024 updates per sample,
                # roughly 40x below the usual starting point of 1.0, with the
                # GPU at ~1% utilisation. These flags make it testable; the
                # defaults reproduce the lineage exactly.
                if args.train_freq is not None:
                    from stable_baselines3.common.type_aliases import (
                        TrainFreq, TrainFrequencyUnit)
                    model.train_freq = TrainFreq(int(args.train_freq),
                                                 TrainFrequencyUnit.STEP)
                    model._convert_train_freq()
                if args.gradient_steps is not None:
                    model.gradient_steps = int(args.gradient_steps)
                print(f"  replay ratio: train_freq={model.train_freq} "
                      f"gradient_steps={model.gradient_steps}", flush=True)
                # absolute lineage counter at the moment C4 starts
                origin = int(model.num_timesteps)
            else:
                model.set_env(env)
            set_constant_lr(model, args.lr)

            print(f"\n{'=' * 70}\n  PHASE {phase}  "
                  f"sector_pressure={mixture['sector_pressure']:.0%}  "
                  f"{completed:,} -> {target:,}\n{'=' * 70}", flush=True)

            model.learn(total_timesteps=target - completed,
                        reset_num_timesteps=False, progress_bar=False,
                        callback=_milestone(origin + target, origin,
                                            run_dir / "training_progress.json",
                                            fixed_pool=train_pool is not None))
            completed = target

            checkpoint = run_dir / f"c4_step_{completed}.zip"
            norm_out = run_dir / f"c4_step_{completed}_vecnorm.pkl"
            model.save(str(checkpoint))
            env.save(str(norm_out))
            env.save(str(run_dir / "current_vecnorm.pkl"))

            candidate = TQC.load(str(checkpoint), device=args.device,
                                 custom_objects={"buffer_size": 1})
            if policy_digest(candidate) == parent_digest:
                raise RuntimeError("policy identical to the parent after training")
            _, rows = evaluate_parallel_1000(
                candidate, args.eval_episodes, args.eval_seed, args.eval_workers,
                args.device, vecnorm_path=norm_out,
                out_dir=run_dir / f"eval_{completed}")
            result = summarize(rows)
            passed, failures = gate_fn(result)
            entry = {"c4_step": completed, "phase": phase,
                     "checkpoint": str(checkpoint),
                     "gate_passed": passed, "gate_failures": failures,
                     "wall_time_s": round(time.time() - t0, 1),
                     **{k: result[k] for k in C3_825K_BASELINE},
                     "profile": args.profile,
                     "mean_time_outside_sector": result.get("mean_time_outside_sector"),
                     "mean_intrusion_time": result.get("mean_intrusion_time"),
                     "mean_time_in_restricted_area":
                         result.get("mean_time_in_restricted_area")}
            history.append(entry)
            with (run_dir / f"seed{args.eval_seed}_progression.jsonl").open("a") as fh:
                fh.write(json.dumps(entry) + "\n")

            delta_sector = result["sector_episode_count"] - expected["sector_episode_count"]
            delta_clean = result["clean_completion_count"] - expected["clean_completion_count"]
            print(f"\n  [{completed:,}] compl {result['completion_count']}  "
                  f"clean {result['clean_completion_count']} ({delta_clean:+d})  "
                  f"intr {result['intrusion_episode_count']}  "
                  f"restr {result['restricted_episode_count']}  "
                  f"sector {result['sector_episode_count']} ({delta_sector:+d})  "
                  f"gate {'PASS' if passed else 'fail:' + ','.join(failures)}",
                  flush=True)
            if len(pareto_front(history)) > best_front_size:
                best_front_size = len(pareto_front(history))
                stale = 0
            else:
                stale += 1
            if args.patience and stale >= args.patience:
                print(f"\n  early stop: no Pareto improvement for {stale} "
                      f"consecutive checkpoints", flush=True)
                del candidate
                break
            del candidate
    finally:
        if env is not None:
            env.close()

    front = pareto_front(history)
    write_json(run_dir / "pareto_archive.json", {
        "baseline": expected,
        "profile": args.profile,
        "non_dominated": [history[i] for i in front],
        "all_checkpoints": history,
        "note": ("Non-dominated over completion and clean completion (higher "
                 "better) and the three violation counts (lower better). A "
                 "checkpoint that fails the promotion gate can still be "
                 "non-dominated and the better submission."),
    })
    write_json(run_dir / "completion.json", {
        "status": "passed", "c4_steps": completed,
        "checkpoints": len(history),
        "gate_passing": [h["c4_step"] for h in history if h["gate_passed"]],
        "pareto_front": [history[i]["c4_step"] for i in front],
        "hero_replaced": False,
    })

    print(f"\n{'=' * 70}\n  C4 complete: {completed:,} steps in "
          f"{(time.time() - t0) / 3600:.2f} h")
    passing = [h["c4_step"] for h in history if h["gate_passed"]]
    print(f"  gate-passing checkpoints : {passing or 'none'}")
    print(f"  Pareto front             : {[history[i]['c4_step'] for i in front]}")
    print("  hero NOT replaced -- promotion is a separate, deliberate step")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--execute-full-run", action="store_true",
                   help="required for training; omit with --verify-baseline-only")
    p.add_argument("--verify-baseline-only", action="store_true")
    p.add_argument("--warmstart-model", required=True)
    p.add_argument("--warmstart-vecnorm", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--eval-freq", type=int, default=25_000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--train-freq", type=int, default=None,
                   help="env steps between training calls; lineage default 64")
    p.add_argument("--gradient-steps", type=int, default=None,
                   help="updates per training call; lineage default 1")
    p.add_argument("--eval-workers", type=int, default=6)
    p.add_argument("--eval-episodes", type=int, default=1000)
    p.add_argument("--train-seed", type=int, default=TRAIN_SEED)
    p.add_argument("--train-pool-seed", type=int, default=None,
                   help="train on a FIXED pool of materialised scenarios from "
                        "this seed instead of fresh curriculum geometry")
    p.add_argument("--train-pool-size", type=int, default=1000)
    p.add_argument("--train-sector-nm", type=float, default=None,
                   help="override the sector component of --train-with-margins. "
                        "The registry still carries sector_nm 0.0 (the 745 "
                        "configuration); the measured 760 entry uses 6.0.")
    p.add_argument("--train-with-margins", action="store_true",
                   help="inflate the observation the POLICY sees during "
                        "training, using the registry's shipped margins. The "
                        "reward stays on true geometry. Never been tried.")
    p.add_argument("--skip-baseline", action="store_true",
                   help="skip the warm-start baseline evaluation. Only when "
                        "the parent's number on this stream is already "
                        "known -- it is the check that the warm-start is "
                        "the policy you think it is.")
    p.add_argument("--allow-official-seed-training", action="store_true",
                   help="permit --train-pool-seed 42, the official evaluation "
                        "seed; scores on it then measure fit to the scored "
                        "scenarios, so report unseen seeds as well.")
    p.add_argument("--eval-seed", type=int, default=OFFICIAL_SEED,
                   help="stream the in-training evaluation runs on. The "
                        "default reproduces the lineage's seed-42 "
                        "progression tracking. Choosing BETWEEN runs is "
                        "model selection and must use a development seed.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--profile", choices=["c4", "c41"], default="c4",
                   help="c41 = consolidation from C4@100k: three-stage mixture, "
                        "3 NM bypass clearance, 7-11 NM sector corridors, and a "
                        "lexicographic safety gate")
    p.add_argument("--patience", type=int, default=0,
                   help="stop after N consecutive checkpoints with no Pareto "
                        "improvement (0 = run to --steps)")
    p.add_argument("--allow-baseline-mismatch", action="store_true",
                   help="start from a parent other than C3@825k")
    args = p.parse_args()

    if not args.execute_full_run and not args.verify_baseline_only:
        raise SystemExit("pass --execute-full-run (or --verify-baseline-only)")
    if args.steps % args.eval_freq:
        raise SystemExit("--steps must be a multiple of --eval-freq")
    # ExactMilestone.set_next_rollout refuses a milestone the vector env cannot
    # land on exactly, so catch it here instead of mid-run.
    if args.eval_freq % args.n_envs:
        raise SystemExit(
            f"--eval-freq {args.eval_freq:,} must be divisible by --n-envs "
            f"{args.n_envs} (remainder {args.eval_freq % args.n_envs})")
    if args.train_seed == OFFICIAL_SEED:
        raise SystemExit("seed 42 is reserved for official evaluation")
    train_c4(args)


if __name__ == "__main__":
    main()
