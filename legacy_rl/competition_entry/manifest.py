"""Generate the frozen submission manifest (Gate 23).

    python -m competition_entry.manifest

Writes `competition_entry/final_manifest.json`: every hash, version, path,
seed and definition needed to reproduce the submitted result. Run this only
after the finalist is selected and training has stopped.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

from competition_entry.config import (
    DEV_EVAL_SEED,
    DEV_SEEDS,
    DEV_TRAIN_SEED,
    MA_DEV_SEED,
    MDP,
    OFFICIAL,
    OFFICIAL_METRIC_KEYS,
    OFFICIAL_SEED,
    REPO_ROOT,
)

MANIFEST_PATH = REPO_ROOT / "competition_entry" / "final_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def _package_versions() -> dict:
    import importlib
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name, attr in (("numpy", "__version__"), ("torch", "__version__"),
                       ("gymnasium", "__version__"), ("pettingzoo", "__version__"),
                       ("stable_baselines3", "__version__"),
                       ("sb3_contrib", "__version__"), ("shapely", "__version__"),
                       ("bluesky", "__version__")):
        try:
            out[name] = str(getattr(importlib.import_module(name), attr, "unknown"))
        except Exception:
            out[name] = "not installed"
    return out


def _summary(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def build_manifest() -> dict:
    from competition_agent.inference.registry import load_registry
    from competition_entry.reward import describe

    registry = load_registry()
    sa, ma = registry["single_agent"], registry["multi_agent"]

    hashed = {}
    for rel in (sa["checkpoint"], sa["normalization"],
                "configs/final_models.json",
                "competition_agent/env/observation_wrapper.py",
                "competition_agent/curriculum/margin_reward.py",
                "competition_agent/curriculum/config.py",
                "competition_agent/multiagent/env.py",
                "competition_entry/config.py",
                "competition_entry/reward.py",
                # Resolved from the registry, not hardcoded: a promotion changes
                # which result files are the official ones, and hashing the
                # previous entry's CSVs here would silently misreport provenance.
                sa.get("official_result",
                       "artifacts/final/results/single_agent/official_seed42_1000.csv"),
                ma.get("official_result",
                       "artifacts/final/results/multi_agent/official_seed42_1000.csv")):
        path = REPO_ROOT / rel
        if path.is_file():
            hashed[rel] = sha256(path)

    results = REPO_ROOT / "artifacts" / "final" / "results"
    dirty = _git("status", "--porcelain")

    return {
        "schema_version": 1,
        "policy_name": sa["id"],
        "algorithm": sa.get("algorithm", "TQC"),
        "algorithm_package": "sb3_contrib",
        "frozen": True,
        "note": ("Frozen submission manifest. After this file is generated there "
                 "is no further training or hyperparameter change."),

        "git": {
            "commit": _git("rev-parse", "HEAD"),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "describe": _git("describe", "--always", "--dirty"),
            "working_tree_clean": (dirty == "" if dirty is not None else None),
        },

        "checkpoint": {
            "path": sa["checkpoint"],
            "sha256": hashed.get(sa["checkpoint"]),
            "source_run": sa.get("source_run_directory"),
            "source_stage": "C2",
        },
        "vecnormalize": {
            "path": sa["normalization"],
            "sha256": hashed.get(sa["normalization"]),
            "norm_obs": False,
            "norm_reward_at_training": True,
            "norm_reward_at_inference": False,
            "training_flag_at_inference": False,
        },

        "observation": {
            "version": "A1+A2+A3-SA structured physics observation",
            "implementation": "competition_agent.env.observation_wrapper.PhysicsObservationEnv",
            "dict_keys": MDP["observation_keys"],
            "flattened_dimension": MDP["observation_dim"],
            "max_intruders": MDP["max_intruders"],
            "max_obstacles": MDP["max_obstacles"],
            "n_sector_points": MDP["n_sector_points"],
            "feature_extractor": "competition_agent.models.entity_attention.EntityAttentionExtractor",
            "horizontal_only": True,
            "audit": "reports/finalization/01_observation_audit.md",
        },

        "action_mapping": {
            "shape": [2],
            "bounds": [-1.0, 1.0],
            "heading": "new_hdg = (hdg + clip(a_hdg,-1,1) * 45 deg) mod 360",
            "speed": ("V_target = 150 m/s + clip(a_spd,-1,1) * 15 m/s "
                      "-> [135, 165] m/s (absolute bounded target, not incremental)"),
            "d_heading_deg": MDP["d_heading_deg"],
            "ac_spd_ms": MDP["ac_spd_ms"],
            "delta_v_max_ms": MDP["delta_v_max_ms"],
            "action_frequency": MDP["action_frequency"],
            "sim_dt_s": MDP["sim_dt_s"],
            "audit": "reports/finalization/02_action_audit.md",
        },

        "reward": {
            "selected_variant": "A",
            "definition": describe("A"),
            "candidates_tested": {v: describe(v) for v in ("A", "B", "C")},
            "note": ("The shaped reward is a training mechanism only and is never "
                     "a competition score."),
            "audit": "reports/finalization/05_reward_component_audit.md",
            "ablation": "reports/finalization/06_reward_ablation_results.md",
        },

        "training": {
            "script": "competition_agent.training.train_multi_algo_curriculum --algo tqc",
            "curriculum": "C0 100k -> C1 500k -> C15 500k -> C2 1,000,000",
            "total_timesteps": 2_100_000,
            "n_envs": 8,
            "training_seed": 12_345,
            "environment": "competition_agent.curriculum.margin_reward.MarginRewardEnv(max_intruders=10)",
        },

        "seeds": {
            "official_reporting_seed": OFFICIAL_SEED,
            "development_seeds": list(DEV_SEEDS),
            "development_train_seed": DEV_TRAIN_SEED,
            "development_eval_seed": DEV_EVAL_SEED,
            "multi_agent_development_seed": MA_DEV_SEED,
            "policy": ("seed 42 is reserved for final reporting; "
                       "competition_entry.config.assert_seed_allowed refuses it in "
                       "train/dev/tune/debug modes"),
        },

        "evaluation_protocol": {
            "single_agent": ("1000 episodes; seed 42 on the first reset only, then the "
                             "RNG stream continues; 10 scripted intruders, 5 obstacles"),
            "multi_agent": ("1000 scenarios (10,000 agent-episodes); seed 42 on the first "
                            "reset only, then the RNG stream continues; 10 controlled "
                            "aircraft, 5 obstacles"),
            "command_sa": "python -m competition_entry.evaluate --env sa",
            "command_ma": "python -m competition_entry.evaluate --env ma",
            "scored_metrics": OFFICIAL_METRIC_KEYS,
            "spawn_violations": ("retained in all official metrics, per the organizers' "
                                 "confirmation; decomposed for analysis only in "
                                 "reports/finalization/04_spawn_violation_analysis.md"),
        },

        "competition_constants": OFFICIAL,

        "multi_agent_deployment": {
            "mode": "shared decentralized parameter-sharing, zero-shot",
            "environment": "competition_agent.multiagent.env.MultiAgentMarginEnv",
            "checkpoint": ma["checkpoint"],
            "same_checkpoint_as_single_agent": ma["checkpoint"] == sa["checkpoint"],
            "n_agents": OFFICIAL["ma_n_agents"],
            "centralized_information_at_inference": False,
            "official_metrics_inherited_unchanged": True,
        },

        "official_results": {
            "single_agent": _summary(results / "single_agent" / "summary.json"),
            "multi_agent": _summary(results / "multi_agent" / "summary.json"),
        },

        "file_hashes": hashed,
        "runtime_versions": _package_versions(),
    }


def main() -> None:
    manifest = build_manifest()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {MANIFEST_PATH}")
    print(json.dumps({
        "git_commit": manifest["git"]["commit"],
        "checkpoint_sha256": manifest["checkpoint"]["sha256"],
        "vecnormalize_sha256": manifest["vecnormalize"]["sha256"],
        "observation_dim": manifest["observation"]["flattened_dimension"],
        "reward_variant": manifest["reward"]["selected_variant"],
    }, indent=2))


if __name__ == "__main__":
    main()
