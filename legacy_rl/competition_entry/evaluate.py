"""Official evaluation harness for the final competition entry.

    python -m competition_entry.evaluate --env sa          # official SA protocol
    python -m competition_entry.evaluate --env ma          # official MA protocol
    python -m competition_entry.evaluate --env sa --episodes 20 --mode dev --seed 1042

Official protocol (both tracks): the seed is set on the FIRST reset only;
subsequent resets continue the same RNG stream, so the scenario sequence is a
single deterministic stream rather than 1000 independently reseeded draws.

Seed 42 is reserved for final reporting: any --mode other than 'official' that
asks for it is refused (competition_entry.config.assert_seed_allowed).

Nothing here post-processes the official metrics. Spawn-time intrusions and
spawn-time restricted-area violations remain in the reported numbers, exactly
as the organizers confirmed they should; the spawn decomposition lives
separately in competition_entry/diagnostics.py and is analysis only.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from competition_entry.config import (
    CSV_KEYS,
    OFFICIAL_METRIC_KEYS,
    OFFICIAL_SEED,
    REPO_ROOT,
    assert_seed_allowed,
)
from competition_entry.env import make_ma_env, make_sa_env
from competition_entry.policy import assert_policy_matches_env, load_final_policy

N_EPISODES = 1000
N_AGENTS_MA = 10


# --------------------------------------------------------------------- policy
def _load_actor(kind, algo, model, vecnorm, neutral):
    """Return a PolicyBundle, or None for the neutral zero-action diagnostic."""
    if neutral:
        print("NOTE: --neutral is a zero-action DIAGNOSTIC policy, not a scored "
              "result. Do not report these numbers.")
        return None

    if model is not None:
        # Explicit checkpoint override. The algorithm must be named -- this
        # path used to hardcode PPO, which silently mis-loaded TQC checkpoints.
        if algo is None:
            raise SystemExit(
                "--model requires --algo (e.g. --algo tqc). Refusing to guess the "
                "algorithm: loading a TQC checkpoint as PPO is a silent-corruption bug."
            )
        from competition_agent.inference.policy_loader import load_policy_bundle
        entry = {
            "algorithm": algo,
            "checkpoint": str(Path(model)),
            "environment": {"max_intruders": 10},
        }
        if vecnorm:
            entry["normalization"] = str(Path(vecnorm))
        ckpt = REPO_ROOT / entry["checkpoint"]
        if not ckpt.is_file():
            raise SystemExit(f"checkpoint not found: {ckpt}")
        if vecnorm and not (REPO_ROOT / entry["normalization"]).is_file():
            raise SystemExit(
                f"VecNormalize file not found: {REPO_ROOT / entry['normalization']}")
        print(f"Loading {algo.upper()} checkpoint {model}"
              + (f" + VecNormalize {vecnorm}" if vecnorm else " (no VecNormalize)"))
        return load_policy_bundle(entry)

    from competition_agent.inference.registry import ModelNotFoundError, resolve_entry
    try:
        entry = resolve_entry(kind)
    except ModelNotFoundError as exc:
        raise SystemExit(
            f"\n{exc}\n\nPass --model <path> --algo <name> to evaluate a different "
            f"checkpoint, or --neutral for the zero-action diagnostic."
        ) from None
    print(f"Loading final {kind} policy: {entry['id']} ({entry['algorithm']}) "
          f"from {entry['checkpoint']}")
    return load_final_policy(kind)


# -------------------------------------------------------------------- runners
def run_single_agent(n_episodes, bundle, seed, delta_v_max=None):
    env = make_sa_env(**({} if delta_v_max is None else {"delta_v_max": delta_v_max}))
    if bundle is not None:
        assert_policy_matches_env(bundle, env.observation_space)
    records = []
    t0 = time.time()
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed if ep == 0 else None)
        terminated = truncated = False
        while not (terminated or truncated):
            action = (np.zeros(2, dtype=np.float32) if bundle is None
                      else bundle.act(obs, deterministic=True))
            obs, _, terminated, truncated, info = env.step(action)
        rec = {k: float(info[k]) for k in CSV_KEYS}
        rec["episode_index"] = ep
        records.append(rec)
        if (ep + 1) % 100 == 0:
            print(f"  [{ep + 1}/{n_episodes}] {time.time() - t0:.0f}s elapsed", flush=True)
    env.close()
    return records


def run_multi_agent(n_episodes, bundle, seed, n_agents, delta_v_max=None):
    """One record per agent-episode, tagged with its scenario index and callsign.

    Scenario tagging is bookkeeping only -- it never touches the per-agent
    official metrics, which come straight from the inherited _get_info.
    """
    env = make_ma_env(n_agents=n_agents,
                      **({} if delta_v_max is None else {"delta_v_max": delta_v_max}))
    if bundle is not None:
        probe_agent = env.possible_agents[0]
        assert_policy_matches_env(bundle, env.observation_spaces[probe_agent])
    records = []
    t0 = time.time()
    for ep in range(n_episodes):
        observations, infos = env.reset(seed=seed if ep == 0 else None)
        while env.agents:
            agent_ids = list(env.agents)
            if bundle is None:
                actions = {a: np.zeros(2, dtype=np.float32) for a in agent_ids}
            else:
                # Decentralized execution: each aircraft's OWN local observation
                # goes to the SAME shared actor. Stacking is a batching
                # convenience -- no cross-agent information is mixed.
                batch = {key: np.stack([observations[a][key] for a in agent_ids])
                         for key in observations[agent_ids[0]]}
                stacked = bundle.act_batch(batch, deterministic=True)
                actions = {a: stacked[i] for i, a in enumerate(agent_ids)}
            observations, _, terminations, truncations, infos = env.step(actions)
            for a in list(infos):
                if terminations[a] or truncations[a]:
                    rec = {k: float(infos[a][k]) for k in CSV_KEYS}
                    rec["scenario_index"] = ep
                    rec["agent_id"] = a
                    records.append(rec)
        if (ep + 1) % 25 == 0:
            print(f"  [{ep + 1}/{n_episodes}] {time.time() - t0:.0f}s elapsed", flush=True)
    env.close()
    for i, rec in enumerate(records):
        rec["episode_index"] = i
    return records


# ------------------------------------------------------------------ reporting
SUMMARY_ROWS = [
    ("Goal completion rate [%]", "waypoint_reached", lambda x: 100.0 * x),
    ("Flight time [s]", "flight_time", None),
    ("Intrusion events", "intrusion_events", None),
    ("Intrusion time [s]", "intrusion_time", None),
    ("Restricted-area events", "restricted_area_events", None),
    ("Restricted-area time [s]", "time_in_restricted_area", None),
    ("Sector-exit events", "sector_exit_events", None),
    ("Time outside sector [s]", "time_outside_sector", None),
]


def summarize(records, kind, seed, n_agents=N_AGENTS_MA):
    cols = {k: np.array([r[k] for r in records], dtype=float) for k in CSV_KEYS}
    n = len(records)
    unit = "episodes" if kind == "sa" else "agent-episodes"
    label = "Single-agent" if kind == "sa" else "Multi-agent"

    print(f"\n### {label} - mean over {n} {unit} (seed {seed})\n")
    print("| Metric | Mean | Std |")
    print("| --- | ---: | ---: |")
    for name, key, tf in SUMMARY_ROWS:
        vals = tf(cols[key]) if tf else cols[key]
        print(f"| {name} | {vals.mean():.3f} | {vals.std():.3f} |")

    summary = {
        "track": "single_agent" if kind == "sa" else "multi_agent",
        "seed": seed,
        "n_records": n,
        "record_unit": unit,
    }
    for key in OFFICIAL_METRIC_KEYS:
        v = cols[key]
        summary[f"mean_{key}"] = float(v.mean())
        summary[f"std_{key}"] = float(v.std())
    summary["completion_rate"] = float(cols["waypoint_reached"].mean())
    summary["median_flight_time_s"] = float(np.median(cols["flight_time"]))
    summary["p95_flight_time_s"] = float(np.percentile(cols["flight_time"], 95))
    summary["zero_intrusion_rate"] = float((cols["intrusion_time"] == 0).mean())
    summary["zero_restricted_area_rate"] = float((cols["time_in_restricted_area"] == 0).mean())
    summary["zero_sector_exit_rate"] = float((cols["sector_exit_events"] == 0).mean())
    summary["mean_total_reward"] = float(cols["total_reward"].mean())
    summary["total_reward_note"] = ("participant-defined training diagnostic; "
                                    "not a competition score, not comparable across teams")

    if kind == "ma" and records and "scenario_index" in records[0]:
        by_scenario = {}
        for r in records:
            by_scenario.setdefault(int(r["scenario_index"]), []).append(r)
        complete = [s for s in by_scenario.values()
                    if len(s) == n_agents and all(r["waypoint_reached"] >= 1.0 for r in s)]
        summary["n_scenarios"] = len(by_scenario)
        summary["all_agent_scenario_success_rate"] = float(
            len(complete) / max(len(by_scenario), 1))
        print(f"\nPer-aircraft completion            : {summary['completion_rate'] * 100:.2f}%")
        print(f"All-{n_agents}-aircraft scenario success : "
              f"{summary['all_agent_scenario_success_rate'] * 100:.2f}% "
              f"({len(complete)}/{len(by_scenario)} scenarios)")
    return summary


def write_csv(records, out_path, kind):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["episode_index"] + CSV_KEYS
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in fields})
    print(f"\nwrote per-{'episode' if kind == 'sa' else 'agent-episode'} "
          f"metrics to {out_path}")

    if kind == "ma" and records and "scenario_index" in records[0]:
        book = out_path.with_name(out_path.stem + "_bookkeeping.csv")
        bfields = ["episode_index", "scenario_index", "agent_id"] + CSV_KEYS
        with book.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=bfields)
            writer.writeheader()
            for r in records:
                writer.writerow({k: r[k] for k in bfields})
        print(f"wrote scenario/agent bookkeeping to {book}")


# ----------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", choices=["sa", "ma", "both"], default="sa")
    p.add_argument("--episodes", type=int, default=N_EPISODES)
    p.add_argument("--n-agents", type=int, default=N_AGENTS_MA)
    p.add_argument("--mode", default="official",
                   choices=["official", "dev", "development", "train", "tune", "debug"],
                   help="'official' is the only mode permitted to use seed 42")
    p.add_argument("--seed", type=int, default=None,
                   help=f"default: {OFFICIAL_SEED} in official mode; required otherwise")
    p.add_argument("--algo", default=None,
                   help="algorithm for --model (tqc/ppo/sac/td3/crossq). Required with --model.")
    p.add_argument("--model", default=None, help="checkpoint override (bypasses the registry)")
    p.add_argument("--vecnorm", default=None, help="VecNormalize .pkl for --model")
    p.add_argument("--delta-v-max", type=float, default=None,
                   help="speed authority in m/s about the 150 m/s nominal "
                        "(default: the frozen 15 -> [135,165]). Use the value the "
                        "checkpoint was trained with.")
    p.add_argument("--neutral", action="store_true",
                   help="zero-action DIAGNOSTIC policy - never a scored result")
    p.add_argument("--out", default=None, help="output CSV path")
    p.add_argument("--summary-out", default=None, help="output summary JSON path")
    args = p.parse_args()

    seed = args.seed if args.seed is not None else (
        OFFICIAL_SEED if args.mode == "official" else None)
    if seed is None:
        raise SystemExit(f"--seed is required when --mode is {args.mode!r} "
                         f"(seed {OFFICIAL_SEED} is reserved for --mode official).")
    assert_seed_allowed(seed, args.mode)

    if args.mode == "official" and args.episodes != N_EPISODES:
        print(f"NOTE: {args.episodes} episodes - the official protocol is "
              f"{N_EPISODES}. This is NOT a reportable official result.")

    for kind in (["sa", "ma"] if args.env == "both" else [args.env]):
        bundle = _load_actor(kind, args.algo, args.model, args.vecnorm, args.neutral)
        if kind == "sa":
            records = run_single_agent(args.episodes, bundle, seed, args.delta_v_max)
        else:
            records = run_multi_agent(args.episodes, bundle, seed, args.n_agents,
                                      args.delta_v_max)
        summary = summarize(records, kind, seed, args.n_agents)

        default_dir = REPO_ROOT / "artifacts" / "final" / "results" / (
            "single_agent" if kind == "sa" else "multi_agent")
        tag = (f"{'official' if args.mode == 'official' else args.mode}"
               f"_seed{seed}_{args.episodes}")
        out = (Path(args.out) if (args.out and args.env != "both")
               else default_dir / f"{tag}.csv")
        write_csv(records, out, kind)
        sout = (Path(args.summary_out) if (args.summary_out and args.env != "both")
                else out.with_name(out.stem + "_summary.json"))
        sout.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"wrote summary to {sout}")


if __name__ == "__main__":
    main()
