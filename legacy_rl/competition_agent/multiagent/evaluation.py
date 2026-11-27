"""Matched-scenario evaluation for decentralized policies in the MA environment."""

from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import bluesky as bs
import numpy as np
import torch
from sb3_contrib import CrossQ, TQC
from stable_baselines3 import PPO, SAC, TD3

from competition_agent.env.flatten_observation import flatten_dict_observation
from competition_agent.multiagent.env import MultiAgentMarginEnv
from competition_agent.multiagent.networks import SharedPPOActor, SharedTQCActor, numpy_obs_to_torch
from competition_agent.env.observation_wrapper import PhysicsObservationEnv
from core.scenario import ScenarioGenerator
from core.tools import kwikqdrdist


ALGORITHM_CLASSES = {
    "ppo-c2": PPO,
    "sac-c2": SAC,
    "td3-c2": TD3,
    "tqc-v1-c2": TQC,
    "tqc-v2-c2hard": TQC,
    "crossq-c2": CrossQ,
}


class MAPPOActorAdapter:
    """SB3-like deterministic predict interface for a saved MAPPO actor."""

    def __init__(self, checkpoint: str | Path, device: str):
        holder = object.__new__(PhysicsObservationEnv)
        holder.max_intruders = 10
        observation_space = PhysicsObservationEnv._build_observation_space(holder)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.actor = SharedPPOActor(observation_space).to(self.device)
        payload = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(payload["actor"], strict=True)
        self.actor.eval()

    def predict(self, observations, deterministic=True):
        with torch.no_grad():
            actions = self.actor.mean(
                numpy_obs_to_torch(observations, self.device)
            )
        return np.clip(actions.cpu().numpy(), -1.0, 1.0), None


class MATQCActorAdapter:
    """SB3-like deterministic predict interface for a saved MATQC actor."""

    def __init__(self, checkpoint: str | Path, device: str):
        holder = object.__new__(PhysicsObservationEnv)
        holder.max_intruders = 10
        observation_space = PhysicsObservationEnv._build_observation_space(holder)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.actor = SharedTQCActor(observation_space).to(self.device)
        payload = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(payload["actor"], strict=True)
        self.actor.eval()

    def predict(self, observations, deterministic=True):
        with torch.no_grad():
            actions = self.actor(numpy_obs_to_torch(observations, self.device), deterministic=True)
        return np.clip(actions.cpu().numpy(), -1.0, 1.0), None


def scenario_fingerprint(scenario) -> str:
    payload = json.dumps(asdict(scenario), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def generate_multiagent_scenarios(count: int, seed: int) -> list:
    if seed == 42:
        raise ValueError("seed 42 is reserved for final official reporting")
    rng = np.random.default_rng(seed)
    generator = ScenarioGenerator(
        n_obstacles=5,
        n_intruders=0,
        n_agents=10,
        agent_speed=150.0,
        center=(52.0, 4.0),
    )
    return [generator.generate(rng) for _ in range(count)]


def load_frozen_baselines(path: str | Path = "reports/SA_C2_FROZEN_BASELINES.json") -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    return {item["id"]: item for item in manifest["baselines"]}


def _batch_observations(observations, agent_ids):
    return {
        key: np.stack([observations[ac_id][key] for ac_id in agent_ids])
        for key in observations[agent_ids[0]]
    }


def _predict(model, policy_id, observation_space, observations, agent_ids):
    if policy_id == "crossq-c2":
        batch = np.stack(
            [
                flatten_dict_observation(observation_space, observations[ac_id])
                for ac_id in agent_ids
            ]
        )
    else:
        batch = _batch_observations(observations, agent_ids)
    actions, _ = model.predict(batch, deterministic=True)
    return np.clip(np.asarray(actions, dtype=np.float32), -1.0, 1.0)


def _minimum_live_separation_nm(agent_ids) -> float:
    minimum = np.inf
    live = []
    for ac_id in agent_ids:
        index = bs.traf.id2idx(ac_id)
        if index >= 0:
            live.append(index)
    for position, first in enumerate(live):
        for second in live[position + 1 :]:
            _, distance_nm = kwikqdrdist(
                bs.traf.lat[first], bs.traf.lon[first],
                bs.traf.lat[second], bs.traf.lon[second],
            )
            minimum = min(minimum, float(distance_nm))
    return minimum


def _action_diagnostics(actions: list[np.ndarray]) -> dict[str, float]:
    if not actions:
        return {
            "heading_reversal_count": 0,
            "heading_reversals_per_100": 0.0,
            "mean_heading_action_change": 0.0,
            "mean_speed_action_change": 0.0,
        }
    array = np.asarray(actions, dtype=float)
    heading = array[:, 0]
    speed = array[:, 1]
    heading_delta = np.abs(np.diff(heading))
    speed_delta = np.abs(np.diff(speed))
    meaningful = (np.abs(heading[:-1]) > 0.1) & (np.abs(heading[1:]) > 0.1)
    reversals = meaningful & (np.signbit(heading[:-1]) != np.signbit(heading[1:]))
    return {
        "heading_reversal_count": int(reversals.sum()),
        "heading_reversals_per_100": 100.0 * float(reversals.sum()) / len(array),
        "mean_heading_action_change": float(heading_delta.mean()) if heading_delta.size else 0.0,
        "mean_speed_action_change": float(speed_delta.mean()) if speed_delta.size else 0.0,
    }


def _aggregate(policy_id: str, records: list[dict]) -> dict:
    values = lambda key: np.asarray([row[key] for row in records], dtype=float)
    scenario_rows = {}
    for row in records:
        scenario_rows.setdefault(row["scenario_index"], row)
    by_id = {}
    for row in records:
        by_id.setdefault(row["aircraft_id"], []).append(row)
    per_id_completion = {
        ac_id: float(np.mean([row["reached"] for row in rows]))
        for ac_id, rows in by_id.items()
    }
    per_id_flight = {
        ac_id: float(np.mean([row["flight_time_s"] for row in rows]))
        for ac_id, rows in by_id.items()
    }
    scenario_unique = list(scenario_rows.values())
    return {
        "policy_id": policy_id,
        "scenarios": len(scenario_unique),
        "aircraft_episodes": len(records),
        "per_aircraft_completion_rate": float(values("reached").mean()),
        "all_10_aircraft_scenario_completion_rate": float(
            np.mean([row["scenario_all_completed"] for row in scenario_unique])
        ),
        "mean_completed_aircraft_per_scenario": float(
            np.mean([row["scenario_completed_count"] for row in scenario_unique])
        ),
        "mean_flight_time_s": float(values("flight_time_s").mean()),
        "mean_intrusion_events": float(values("intrusion_events").mean()),
        "mean_intrusion_time_s": float(values("intrusion_time_s").mean()),
        "mean_obstacle_events": float(values("obstacle_events").mean()),
        "mean_obstacle_time_s": float(values("obstacle_time_s").mean()),
        "mean_sector_exit_events": float(values("sector_exit_events").mean()),
        "mean_sector_outside_time_s": float(values("sector_outside_time_s").mean()),
        "zero_intrusion_rate": float(np.mean(values("intrusion_events") == 0)),
        "zero_obstacle_rate": float(np.mean(values("obstacle_events") == 0)),
        "zero_sector_exit_rate": float(np.mean(values("sector_exit_events") == 0)),
        "heading_reversals_per_100": float(values("heading_reversals_per_100").mean()),
        "mean_heading_action_change": float(values("mean_heading_action_change").mean()),
        "mean_speed_action_change": float(values("mean_speed_action_change").mean()),
        "minimum_pairwise_separation_nm_at_decisions": float(
            values("scenario_min_pairwise_separation_nm_at_decisions").min()
        ),
        "scenario_timeout_rate": float(
            np.mean([row["scenario_timed_out"] for row in scenario_unique])
        ),
        "mean_final_active_aircraft": float(
            np.mean([row["scenario_final_active_aircraft"] for row in scenario_unique])
        ),
        "fairness": {
            "per_aircraft_id_completion_rate": per_id_completion,
            "completion_rate_range": float(max(per_id_completion.values()) - min(per_id_completion.values())),
            "per_aircraft_id_mean_flight_time_s": per_id_flight,
            "mean_flight_time_across_id_std_s": float(np.std(list(per_id_flight.values()))),
        },
        "metric_scope": "development; not an official competition score",
    }


def _evaluate_policy_chunk(
    policy_id: str,
    indexed_scenarios: list[tuple[int, object, str]],
    device: str,
    worker_id: int,
    log_every: int,
    checkpoint_override: str | None = None,
    adapter_cls: type = MAPPOActorAdapter,
) -> list[dict]:
    """Evaluate a disjoint scenario chunk in one spawned BlueSky process."""
    # Entity-attention inference uses small batches. Letting every spawned
    # worker claim the full host thread pool causes extreme oversubscription.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if checkpoint_override is None:
        baseline = load_frozen_baselines()[policy_id]
        model = ALGORITHM_CLASSES[policy_id].load(baseline["model_path"], device=device)
    else:
        model = adapter_cls(checkpoint_override, device=device)
    env = MultiAgentMarginEnv(n_agents=10, n_obstacles=5, max_intruders=10)
    records = []
    started = time.perf_counter()
    try:
        for chunk_position, (scenario_index, scenario, fingerprint) in enumerate(indexed_scenarios):
            env._fixed_scenario = scenario
            observations, _ = env.reset()
            all_agents = list(env.possible_agents)
            action_history = {ac_id: [] for ac_id in all_agents}
            final_info = {}
            scenario_min_separation = _minimum_live_separation_nm(env.agents)
            timed_out = False
            while env.agents:
                active = list(env.agents)
                actions_array = _predict(
                    model, policy_id, env.observation_space(active[0]),
                    observations, active,
                )
                actions = {
                    ac_id: actions_array[index]
                    for index, ac_id in enumerate(active)
                }
                for ac_id, action in actions.items():
                    action_history[ac_id].append(action.copy())
                observations, _, terminations, truncations, infos = env.step(actions)
                scenario_min_separation = min(
                    scenario_min_separation,
                    _minimum_live_separation_nm(env.agents),
                )
                for ac_id, info in infos.items():
                    if terminations[ac_id] or truncations[ac_id]:
                        final_info[ac_id] = dict(info)
                        timed_out = timed_out or bool(truncations[ac_id])

            completed = sum(int(info["waypoint_reached"]) for info in final_info.values())
            final_active = len(all_agents) - completed
            for ac_id in all_agents:
                info = final_info[ac_id]
                records.append(
                    {
                        "policy_id": policy_id,
                        "scenario_index": scenario_index,
                        "scenario_id": fingerprint,
                        "aircraft_id": ac_id,
                        "reached": int(info["waypoint_reached"]),
                        "flight_time_s": float(info["flight_time"]),
                        "intrusion_events": int(info["intrusion_events"]),
                        "intrusion_time_s": float(info["intrusion_time"]),
                        "obstacle_events": int(info["restricted_area_events"]),
                        "obstacle_time_s": float(info["time_in_restricted_area"]),
                        "sector_exit_events": int(info["sector_exit_events"]),
                        "sector_outside_time_s": float(info["time_outside_sector"]),
                        **_action_diagnostics(action_history[ac_id]),
                        "scenario_min_pairwise_separation_nm_at_decisions": float(scenario_min_separation),
                        "scenario_completed_count": completed,
                        "scenario_all_completed": int(completed == len(all_agents)),
                        "scenario_final_active_aircraft": final_active,
                        "scenario_timed_out": int(timed_out),
                    }
                )
            done = chunk_position + 1
            if done % log_every == 0 or done == len(indexed_scenarios):
                elapsed = time.perf_counter() - started
                eta = elapsed / done * (len(indexed_scenarios) - done)
                print(
                    f"[{policy_id} worker={worker_id} pid={mp.current_process().pid}] "
                    f"{done}/{len(indexed_scenarios)} elapsed={elapsed:.1f}s "
                    f"eta={eta:.1f}s last_completed={completed}/10",
                    flush=True,
                )
    finally:
        env.close()
    return records


def _evaluate_checkpoint(
    policy_id: str,
    adapter_cls: type,
    checkpoint: str | Path,
    scenario_count: int,
    seed: int,
    device: str,
    output_dir: str | Path,
    workers: int,
    log_every: int,
) -> dict:
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    scenarios = generate_multiagent_scenarios(scenario_count, seed)
    fingerprints = [scenario_fingerprint(item) for item in scenarios]
    indexed = list(zip(range(scenario_count), scenarios, fingerprints))
    workers = max(1, min(int(workers), scenario_count))
    chunks = [indexed[index::workers] for index in range(workers)]
    if workers == 1:
        records = _evaluate_policy_chunk(
            policy_id, chunks[0], device, 0, log_every, str(checkpoint), adapter_cls,
        )
    else:
        records = []
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as pool:
            futures = [
                pool.submit(
                    _evaluate_policy_chunk,
                    policy_id,
                    chunk,
                    device,
                    worker_id,
                    log_every,
                    str(checkpoint),
                    adapter_cls,
                )
                for worker_id, chunk in enumerate(chunks)
            ]
            for future in as_completed(futures):
                records.extend(future.result())
    records.sort(key=lambda row: (row["scenario_index"], row["aircraft_id"]))
    for row in records:
        row["development_seed"] = seed
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{policy_id}_aircraft_episodes.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = _aggregate(policy_id, records)
    summary.update(
        {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "development_seed": seed,
            "workers": workers,
            "scenario_fingerprints": fingerprints,
        }
    )
    (output_dir / f"{policy_id}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def evaluate_mappo_checkpoint(
    checkpoint: str | Path,
    scenario_count: int = 100,
    seed: int = 1042,
    workers: int = 2,
    log_every: int = 5,
) -> dict:
    return _evaluate_checkpoint(
        "mappo", MAPPOActorAdapter, checkpoint, scenario_count, seed,
        device, output_dir, workers, log_every,
    )


def evaluate_matqc_checkpoint(
    checkpoint: str | Path,
    scenario_count: int = 100,
    seed: int = 1042,
    device: str = "cpu",
    output_dir: str | Path = "runs/multiagent_matqc/evaluation",
) -> dict:
    return _evaluate_checkpoint(
        "matqc", MATQCActorAdapter, checkpoint, scenario_count, seed,
        device, output_dir, workers, log_every,
    )


def evaluate_zero_shot(
    policy_ids: list[str],
    scenario_count: int = 100,
    seed: int = 1042,
    device: str = "cpu",
    output_dir: str | Path = "runs/multiagent_zero_shot",
    log_every: int = 5,
    workers: int = 2,
) -> dict[str, dict]:
    if scenario_count < 1:
        raise ValueError("scenario_count must be positive")
    baselines = load_frozen_baselines()
    scenarios = generate_multiagent_scenarios(scenario_count, seed)
    fingerprints = [scenario_fingerprint(item) for item in scenarios]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scenario_manifest.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "seed_42_used": False,
                "count": scenario_count,
                "n_agents": 10,
                "n_obstacles": 5,
                "reset_semantics": "one NumPy RNG stream; scenarios materialized sequentially",
                "scenario_fingerprints": fingerprints,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    summaries = {}
    workers = max(1, min(int(workers), scenario_count))
    for policy_id in policy_ids:
        baseline = baselines.get(policy_id)
        if baseline is None:
            raise KeyError(f"unknown frozen baseline: {policy_id}")
        if baseline["availability"] != "available":
            print(f"[{policy_id}] skipped: {baseline['reason']}", flush=True)
            continue
        indexed = list(zip(range(scenario_count), scenarios, fingerprints))
        chunks = [indexed[index::workers] for index in range(workers)]
        if workers == 1:
            records = _evaluate_policy_chunk(
                policy_id, chunks[0], device, worker_id=0, log_every=log_every
            )
        else:
            records = []
            context = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
                futures = [
                    pool.submit(
                        _evaluate_policy_chunk,
                        policy_id,
                        chunk,
                        device,
                        worker_id,
                        log_every,
                    )
                    for worker_id, chunk in enumerate(chunks)
                ]
                for future in as_completed(futures):
                    records.extend(future.result())
        records.sort(key=lambda row: (row["scenario_index"], row["aircraft_id"]))
        for row in records:
            row["development_seed"] = seed
        csv_path = output_dir / f"{policy_id}_aircraft_episodes.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        summaries[policy_id] = _aggregate(policy_id, records)
        summaries[policy_id]["model_path"] = baseline["model_path"]
        summaries[policy_id]["model_sha256"] = baseline["model_sha256"]
        summaries[policy_id]["vecnormalize_path"] = baseline["vecnormalize_path"]
        summaries[policy_id]["vecnormalize_sha256"] = baseline["vecnormalize_sha256"]
        summaries[policy_id]["development_seed"] = seed
        summaries[policy_id]["workers"] = workers
        summaries[policy_id]["scenario_fingerprints"] = fingerprints
        (output_dir / f"{policy_id}_summary.json").write_text(
            json.dumps(summaries[policy_id], indent=2) + "\n", encoding="utf-8"
        )
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8"
    )
    return summaries
