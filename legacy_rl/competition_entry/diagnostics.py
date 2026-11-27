"""Diagnostics: spawn-violation decomposition and reward-component audit.

ANALYSIS ONLY. Nothing in this module changes, filters or post-processes an
official competition metric. The organizers confirmed that spawn-time
intrusions and spawn-time restricted-area violations remain part of the
official evaluation set, so they stay in every reported score; this module
exists purely to quantify how much of the residual violation is attributable
to initial scenario geometry rather than to controller behaviour.

    python -m competition_entry.diagnostics spawn   --episodes 200 --seed 2042
    python -m competition_entry.diagnostics reward  --episodes 100 --seed 2042

Observation resolution note: official metrics are sampled every simulated
second inside _update_metrics, but a participant can only *observe* state at
env-step boundaries, i.e. every action_frequency = 10 simulated seconds.
Every "time to ..." field below is therefore reported on that 10 s grid and is
an upper bound on the true value.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import bluesky as bs
import numpy as np

from competition_agent.features import coordinate_frames as cf
from competition_agent.features import obstacle_geometry as og
from competition_entry.config import (
    CSV_KEYS,
    MDP,
    OFFICIAL,
    REPO_ROOT,
    assert_seed_allowed,
)
from competition_entry.env import make_sa_env
from competition_entry.policy import load_final_policy

NM2M = 1852.0
LOS_NM = OFFICIAL["intrusion_distance_nm"]
STEP_S = MDP["action_frequency"] * MDP["sim_dt_s"]

REWARD_COMPONENTS = [
    "goal", "terminal", "progress", "heading_alignment", "time",
    "safety_predictive", "los_event", "los_severity",
    "obstacle_event", "obstacle_severity", "sector_event", "sector_severity",
]


# ------------------------------------------------------------------ geometry
def _min_intruder_distance_nm(env) -> float:
    """Smallest ownship-to-intruder range right now, in NM (inf if none)."""
    idx = bs.traf.id2idx(env.agent)
    center = np.array(env.scenario.center)
    own_n, own_e = env._ll_to_m(center, bs.traf.lat[idx], bs.traf.lon[idx])
    best = np.inf
    for int_id in env.intruder_ids:
        j = bs.traf.id2idx(int_id)
        if j < 0:
            continue
        o_n, o_e = env._ll_to_m(center, bs.traf.lat[j], bs.traf.lon[j])
        _, d_m = cf.bearing_distance(own_n, own_e, o_n, o_e)
        best = min(best, d_m / NM2M)
    return float(best)


def _obstacle_penetration_nm(env) -> float:
    """Deepest penetration into any restricted area now, NM (0.0 if outside)."""
    idx = bs.traf.id2idx(env.agent)
    center = np.array(env.scenario.center)
    own_n, own_e = env._ll_to_m(center, bs.traf.lat[idx], bs.traf.lon[idx])
    worst = 0.0
    for obstacle in env.scenario.obstacles:
        verts = [env._ll_to_m(center, lat, lon) for lat, lon in obstacle.vertices]
        clearance_nm = og.polygon_clearance(verts, (own_n, own_e)) / NM2M
        if clearance_nm < 0.0:
            worst = max(worst, -clearance_nm)
    return float(worst)


def _heading(env) -> float:
    return float(bs.traf.hdg[bs.traf.id2idx(env.agent)])


# --------------------------------------------------------------------- spawn
def run_spawn_diagnostics(n_episodes: int, seed: int, bundle):
    """One record per episode: official metrics plus spawn-conditioned fields."""
    env = make_sa_env()
    records = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed if ep == 0 else None)

        d0 = _min_intruder_distance_nm(env)
        pen0 = _obstacle_penetration_nm(env)
        hdg0 = _heading(env)
        spawn_intrusion = bool(d0 < LOS_NM)
        spawn_restricted = bool(pen0 > 0.0)

        t_recover_intr = None       # first step boundary clear of all intruders
        t_exit_restricted = None    # first step boundary outside every obstacle
        t_first_control = None      # first step boundary with a measurable heading change
        events_at_recovery = None   # official event counters at recovery
        obs_events_at_exit = None

        step = 0
        terminated = truncated = False
        while not (terminated or truncated):
            action = bundle.act(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            step += 1
            t_now = step * STEP_S

            if t_first_control is None and abs(
                    (_heading(env) - hdg0 + 180.0) % 360.0 - 180.0) > 1.0:
                t_first_control = t_now
            if spawn_intrusion and t_recover_intr is None:
                if _min_intruder_distance_nm(env) >= LOS_NM:
                    t_recover_intr = t_now
                    events_at_recovery = float(info["intrusion_events"])
            if spawn_restricted and t_exit_restricted is None:
                if _obstacle_penetration_nm(env) <= 0.0:
                    t_exit_restricted = t_now
                    obs_events_at_exit = float(info["restricted_area_events"])

        rec = {k: float(info[k]) for k in CSV_KEYS}
        rec.update(
            episode_index=ep,
            spawn_intrusion=int(spawn_intrusion),
            spawn_restricted_area=int(spawn_restricted),
            initial_intruder_distance_nm=(None if not np.isfinite(d0) else round(d0, 4)),
            initial_obstacle_penetration_nm=round(pen0, 4),
            time_to_first_valid_control_effect_s=t_first_control,
            time_to_recover_from_spawn_intrusion_s=t_recover_intr,
            time_to_exit_spawn_restricted_area_s=t_exit_restricted,
            # An event counted AFTER the spawn condition was cleared cannot be
            # blamed on initial geometry; it is controller behaviour.
            new_intrusion_after_recovery=(
                None if events_at_recovery is None
                else float(info["intrusion_events"]) - events_at_recovery),
            new_restricted_entry_after_recovery=(
                None if obs_events_at_exit is None
                else float(info["restricted_area_events"]) - obs_events_at_exit),
        )
        records.append(rec)
        if (ep + 1) % 50 == 0:
            print(f"  [{ep + 1}/{n_episodes}]", flush=True)
    env.close()
    return records


def summarize_spawn(records) -> dict:
    n = len(records)
    arr = lambda k: np.array([r[k] for r in records], dtype=float)
    spawn_i = arr("spawn_intrusion").astype(bool)
    spawn_r = arr("spawn_restricted_area").astype(bool)

    def _mean(key, mask=None):
        v = arr(key)
        v = v if mask is None else v[mask]
        return float(v.mean()) if v.size else 0.0

    def _opt_mean(key, mask):
        vals = [r[key] for r, m in zip(records, mask) if m and r[key] is not None]
        return float(np.mean(vals)) if vals else None

    out = {
        "n_episodes": n,
        "note": ("DIAGNOSTIC ONLY -- official metrics elsewhere are unmodified and "
                 "still include every spawn-time violation."),
        "observation_resolution_s": STEP_S,
        "spawn_intrusion_rate": float(spawn_i.mean()),
        "spawn_restricted_area_rate": float(spawn_r.mean()),
        "official_mean_intrusion_time_s": _mean("intrusion_time"),
        "official_mean_intrusion_events": _mean("intrusion_events"),
        "official_mean_restricted_time_s": _mean("time_in_restricted_area"),
        "official_mean_restricted_events": _mean("restricted_area_events"),
        "mean_intrusion_time_spawn_episodes_s": _mean("intrusion_time", spawn_i),
        "mean_intrusion_time_clean_episodes_s": _mean("intrusion_time", ~spawn_i),
        "mean_restricted_time_spawn_episodes_s": _mean("time_in_restricted_area", spawn_r),
        "mean_restricted_time_clean_episodes_s": _mean("time_in_restricted_area", ~spawn_r),
        "mean_time_to_first_control_effect_s": _opt_mean(
            "time_to_first_valid_control_effect_s", [True] * n),
        "mean_time_to_recover_from_spawn_intrusion_s": _opt_mean(
            "time_to_recover_from_spawn_intrusion_s", spawn_i),
        "mean_time_to_exit_spawn_restricted_area_s": _opt_mean(
            "time_to_exit_spawn_restricted_area_s", spawn_r),
        "mean_new_intrusions_after_recovery": _opt_mean(
            "new_intrusion_after_recovery", spawn_i),
        "mean_new_restricted_entries_after_recovery": _opt_mean(
            "new_restricted_entry_after_recovery", spawn_r),
    }

    # Unavoidable-floor estimate: the share of total exposure contributed by
    # episodes that were ALREADY in violation at t=0, before the controller
    # had issued a single command. This is an upper bound on the truly
    # unavoidable part -- some of that exposure is prolonged by the policy.
    tot_i = arr("intrusion_time").sum()
    tot_r = arr("time_in_restricted_area").sum()
    out["intrusion_time_share_from_spawn_episodes"] = (
        float(arr("intrusion_time")[spawn_i].sum() / tot_i) if tot_i > 0 else 0.0)
    out["restricted_time_share_from_spawn_episodes"] = (
        float(arr("time_in_restricted_area")[spawn_r].sum() / tot_r) if tot_r > 0 else 0.0)
    out["estimated_unavoidable_intrusion_time_s_per_episode"] = float(
        arr("intrusion_time")[spawn_i].sum() / n) if spawn_i.any() else 0.0
    out["estimated_unavoidable_restricted_time_s_per_episode"] = float(
        arr("time_in_restricted_area")[spawn_r].sum() / n) if spawn_r.any() else 0.0
    return out


# -------------------------------------------------------------------- reward
def run_reward_audit(n_episodes: int, seed: int, bundle):
    """Per-step reward-component telemetry over the frozen policy's own
    on-policy state distribution."""
    env = make_sa_env()
    rows, episodes = [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed if ep == 0 else None)
        terminated = truncated = False
        while not (terminated or truncated):
            action = bundle.act(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            comp = info.get("reward_components", {})
            row = {c: float(comp.get(c, 0.0)) for c in REWARD_COMPONENTS}
            row["total"] = float(reward)
            row["episode"] = ep
            rows.append(row)
        episodes.append({k: float(info[k]) for k in CSV_KEYS})
        if (ep + 1) % 25 == 0:
            print(f"  [{ep + 1}/{n_episodes}] {len(rows)} steps", flush=True)
    env.close()
    return rows, episodes


def summarize_reward(rows, episodes):
    """Per-component statistics, plus the correlation between each component's
    per-episode total and each official metric."""
    n_steps = len(rows)
    comp = {c: np.array([r[c] for r in rows]) for c in REWARD_COMPONENTS}
    total_abs = float(sum(np.abs(v).sum() for v in comp.values()))

    ep_idx = np.array([r["episode"] for r in rows])
    n_ep = len(episodes)
    per_ep = {c: np.array([comp[c][ep_idx == e].sum() for e in range(n_ep)])
              for c in REWARD_COMPONENTS}
    metrics = {k: np.array([e[k] for e in episodes], dtype=float)
               for k in ("waypoint_reached", "flight_time", "intrusion_time",
                         "time_in_restricted_area", "time_outside_sector")}

    def _corr(a, b):
        if a.std() < 1e-12 or b.std() < 1e-12:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    stats = []
    for c in REWARD_COMPONENTS:
        v = comp[c]
        stats.append({
            "component": c,
            "mean_signed_contribution": float(v.mean()),
            "mean_absolute_contribution": float(np.abs(v).mean()),
            "std": float(v.std()),
            "min": float(v.min()),
            "max": float(v.max()),
            "fraction_of_absolute_reward": float(np.abs(v).sum() / total_abs) if total_abs else 0.0,
            "fraction_nonzero_timesteps": float((np.abs(v) > 1e-12).mean()),
            "mean_per_episode_total": float(per_ep[c].mean()),
            "corr_with_waypoint_reached": _corr(per_ep[c], metrics["waypoint_reached"]),
            "corr_with_flight_time": _corr(per_ep[c], metrics["flight_time"]),
            "corr_with_intrusion_time": _corr(per_ep[c], metrics["intrusion_time"]),
            "corr_with_restricted_time": _corr(per_ep[c], metrics["time_in_restricted_area"]),
            "corr_with_outside_sector_time": _corr(per_ep[c], metrics["time_outside_sector"]),
        })
    stats.sort(key=lambda s: -s["fraction_of_absolute_reward"])
    return stats, {"n_steps": n_steps, "n_episodes": n_ep,
                   "total_absolute_reward_mass": total_abs}


# ----------------------------------------------------------------------- main
def _write_csv(rows, path: Path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})
    print(f"wrote {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["spawn", "reward"])
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=2042)
    p.add_argument("--out-dir", default=str(REPO_ROOT / "reports" / "finalization"))
    args = p.parse_args()

    # These are development diagnostics: seed 42 is refused here.
    assert_seed_allowed(args.seed, "development")

    bundle = load_final_policy("sa")
    out_dir = Path(args.out_dir)

    if args.what == "spawn":
        records = run_spawn_diagnostics(args.episodes, args.seed, bundle)
        fields = ["episode_index"] + CSV_KEYS + [
            "spawn_intrusion", "spawn_restricted_area",
            "initial_intruder_distance_nm", "initial_obstacle_penetration_nm",
            "time_to_first_valid_control_effect_s",
            "time_to_recover_from_spawn_intrusion_s",
            "time_to_exit_spawn_restricted_area_s",
            "new_intrusion_after_recovery", "new_restricted_entry_after_recovery"]
        _write_csv(records, out_dir / "04_spawn_violation_raw.csv", fields)
        summary = summarize_spawn(records)
        summary["seed"] = args.seed
        (out_dir / "04_spawn_violation_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    else:
        rows, episodes = run_reward_audit(args.episodes, args.seed, bundle)
        stats, meta = summarize_reward(rows, episodes)
        _write_csv(stats, out_dir / "05_reward_component_audit.csv",
                   list(stats[0].keys()))
        meta["seed"] = args.seed
        (out_dir / "05_reward_component_audit.json").write_text(
            json.dumps({"meta": meta, "components": stats}, indent=2), encoding="utf-8")
        print(json.dumps(meta, indent=2))
        for s in stats:
            print(f"{s['component']:>20s}  share={s['fraction_of_absolute_reward']:6.2%}  "
                  f"mean={s['mean_signed_contribution']:+9.4f}  "
                  f"nonzero={s['fraction_nonzero_timesteps']:6.2%}")


if __name__ == "__main__":
    main()
