"""All tunable design choices in one place, each with the reason it is set so."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ObsConfig:
    max_intruders: int = 10
    max_obstacles: int = 5
    #: Candidate heading offsets relative to the goal bearing (deg) for the
    #: clearance fan. The policy's own action lives on the same axis, so each
    #: column answers "what happens if I command roughly this".
    fan_offsets_deg: tuple = (-150.0, -120.0, -90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0, 120.0, 150.0)
    #: Forecast windows (s). The v1 feasibility census put the lead needed to
    #: avoid a violation at 20-30 s (p90), so three steps of lookahead are the
    #: minimum and 90 s covers the obstacle-routing decisions.
    fan_windows_s: tuple = ((0.0, 20.0), (20.0, 40.0), (40.0, 60.0), (60.0, 90.0))
    fan_dt_s: float = 2.0
    #: Walk intruders along their scripted routes instead of straight-line
    #: extrapolation. Intruder routes are part of the scenario the env exposes
    #: (like the obstacle polygons the v1 observation already read). Flag so
    #: it can be switched off if the organisers object.
    use_intruder_routes: bool = True
    history_len: int = 3
    #: Route features from the shortest-path field to the goal (atc_agent/pathfield.py, 45 floats, key "path"):
    #: the multi-agent student's time-outs were all aircraft dithering behind an obstacle it could not route round.
    path_fan: bool = False
    #: Clearance weighting of that field (DistanceField clear_weight, sigma 2 NM): 0 = plain shortest path. The plain
    #: path hugs edges, and with a ~2.65 NM turn radius the aircraft cut sector and obstacle corners.
    path_clear_weight: float = 0.0
    #: Add the MPC teacher's own forecast as an observation key "mpc_fan":
    #: 21 headings (-150..150 by 15 deg) x 3 speed targets, each with the
    #: minimum obstacle / sector / traffic clearance in 5 windows to 90 s and
    #: the goal distance reached at the horizon end (63 x 16 floats). The
    #: student can then represent the teacher's decision exactly.
    rich_fan: bool = False
    rich_offsets_deg: tuple = tuple(float(x) for x in range(-150, 151, 15))
    rich_windows_s: tuple = ((0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 60.0), (60.0, 90.0))
    clear_norm_nm: float = 5.0
    range_norm_nm: float = 50.0
    goal_norm_nm: float = 100.0


@dataclass
class ActionConfig:
    #: "residual": target heading = goal bearing + a * residual_deg, re-aimed
    #: each decision; a = 0 flies direct. The straight start->goal line stays
    #: inside the sector in every official scenario, so containment is the
    #: default rather than something to learn, and the same observation maps
    #: to the same commanded heading, which removes the integrate-and-reverse
    #: pathology a delta mapping invites.
    #: "delta": the stock mapping, target = heading + a * d_heading_deg.
    #: Measured on 2000 development scenarios: the shortest
    #: obstacle-avoiding path needs > 90 deg off the goal bearing in 12.3% of
    #: scenarios, > 120 deg in 3.4%, > 150 deg in 0.2%. 150 keeps every
    #: detour that matters expressible while still anchoring a = 0 to "direct".
    heading_mode: str = "residual"
    residual_deg: float = 150.0
    #: offset = residual_deg * sign(a) * |a| ** residual_exponent. With the
    #: exponent at 2 an action of 0.3 is a 13.5 deg offset instead of 45 deg,
    #: so exploration noise does not throw the aircraft across the sky while
    #: a = 1 still commands the full 150 deg. Measured need: the first C0 run
    #: with a linear mapping stalled at 7/50 completions because the critic
    #: could not separate actions (Q spread 0.01 on 1.9).
    residual_exponent: float = 2.0
    #: Delta mapping only. 17 deg is the measured per-step turn ceiling at
    #: 150 m/s; the stock 45 deg leaves ~62% of the action range inert.
    d_heading_deg: float = 17.0
    #: Asymmetric CAS envelope about the 150 m/s spawn speed. 163 is the real
    #: vmax; below 120 the floor is too slow to reach to be useful.
    v_nominal_ms: float = 150.0
    v_min_ms: float = 120.0
    #: Multi agent only: a slower floor for an aircraft's first `open_decisions` decisions (0 = off). An aircraft
    #: spawned 1.8 NM from an area it is heading into can turn away only below 120 m/s; later, 110 would change
    #: 1708 seed-42 flights and cost 105 clean ones.
    v_min_open_ms: float = 0.0
    open_decisions: int = 0
    #: ... and only for an aircraft whose spawn point is within this distance outside a restricted area (0 = any).
    open_clearance_nm: float = 0.0
    v_max_ms: float = 163.0
    action_frequency: int = 10


@dataclass
class RewardConfig:
    goal_reward: float = 100.0
    timeout_penalty: float = -50.0
    progress_weight: float = 3.0         # per NM of closure on the goal
    time_cost_per_s: float = -0.01
    #: Per-step cost of the commanded offset from the goal bearing, as a
    #: fraction of the full authority: w_offset at 150 deg, 0 when direct.
    #: The residual-mapping equivalent of v1's heading-alignment bonus, which
    #: v1 found necessary for C0. Detours stay cheap next to a -50 violation.
    w_offset: float = 0.5
    #: Fixed multiplier applied to the total reward instead of VecNormalize's
    #: running return normalisation, which scaled the per-step progress signal
    #: down to ~0.01 and moved while the critic was learning. Per-step rewards
    #: land at O(0.1-1), the goal at +10.
    reward_scale: float = 0.1
    #: Equal event penalties across the three channels. v1 had -50/-35/-30 and
    #: the policy learned to drain into the cheapest one (the sector).
    r_los_entry: float = -50.0
    r_obstacle_entry: float = -50.0
    r_sector_exit: float = -50.0
    #: One-off penalty the first time an episode stops being clean, on top of
    #: the per-event penalties. The scored objective is binary per episode,
    #: so the first violation is the expensive one; later events still carry
    #: their own penalties so a lost episode keeps minimising violation time.
    r_first_violation: float = -50.0
    #: Per second in violation, times (1 + 1.5 * depth) with depth clipped to
    #: depth_clip_nm (1 NM) for obstacles and to the 5 NM fraction for traffic.
    #: The first C1 run used 3 / 3 / 2 with unclipped depth and a single
    #: episode 6 NM inside an obstacle cost -3724 against a +100 goal; those
    #: tails dominated the critic and completion fell to 0.69.
    #: Traffic and obstacle channels are weighted equally: in C15 the traffic
    #: channel (2.5 NM band, severity 2) won every conflict with the obstacle
    #: channel (1 NM band, severity 1) and restricted episodes drifted 13 -> 22
    #: while intrusions fell 53 -> 16.
    w_los_severity: float = 2.0
    w_obstacle_severity: float = 2.0
    w_sector_severity: float = 0.5
    depth_clip_nm: float = 1.0
    #: Dense margin cost: fraction of a buffer penetrated, max over channels,
    #: times this weight per 10 s step. Sitting on a boundary costs about one
    #: step of progress, so the optimum stands off the surface instead of
    #: skimming it (the knife-edge the v1 SWA screen exposed).
    w_margin: float = 2.5
    obstacle_buffer_nm: float = 2.0
    sector_buffer_nm: float = 1.0
    #: 2.5 NM: at closing speeds up to 0.16 NM/s a 1.5 NM band was one
    #: decision step wide, too late to steer (C15 at 300k: intrusions
    #: sustained, median 55 s).
    traffic_buffer_nm: float = 2.5
    #: Potential-based shaping on the straight-ahead (route-walked) clearance
    #: over 60 s. Policy-invariant, but it is the anticipatory signal: with it
    #: off, C15 learned nothing about traffic in 300k steps because the first
    #: dense penalty arrived one step before the loss of separation. v1 needed
    #: the same term for the same reason.
    w_potential: float = 1.0
    potential_warning_nm: float = 3.0
    potential_sigma_nm: float = 1.0
    #: Intrusions scored within this many seconds of spawn are geometry, not
    #: behaviour (11.7% of episodes start inside 5 NM). No event penalty for
    #: them; severity still applies so the policy learns to open the range.
    spawn_grace_s: float = 15.0
    #: Training-only: end the episode on the first violation (as a truncation,
    #: never touching the scoring layer). Off by default; ablation candidate.
    terminate_on_violation: bool = False
    gamma: float = 0.995


@dataclass
class ReplayConfig:
    """Failure-focused replay: each worker keeps the scenarios it just failed
    (any violation or a timeout) and re-draws one with probability ``prob``
    instead of a fresh scenario. The policy is stochastic in training, so a
    replayed scenario is a new attempt at the same geometry, not a repeat."""
    enabled: bool = True
    prob: float = 0.25
    pool_size: int = 256
    #: Redraw training scenarios that are lost at t = 0 (spawn inside 5 NM of
    #: an intruder, start/goal inside a restricted area). About 11.7% of the
    #: official distribution. Evaluation is never filtered.
    skip_doomed: bool = True


@dataclass
class StageSpec:
    name: str
    n_intruders: int
    n_obstacles: int
    timesteps: int
    scenario_mix: dict | None = None
    eval_episodes: int = 100


DEFAULT_MIX = {"normal": 0.70, "obstacle_deadlock": 0.15, "dense_traffic": 0.10, "compound": 0.05}

#: C2 trains on the official distribution with a 30% hard-case mix; C3 is the
#: polish stage on the pure official distribution (what is scored), with a
#: larger pinned evaluation so checkpoint selection is less noisy.
CURRICULUM = (
    StageSpec("C0", 0, 0, 100_000, None, 50),
    StageSpec("C1", 0, 5, 400_000, None, 100),
    StageSpec("C15", 4, 5, 400_000, None, 100),
    StageSpec("C2", 10, 5, 1_500_000, DEFAULT_MIX, 200),
    StageSpec("C3", 10, 5, 1_000_000, None, 300),
)


@dataclass
class TrainConfig:
    n_envs: int = 8
    eval_every: int = 100_000
    eval_seed: int = 2042
    eval_workers: int = 8
    train_seed: int = 12345
    learning_rate: float = 3e-4
    buffer_size: int = 1_000_000
    batch_size: int = 256
    gradient_steps: int = 2
    learning_starts: int = 5_000
    tau: float = 0.005
    ent_coef: str = "auto_0.1"
    n_quantiles: int = 25
    n_critics: int = 2
    top_quantiles_to_drop: int = 2
    net_arch: tuple = (256, 256)
    device: str = "auto"
    #: Optional actor state_dict produced by scripts/distill_teacher.py; the
    #: curriculum then starts from a behaviour-cloned actor instead of random.
    init_actor: str | None = None
    #: Replay is only useful once there is something to fail at.
    replay_from_stage: str = "C1"


OFFICIAL_SEED = 42
DEV_SEEDS = (1042, 2042, 3042)


def assert_seed_allowed(seed, mode):
    if seed is not None and int(seed) == OFFICIAL_SEED and mode != "official":
        raise RuntimeError(
            f"Seed {OFFICIAL_SEED} is reserved for the final report; use one of {DEV_SEEDS} for {mode}.")
