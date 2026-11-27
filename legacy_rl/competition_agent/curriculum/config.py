"""Curriculum configurations, reward constants, and stage promotion specifications."""

from dataclasses import dataclass
from typing import Dict, Any, Tuple

NM2M = 1852.0

def compute_clean_n_steps(n_envs: int, target_rollout: int = 4096, batch_size: int = 256) -> int:
    """Calculates n_steps so that total rollout (n_steps * n_envs) is a clean multiple
    of batch_size (matching historical C2 rollout discipline).
    """
    raw_n_steps = max(64, target_rollout // n_envs)
    for candidate in range(raw_n_steps, raw_n_steps + 500):
        if (candidate * n_envs) % batch_size == 0:
            return candidate
    return raw_n_steps

@dataclass
class StageSpec:
    stage: int
    n_intruders: int
    n_obstacles: int = 5
    eval_episodes: int = 50
    chunk_timesteps: int = 100_000
    consecutive_pass_required: int = 2
    
    # Gate criteria
    min_completion_rate: float = 0.96      # 48/50 for traffic, 49/50 (0.98) for Stage 0
    max_restricted_events: int = 0
    max_restricted_time: float = 0.0
    max_sector_events: int = 0
    max_sector_time: float = 0.0
    max_los_episodes: int = 5              # max 5 out of 50 episodes with LoS
    max_mean_intrusion_time: float = 5.0   # <= 5.0s / episode mean
    max_single_intrusion_time: float = 60.0 # no single intrusion duration > 60s


@dataclass
class RewardConfig:
    # Safety Margins & Traffic
    traffic_warning_nm: float = 6.5
    official_los_nm: float = 5.0
    r_los_entry: float = -50.0
    w_los_severity: float = 3.0
    
    # Traffic Predictive Risk
    traffic_lookahead_s: float = 150.0
    sigma_distance_nm: float = 0.75
    sigma_time_s: float = 25.0
    w_traffic_pred: float = 1.0
    
    # No-Fly Zone (Obstacle)
    obstacle_warning_nm: float = 3.0
    sigma_obstacle_nm: float = 1.0
    r_obstacle_entry: float = -35.0
    w_obstacle_severity: float = 1.0
    w_obs_pred: float = 1.0
    
    # Sector Boundary
    sector_warning_nm: float = 5.0
    sigma_sector_nm: float = 1.5
    r_sector_exit: float = -30.0
    w_sector_severity: float = 0.5
    w_sec_pred: float = 1.0
    
    # Mission & Controllability
    goal_reward: float = 100.0
    timeout_penalty: float = -50.0
    progress_weight: float = 5.0
    time_cost_per_s: float = -0.01
    heading_alignment_weight: float = 0.1   # nudge agent to face goal; especially useful for C0

    # Action damping. Lateral displacement under a held turn grows as t^2 --
    # 236 m at 10 s, 1986 m at 30 s -- but only if the turn direction is HELD.
    # Failing episodes carry 41-148 heading reversals, which collapses that
    # integral to nearly zero; the feasibility shield needed a side-commitment
    # latch for exactly this reason. These two terms are the training-time,
    # RL-native version of that latch.
    #
    # Both default to 0.0, so the shipped reward is unchanged. Per Brittain &
    # Wei, a control-change penalty must stay well below the proximity
    # penalties (r_los_entry -50, r_obstacle_entry -35) or the agent buys
    # smoothness with safety, which is the opposite of the point.
    w_action_change: float = 0.0        # per step, x |delta action|
    w_heading_reversal: float = 0.0     # per step, when the turn flips sign
    
    # Discount factor
    gamma: float = 0.995


@dataclass(frozen=True)
class TD7Config:
    """Online TD7 defaults from the authors' reference implementation."""

    batch_size: int = 256
    buffer_size: int = 1_000_000
    discount: float = 0.99
    target_update_rate: int = 250
    exploration_noise: float = 0.10
    target_policy_noise: float = 0.20
    noise_clip: float = 0.50
    policy_freq: int = 2
    lap_alpha: float = 0.40
    min_priority: float = 1.0
    embedding_dim: int = 256
    hidden_dim: int = 256
    encoder_lr: float = 3e-4
    critic_lr: float = 3e-4
    actor_lr: float = 3e-4
    initial_random_steps: int = 25_000
    max_checkpoint_episodes: int = 20
    steps_before_checkpointing: int = 750_000
    checkpoint_reset_weight: float = 0.90


# Validated fair-comparison schedule. Every algorithm consumes this exact tuple.
EXISTING_CURRICULUM_SCHEDULE: Tuple[Dict[str, Any], ...] = (
    dict(name="C0", n_intruders=0, n_obstacles=0, label="Navigation Only",
         timesteps=100_000, warmup_steps=10_000, eval_freq=25_000),
    dict(name="C1", n_intruders=0, n_obstacles=5, label="Navigation + Obstacles",
         timesteps=500_000, warmup_steps=5_000, eval_freq=50_000),
    dict(name="C15", n_intruders=4, n_obstacles=5, label="Moderate Traffic (4 intruders)",
         timesteps=500_000, warmup_steps=5_000, eval_freq=50_000),
    dict(name="C2", n_intruders=10, n_obstacles=5, label="Full Competition (10 intruders)",
         timesteps=1_000_000, warmup_steps=10_000, eval_freq=50_000),
)
TOTAL_CURRICULUM_TIMESTEPS = sum(stage["timesteps"] for stage in EXISTING_CURRICULUM_SCHEDULE)

# Training/evaluation separation and stable off-policy curriculum handoffs.
# Seed 42 is intentionally absent: it is reserved for the final benchmark.
DEFAULT_TRAINING_SEED = 12_345
FINAL_BENCHMARK_SEED = 42
OFF_POLICY_STAGE_WARMUP_STEPS = 25_000
SB3_CONTRIB_GRADIENT_STEPS = 1
SB3_CONTRIB_INITIAL_ENTROPY = 0.1

# Optional post-curriculum TQC-v2 stage. It is deliberately not included in
# EXISTING_CURRICULUM_SCHEDULE, preserving the validated 2.1M comparison.
C2_HARD_STAGE: Dict[str, Any] = dict(
    name="C2HARD", n_intruders=10, n_obstacles=5,
    label="Targeted C2 hard-case fine-tuning",
    timesteps=300_000, warmup_steps=10_000, eval_freq=25_000,
    scenario_mix={
        "normal": 0.70,
        "obstacle_deadlock": 0.15,
        "dense_traffic": 0.10,
        "compound": 0.05,
    },
)


class CurriculumConfig:
    MAX_SCENARIO_INTRUDERS: int = 15   # Max BlueSky simulation capacity
    MAX_OBS_TRAFFIC: int = 5           # Neural network observation Top-5 slots
    MAX_INTRUDERS: int = 15            # Alias for scenario capacity
    MAX_OBSTACLES: int = 5
    EVAL_SEED_START: int = 1000
    
    @staticmethod
    def get_stage_spec(stage: int) -> StageSpec:
        if stage == 0:
            return StageSpec(
                stage=0,
                n_intruders=0,
                n_obstacles=0,
                eval_episodes=50,
                chunk_timesteps=100_000,
                consecutive_pass_required=2,
                min_completion_rate=0.95,
                max_restricted_events=0,
                max_restricted_time=0.0,
                max_sector_events=1,
                max_sector_time=10.0,
                max_los_episodes=0,
                max_mean_intrusion_time=0.0,
                max_single_intrusion_time=0.0,
            )
        elif stage == 1:
            return StageSpec(
                stage=1,
                n_intruders=1,
                n_obstacles=2,
                eval_episodes=50,
                chunk_timesteps=100_000,
                consecutive_pass_required=2,
                min_completion_rate=0.96,
                max_restricted_events=0,
                max_restricted_time=0.0,
                max_sector_events=0,
                max_sector_time=0.0,
                max_los_episodes=0,
                max_mean_intrusion_time=0.0,
                max_single_intrusion_time=0.0,
            )
        elif 2 <= stage <= 10:
            # Progressive obstacle/sector event allowances:
            # Stage 2-3: 10 events allowed, Stage 4-5: 8/6, Stage 6-7: 3/2, Stage 8+: 0
            _obs_schedule  = {2: 10, 3: 10, 4: 8, 5: 6, 6: 3, 7: 2, 8: 1, 9: 0, 10: 0}
            _sec_schedule  = {2: 5,  3: 5,  4: 4, 5: 3, 6: 2, 7: 1, 8: 1, 9: 0, 10: 0}
            _obs_time_sched = {2: 600.0, 3: 600.0, 4: 480.0, 5: 360.0, 6: 180.0, 7: 120.0, 8: 60.0, 9: 0.0, 10: 0.0}
            _sec_time_sched = {2: 300.0, 3: 300.0, 4: 240.0, 5: 180.0, 6: 120.0, 7: 60.0,  8: 60.0, 9: 0.0, 10: 0.0}
            return StageSpec(
                stage=stage,
                n_intruders=stage,
                n_obstacles=5,
                eval_episodes=50,
                chunk_timesteps=100_000,
                consecutive_pass_required=2,
                min_completion_rate=0.96,
                max_restricted_events=_obs_schedule[stage],
                max_restricted_time=_obs_time_sched[stage],
                max_sector_events=_sec_schedule[stage],
                max_sector_time=_sec_time_sched[stage],
                max_los_episodes=5,
                max_mean_intrusion_time=5.0,
                max_single_intrusion_time=60.0,
            )
        elif 11 <= stage <= 15:
            # Stress curriculum stages
            return StageSpec(
                stage=stage,
                n_intruders=stage,
                n_obstacles=5,
                eval_episodes=50,
                chunk_timesteps=100_000,
                consecutive_pass_required=2,
                min_completion_rate=0.96,
                max_restricted_events=0,
                max_restricted_time=0.0,
                max_sector_events=0,
                max_sector_time=0.0,
                max_los_episodes=5,
                max_mean_intrusion_time=5.0,
                max_single_intrusion_time=60.0,
            )
        elif stage == 99:
            # FINAL_OFFICIAL stage after Stage 11 passes
            return StageSpec(
                stage=10,
                n_intruders=10,
                n_obstacles=5,
                eval_episodes=200,
                chunk_timesteps=1_000_000,
                consecutive_pass_required=1,
                min_completion_rate=0.96,
                max_restricted_events=0,
                max_restricted_time=0.0,
                max_sector_events=0,
                max_sector_time=0.0,
                max_los_episodes=5,
                max_mean_intrusion_time=5.0,
                max_single_intrusion_time=60.0,
            )
        else:
            raise ValueError(f"Unknown stage: {stage}")
