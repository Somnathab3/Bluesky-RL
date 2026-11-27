"""One authoritative environment construction routine for final-policy
inference, evaluation, and GIF recording.

Both builders preserve the official scoring path unchanged (_update_metrics /
_get_info / termination / scenario generation / seed semantics all come from
the upstream CompetitionEnv / CompetitionZooEnv classes) -- only the
participant-facing observation and reward hooks are overridden, exactly as
the competition rules permit (docs/competition/COMPETITION.md).
"""

from __future__ import annotations

from competition_agent.curriculum.config import RewardConfig
from competition_agent.curriculum.margin_reward import MarginRewardEnv
from competition_agent.multiagent.env import MultiAgentMarginEnv


def build_sa_env(
    n_intruders: int = 10,
    n_obstacles: int = 5,
    max_intruders: int = 10,
    render_mode: str | None = None,
    reward_config: RewardConfig | None = None,
    **kwargs,
):
    """CompetitionEnv-v0 wrapped with the exact observation/reward stack the
    final_sa checkpoint was trained on (competition_agent/training/train_fixed_curriculum.py)."""
    return MarginRewardEnv(
        reward_config=reward_config or RewardConfig(),
        max_intruders=max_intruders,
        n_intruders=n_intruders,
        n_obstacles=n_obstacles,
        render_mode=render_mode,
        **kwargs,
    )


def build_ma_env(
    n_agents: int = 10,
    n_obstacles: int = 5,
    max_intruders: int = 10,
    render_mode: str | None = None,
    reward_config: RewardConfig | None = None,
    **kwargs,
):
    """CompetitionZooEnv (official multi-agent metrics/termination, unchanged)
    with the same local observation/reward stack as build_sa_env, so the
    frozen final_sa checkpoint can be deployed decentralized/zero-shot."""
    return MultiAgentMarginEnv(
        reward_config=reward_config or RewardConfig(),
        max_intruders=max_intruders,
        n_agents=n_agents,
        n_obstacles=n_obstacles,
        render_mode=render_mode,
        **kwargs,
    )
