"""Environment construction for the final entry.

Thin, documented delegation to the already-validated internal factories in
competition_agent/inference/env_factory.py -- deliberately NOT a copy of that
code, so there is exactly one definition of the env stack the frozen
checkpoint was trained on.

Both builders keep the official scoring path untouched: _update_metrics,
_get_info, termination/truncation, scenario generation and seed semantics are
all inherited unchanged from CompetitionEnv / CompetitionZooEnv. Only the
three participant-facing hooks the rules permit (_get_obs, _get_reward,
_get_action) are overridden.
"""

from __future__ import annotations

from competition_agent.inference.env_factory import build_ma_env, build_sa_env
from competition_entry.config import MDP, OFFICIAL


def make_sa_env(render_mode: str | None = None, reward_config=None,
                n_intruders: int | None = None, n_obstacles: int | None = None,
                **kwargs):
    """Official single-agent track: ownship + 10 scripted intruders + 5 obstacles.

    n_intruders/n_obstacles are overridable for curriculum training and for
    masking tests only; the official protocol always uses the defaults.
    """
    return build_sa_env(
        n_intruders=OFFICIAL["sa_n_intruders"] if n_intruders is None else n_intruders,
        n_obstacles=OFFICIAL["sa_n_obstacles"] if n_obstacles is None else n_obstacles,
        max_intruders=MDP["max_intruders"],
        render_mode=render_mode,
        reward_config=reward_config,
        **kwargs,
    )


def make_ma_env(n_agents: int | None = None, render_mode: str | None = None,
                reward_config=None, n_obstacles: int | None = None, **kwargs):
    """Official multi-agent track: 10 learning-controlled aircraft + 5 obstacles.

    Every aircraft sees only its own local observation, in exactly the same
    241-d layout the single-agent actor was trained on.
    """
    return build_ma_env(
        n_agents=n_agents or OFFICIAL["ma_n_agents"],
        n_obstacles=OFFICIAL["ma_n_obstacles"] if n_obstacles is None else n_obstacles,
        max_intruders=MDP["max_intruders"],
        render_mode=render_mode,
        reward_config=reward_config,
        **kwargs,
    )
