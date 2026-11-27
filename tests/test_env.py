import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pytest

from bluesky_gym.envs.competition_env import CompetitionEnv
from atc_agent.config import ActionConfig, ReplayConfig
from atc_agent.env import AtcEnv, make_env, speed_target_ms
from atc_agent.evaluation import materialize
from atc_agent.scenarios import doomed_reasons


@pytest.fixture(scope="module")
def env():
    e = make_env(replay_cfg=ReplayConfig(enabled=False))
    yield e
    e.close()


def test_scoring_layer_is_inherited_unchanged():
    assert AtcEnv._update_metrics is CompetitionEnv._update_metrics
    assert AtcEnv._get_info is CompetitionEnv._get_info
    assert AtcEnv._init_metrics is CompetitionEnv._init_metrics


def test_observation_matches_space_and_is_finite(env):
    obs, info = env.reset(seed=2042)
    assert env.observation_space.contains(obs)
    assert all(np.isfinite(v).all() for v in obs.values())
    for _ in range(5):
        obs, r, te, tr, info = env.step(np.zeros(2, dtype=np.float32))
        assert env.observation_space.contains(obs)
        assert np.isfinite(r)
    assert set(info["reward_components"]) >= {"progress", "margin", "los_event", "obstacle_event", "sector_event"}


def test_fan_prefers_headings_away_from_obstacles(env):
    """Across many states, the candidate with the worst obstacle clearance is
    never strictly better than the best one, and at least one state shows a
    real spread (the fan is informative, not constant)."""
    spreads = []
    for seed in (3042, 1042, 2042, 4042, 5042, 6042):     # a given seed may place no obstacle near the flight path
        env.reset(seed=seed)
        for _ in range(40):
            obs, _, te, tr, _ = env.step(np.zeros(2, dtype=np.float32))
            fan = obs["fan"]
            obstacle_cols = fan[:, :len(env.obs_cfg.fan_windows_s)]
            spreads.append(float(obstacle_cols.min(axis=1).max() - obstacle_cols.min(axis=1).min()))
            if te or tr:
                env.reset()
        if max(spreads) > 0.05:
            break
    assert max(spreads) > 0.05


def test_residual_action_is_goal_anchored(env):
    env.reset(seed=1042)
    env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert abs(env.obs_builder.cmd_offset_deg) < 1e-6
    env.step(np.array([0.5, 0.0], dtype=np.float32))
    expected = 0.5 ** env.action_cfg.residual_exponent * env.action_cfg.residual_deg
    assert abs(env.obs_builder.cmd_offset_deg - expected) < 1e-6
    env.step(np.array([-1.0, 0.0], dtype=np.float32))
    assert abs(env.obs_builder.cmd_offset_deg + env.action_cfg.residual_deg) < 1e-6


def test_speed_mapping_is_bounded_and_nominal_at_zero():
    ac = ActionConfig()
    assert speed_target_ms(0.0, ac) == ac.v_nominal_ms
    assert speed_target_ms(1.0, ac) == ac.v_max_ms
    assert speed_target_ms(-1.0, ac) == ac.v_min_ms


def test_doomed_filter_matches_known_rate():
    scenarios, manifest = materialize(300, 2042)
    rate = manifest["doomed_count"] / 300
    assert 0.05 < rate < 0.18, rate
    assert all(set(doomed_reasons(s)) <= {"spawn_los", "start_in_restricted", "goal_in_restricted",
                                          "start_outside_sector"} for s in scenarios)


def test_training_env_skips_doomed_scenarios():
    e = make_env(replay_cfg=ReplayConfig(enabled=True, prob=0.0, skip_doomed=True))
    try:
        e.reset(seed=2042)
        for _ in range(30):
            assert not doomed_reasons(e.scenario), doomed_reasons(e.scenario)
            e.reset()
    finally:
        e.close()


def test_seed_42_is_refused_for_development():
    from atc_agent.config import assert_seed_allowed
    with pytest.raises(RuntimeError):
        assert_seed_allowed(42, "dev")
    assert_seed_allowed(42, "official") is None
