"""C2-compatible local observations and rewards for the official MA environment.

Only the participant-facing observation, reward, and horizontal action hooks are
overridden.  Official metric accounting and termination remain inherited from
``CompetitionZooEnv``.
"""

from __future__ import annotations

from collections.abc import Mapping

import bluesky as bs
import numpy as np

from bluesky_zoo.competition.competition import CompetitionZooEnv
from competition_agent.curriculum.config import RewardConfig
from competition_agent.curriculum.margin_reward import MarginRewardEnv
from competition_agent.env.observation_wrapper import PhysicsObservationEnv


class MultiAgentMarginEnv(CompetitionZooEnv):
    """Ten-aircraft parallel env with the exact established C2 local MDP.

    The single-agent feature/reward implementations are deliberately invoked
    directly after binding an aircraft-local context.  Stateful values are
    copied into and out of per-callsign dictionaries on every invocation, so
    one aircraft can never supply history to another.
    """

    MpS2Kt = MarginRewardEnv.MpS2Kt

    def __init__(
        self,
        reward_config: RewardConfig | None = None,
        max_intruders: int = 10,
        delta_v_max: float = 15.0,
        **kwargs,
    ):
        n_agents = int(kwargs.get("n_agents", 10))
        scenario = kwargs.get("scenario")
        if scenario is not None:
            n_agents = len(scenario.agents)
        if max_intruders < n_agents - 1:
            raise ValueError(
                "max_intruders must fit every other MA aircraft; "
                f"got {max_intruders} for {n_agents} agents"
            )

        self.max_intruders = int(max_intruders)
        self.delta_v_max = float(delta_v_max)
        self.reward_cfg = reward_config or RewardConfig()
        self.gamma = self.reward_cfg.gamma

        # These dictionaries exist before super().__init__/reset so every hook
        # is safe from the first observation onward.
        self._prev_heading_action_by_agent: dict[str, float] = {}
        self._prev_speed_action_by_agent: dict[str, float] = {}
        self._obs_prev_goal_distance_by_agent: dict[str, float | None] = {}
        self._reward_prev_goal_distance_by_agent: dict[str, float] = {}
        self._prev_safety_potential_by_agent: dict[str, float] = {}
        self._last_action_by_agent: dict[str, np.ndarray] = {}
        self._action_before_step_by_agent: dict[str, np.ndarray] = {}
        self._los_active_set_by_agent: dict[str, set[str]] = {}
        self._last_reward_components_by_agent: dict[str, dict[str, float]] = {}

        super().__init__(**kwargs)
        local_space = PhysicsObservationEnv._build_observation_space(self)
        self.observation_spaces = {
            agent: local_space for agent in self.possible_agents
        }

    # The C2 feature and reward implementations call these methods on self.
    _ll_to_m = PhysicsObservationEnv._ll_to_m
    normalized_speed_to_target_mps = MarginRewardEnv.normalized_speed_to_target_mps
    _compute_traffic_potential = MarginRewardEnv._compute_traffic_potential
    _compute_obstacle_potential = MarginRewardEnv._compute_obstacle_potential
    _compute_sector_potential = MarginRewardEnv._compute_sector_potential
    _compute_unified_safety_potential = MarginRewardEnv._compute_unified_safety_potential
    _get_goal_distance = MarginRewardEnv._get_goal_distance

    def _initialize_agent_state(self) -> None:
        for ac_id in self.possible_agents:
            self._prev_heading_action_by_agent[ac_id] = 0.0
            self._prev_speed_action_by_agent[ac_id] = 0.0
            self._obs_prev_goal_distance_by_agent[ac_id] = None
            self._last_action_by_agent[ac_id] = np.zeros(2, dtype=float)
            self._action_before_step_by_agent[ac_id] = np.zeros(2, dtype=float)
            self._los_active_set_by_agent[ac_id] = set()
            self._last_reward_components_by_agent[ac_id] = {}

    def _bind_agent_context(self, ac_id: str) -> None:
        """Expose one callsign's state under the names used by the SA code."""
        self.agent = ac_id
        self.goal_lat, self.goal_lon = self._goal[ac_id]
        self.intruder_ids = [other for other in self.agents if other != ac_id]
        self._prev_heading_action = self._prev_heading_action_by_agent[ac_id]
        self._prev_speed_action = self._prev_speed_action_by_agent[ac_id]
        self._obs_prev_goal_distance = self._obs_prev_goal_distance_by_agent[ac_id]
        self._reward_prev_goal_distance = self._reward_prev_goal_distance_by_agent.get(
            ac_id, 0.0
        )
        self._prev_safety_potential = self._prev_safety_potential_by_agent.get(
            ac_id, 0.0
        )
        self._last_action_arr = self._last_action_by_agent[ac_id].copy()
        self._action_before_this_step = self._action_before_step_by_agent[ac_id].copy()
        self._los_active_set = set(self._los_active_set_by_agent[ac_id])
        self._last_reward_components = dict(
            self._last_reward_components_by_agent[ac_id]
        )

    def _store_agent_context(self, ac_id: str) -> None:
        self._prev_heading_action_by_agent[ac_id] = float(self._prev_heading_action)
        self._prev_speed_action_by_agent[ac_id] = float(self._prev_speed_action)
        self._obs_prev_goal_distance_by_agent[ac_id] = self._obs_prev_goal_distance
        self._reward_prev_goal_distance_by_agent[ac_id] = float(
            self._reward_prev_goal_distance
        )
        self._prev_safety_potential_by_agent[ac_id] = float(
            self._prev_safety_potential
        )
        self._last_action_by_agent[ac_id] = self._last_action_arr.copy()
        self._action_before_step_by_agent[ac_id] = (
            self._action_before_this_step.copy()
        )
        self._los_active_set_by_agent[ac_id] = set(self._los_active_set)
        self._last_reward_components_by_agent[ac_id] = dict(
            self._last_reward_components
        )

    def reset(self, seed=None, options=None):
        self._initialize_agent_state()
        observations, infos = super().reset(seed=seed, options=options)
        for ac_id in self.agents:
            self._bind_agent_context(ac_id)
            self._reward_prev_goal_distance = self._get_goal_distance()
            self._prev_safety_potential = self._compute_unified_safety_potential()
            self._last_reward_components = {}
            self._store_agent_context(ac_id)
        return observations, infos

    def _get_obs(self, ac_id):
        self._bind_agent_context(ac_id)
        observation = PhysicsObservationEnv._get_obs(self, ac_id)
        self._store_agent_context(ac_id)
        return observation

    def _get_action(self, ac_id, action):
        self._bind_agent_context(ac_id)
        MarginRewardEnv._get_action(self, ac_id, action)
        self._store_agent_context(ac_id)

    def _get_reward(self, ac_id):
        self._bind_agent_context(ac_id)
        all_baselines = self._reward_baseline
        try:
            # MarginRewardEnv is written for CompetitionEnv, whose baseline is
            # a single metric dict.  Bind the equivalent aircraft-local dict.
            self._reward_baseline = all_baselines[ac_id]
            reward = MarginRewardEnv._get_reward(self, ac_id)
        finally:
            self._reward_baseline = all_baselines
        self._store_agent_context(ac_id)
        return reward

    def step(self, actions):
        observations, rewards, terminations, truncations, infos = super().step(actions)
        for ac_id, info in infos.items():
            info["reward_components"] = dict(
                self._last_reward_components_by_agent.get(ac_id, {})
            )
        return observations, rewards, terminations, truncations, infos

    def centralized_state(
        self, observations: Mapping[str, Mapping[str, np.ndarray]] | None = None
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Return padded local observations plus a matching active-agent mask.

        The aircraft dimension is a set dimension.  A centralized network must
        aggregate it with a masked permutation-invariant operator; callers must
        not flatten it in callsign order.
        """
        if observations is None:
            observations = {ac_id: self._get_obs(ac_id) for ac_id in self.agents}
        active = set(observations)
        mask = np.asarray(
            [1.0 if ac_id in active else 0.0 for ac_id in self.possible_agents],
            dtype=np.float32,
        )
        zero = {
            key: np.zeros(space.shape, dtype=np.float32)
            for key, space in next(iter(self.observation_spaces.values())).spaces.items()
        }
        state = {
            key: np.stack(
                [
                    np.asarray(observations.get(ac_id, zero)[key], dtype=np.float32)
                    for ac_id in self.possible_agents
                ],
                axis=0,
            )
            for key in zero
        }
        return state, mask

    @property
    def per_agent_state(self) -> dict[str, Mapping[str, object]]:
        """Read-only diagnostic view used by isolation tests and telemetry."""
        return {
            ac_id: {
                "previous_heading_action": self._prev_heading_action_by_agent[ac_id],
                "previous_speed_action": self._prev_speed_action_by_agent[ac_id],
                "observation_previous_goal_distance": self._obs_prev_goal_distance_by_agent[ac_id],
                "reward_previous_goal_distance": self._reward_prev_goal_distance_by_agent.get(ac_id),
                "previous_safety_potential": self._prev_safety_potential_by_agent.get(ac_id),
                "active_los": frozenset(self._los_active_set_by_agent[ac_id]),
            }
            for ac_id in self.possible_agents
        }
