"""AtcEnv: CompetitionEnv-v0 with the v2 observation, action mapping and reward.

Only the three participant hooks are overridden (_get_obs, _get_action,
_get_reward) plus step/reset bookkeeping. The scoring layer
(_update_metrics, _get_info, termination, the scenario generator and the seed
semantics) is inherited unchanged -- tests/test_env.py asserts that the
scoring methods are the parent's own.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import bluesky as bs
import gymnasium as gym
from gymnasium import spaces

from bluesky_gym.envs.competition_env import CompetitionEnv
from core.tools import kwikqdrdist

from .config import ActionConfig, ObsConfig, ReplayConfig, RewardConfig
from .dynamics import turn_ceiling_deg_per_s
from .forecast import ClearanceFan, live_intruders, predict_intruder_tracks, remaining_route_nm
from .geometry import HazardField, bearing_deg, latlon_to_nm, wrap180
from .observation import AHEAD_S, ObservationBuilder, StepContext
from .reward import RewardTracker
from .scenarios import C2HardScenarioGenerator, FeasibleScenarioGenerator

MpS2Kt = 1.94384


def build_context(env, hz, obs_cfg, fan, ahead_fan, ac_id, rich_fan=None, action_cfg=None):
    """Compute the StepContext for ``ac_id`` on any CompetitionEnv-derived env.

    Module-level so the distillation probe can run it against the v1 teacher's
    environment: it only reads bs.traf and the attributes every CompetitionEnv
    has (scenario, goal_lat/lon, intruder_ids, metrics).
    """
    center = hz.center
    ac_idx = bs.traf.id2idx(ac_id)
    x, y = latlon_to_nm(center, bs.traf.lat[ac_idx], bs.traf.lon[ac_idx])
    x, y = float(x), float(y)
    hdg = float(bs.traf.hdg[ac_idx])
    tas = float(bs.traf.tas[ac_idx])
    gx, gy = latlon_to_nm(center, env.goal_lat, env.goal_lon)
    gx, gy = float(gx), float(gy)
    # goal bearing and distance from the scorer's own great-circle function, so the
    # observation, the action anchor and the capture test share one definition
    qdr, goal_dist = kwikqdrdist(bs.traf.lat[ac_idx], bs.traf.lon[ac_idx], env.goal_lat, env.goal_lon)
    goal_brg = float(qdr) % 360.0
    goal_dist = float(goal_dist)

    ix, iy, ih, ig, idx = live_intruders(env, center)
    if obs_cfg.use_intruder_routes:
        routes = [remaining_route_nm(env, center, k, j) for k, j in idx]
    else:
        routes = [(np.empty(0), np.empty(0)) for _ in idx]
    n_samples = max(fan.n_samples, ahead_fan.n_samples, int(round(120.0 / obs_cfg.fan_dt_s)))
    tracks = predict_intruder_tracks(ix, iy, ih, ig, routes, n_samples, obs_cfg.fan_dt_s)

    targets = (goal_brg + np.asarray(obs_cfg.fan_offsets_deg)) % 360.0
    fan_out = fan(hz, x, y, hdg, tas, targets, tracks[:, :fan.n_samples])
    ahead_raw = ahead_fan(hz, x, y, hdg, tas, np.array([hdg]), tracks[:, :ahead_fan.n_samples])
    ax, ay = ahead_raw["xs"].ravel(), ahead_raw["ys"].ravel()
    ahead_each = hz.obstacle_clearance_each(ax, ay)
    ahead = {
        "obstacle": float(ahead_raw["obstacle"][0, 0]),
        "sector": float(ahead_raw["sector"][0, 0]),
        "traffic": float(ahead_raw["traffic"][0, 0]),
        "obstacle_each": ahead_each.min(axis=1) if ahead_each.shape[0] else np.empty(0),
    }

    rich = None
    if rich_fan is not None:
        ac = action_cfg or ActionConfig()
        rtargets = (goal_brg + np.asarray(obs_cfg.rich_offsets_deg)) % 360.0
        if tracks.shape[1] >= rich_fan.n_samples:
            rtracks = tracks[:, :rich_fan.n_samples]
        else:
            rtracks = predict_intruder_tracks(ix, iy, ih, ig, routes, rich_fan.n_samples, obs_cfg.fan_dt_s)
        rich = {}
        for s_key in (-1.0, 0.0, 1.0):
            f = rich_fan(hz, x, y, hdg, speed_target_ms(s_key, ac), rtargets, rtracks)
            f["d_end"] = np.hypot(f["xs"][:, -1] - gx, f["ys"][:, -1] - gy)
            rich[s_key] = f

    obs_each = hz.obstacle_clearance_each(np.array([x]), np.array([y]))[:, 0]
    sec = float(hz.sector_clearance(np.array([x]), np.array([y]))[0])
    sep = float(np.hypot(ix - x, iy - y).min()) - hz.intrusion_distance_nm if ix.shape[0] else np.inf

    return StepContext(
        x=x, y=y, hdg=hdg, tas=tas, goal_x=gx, goal_y=gy, goal_bearing=goal_brg,
        goal_dist_nm=goal_dist, flight_time=float(env.metrics[ac_id]["flight_time"]),
        intr_x=ix, intr_y=iy, intr_hdg=ih, intr_gs=ig, intr_routes=routes, intr_tracks=tracks,
        fan=fan_out, ahead=ahead, obstacle_clear_each=obs_each, sector_clear=sec, traffic_sep_min=sep,
        rich=rich,
    )


def residual_offset_deg(a_hdg, ac: ActionConfig):
    """Commanded offset from the goal bearing for a heading action in [-1, 1]."""
    return float(ac.residual_deg * np.sign(a_hdg) * abs(a_hdg) ** ac.residual_exponent)


def speed_target_ms(a_spd, ac: ActionConfig):
    if a_spd >= 0.0:
        return ac.v_nominal_ms + a_spd * (ac.v_max_ms - ac.v_nominal_ms)
    return ac.v_nominal_ms + a_spd * (ac.v_nominal_ms - ac.v_min_ms)


class ObservationProbe:
    """Produce v2 observations from any live CompetitionEnv (used for distillation)."""

    def __init__(self, obs_cfg: ObsConfig | None = None, action_cfg: ActionConfig | None = None):
        self.obs_cfg = obs_cfg or ObsConfig()
        self.action_cfg = action_cfg or ActionConfig()
        self.builder = ObservationBuilder(self.obs_cfg)
        self.fan = ClearanceFan(self.obs_cfg.fan_windows_s, self.obs_cfg.fan_dt_s)
        self.ahead_fan = ClearanceFan(((0.0, AHEAD_S),), self.obs_cfg.fan_dt_s)
        self.rich_fan = ClearanceFan(self.obs_cfg.rich_windows_s, self.obs_cfg.fan_dt_s) if self.obs_cfg.rich_fan else None
        self._hz = None
        self._scenario = None

    def reset(self):
        self.builder.reset()

    def hazards(self, env):
        env = getattr(env, "unwrapped", env)
        if self._scenario is not env.scenario:
            self._hz = HazardField.from_env(env)
            self._scenario = env.scenario
        return self._hz

    def observe(self, env):
        env = getattr(env, "unwrapped", env)
        hz = self.hazards(env)
        ctx = build_context(env, hz, self.obs_cfg, self.fan, self.ahead_fan, env.agent,
                            rich_fan=self.rich_fan, action_cfg=self.action_cfg)
        ceiling = float(turn_ceiling_deg_per_s(ctx.tas)) * self.action_cfg.action_frequency
        return self.builder.build(ctx, hz, env.episode_time_limit, ceiling), ctx


class AtcEnv(CompetitionEnv):
    def __init__(self, obs_cfg: ObsConfig | None = None, action_cfg: ActionConfig | None = None,
                 reward_cfg: RewardConfig | None = None, replay_cfg: ReplayConfig | None = None,
                 n_intruders: int = 10, n_obstacles: int = 5,
                 scenario_mix: dict | None = None, render_mode=None, teacher_labels: bool = False):
        self.teacher_labels = bool(teacher_labels)
        self._teacher = None
        self.obs_cfg = obs_cfg or ObsConfig()
        self.action_cfg = action_cfg or ActionConfig()
        self.reward_cfg = reward_cfg or RewardConfig()
        self.replay_cfg = replay_cfg or ReplayConfig(enabled=False)
        super().__init__(render_mode=render_mode, n_intruders=n_intruders, n_obstacles=n_obstacles,
                         d_heading=self.action_cfg.d_heading_deg,
                         action_frequency=self.action_cfg.action_frequency)
        if scenario_mix:
            self.scenario_generator = C2HardScenarioGenerator(scenario_mix)
        if self.replay_cfg.skip_doomed:
            self.scenario_generator = FeasibleScenarioGenerator(self.scenario_generator)
        self.obs_builder = ObservationBuilder(self.obs_cfg)
        self.reward_tracker = RewardTracker(self.reward_cfg)
        self.fan = ClearanceFan(self.obs_cfg.fan_windows_s, self.obs_cfg.fan_dt_s)
        self.ahead_fan = ClearanceFan(((0.0, AHEAD_S),), self.obs_cfg.fan_dt_s)
        self.rich_fan = ClearanceFan(self.obs_cfg.rich_windows_s, self.obs_cfg.fan_dt_s) if self.obs_cfg.rich_fan else None
        self.observation_space = self.obs_builder.space()
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self._hz = None
        self._hz_scenario = None
        self._ctx = None
        self._violated_this_step = False
        self._episode_violated = False
        self._replay_pool = deque(maxlen=self.replay_cfg.pool_size)
        self._replayed = False
        if self.teacher_labels:
            from .mpc import MPCController
            self._teacher = MPCController(self.obs_cfg, self.action_cfg)

    # ------------------------------------------------------------ lifecycle
    def reset(self, seed=None, options=None):
        self.obs_builder.reset()
        self._violated_this_step = False
        self._episode_violated = False
        self._replayed = False
        if seed is not None:
            # seed self.np_random only (gymnasium.Env.reset); the scenario is drawn below, so seed=42 yields the
            # official first scenario instead of discarding it as CompetitionEnv.reset(seed) would here
            gym.Env.reset(self, seed=seed)
        if (self._fixed_scenario is None and self.replay_cfg.enabled and self._replay_pool
                and self.np_random.random() < self.replay_cfg.prob):
            replay = self._replay_pool[int(self.np_random.integers(len(self._replay_pool)))]
            self._fixed_scenario = replay
            try:
                obs, info = super().reset(seed=None, options=options)
            finally:
                self._fixed_scenario = None
            self._replayed = True
        else:
            obs, info = super().reset(seed=None, options=options)
        self.reward_tracker.reset(self._ctx)
        if self._teacher is not None:
            self._teacher.reset()
        info["scenario_type"] = getattr(self.scenario_generator, "last_scenario_type", "normal")
        info["replayed"] = self._replayed
        info["doomed_rejected"] = getattr(self.scenario_generator, "rejected", 0)
        return obs, info

    def step(self, action):
        label = None
        if self._teacher is not None and self._ctx is not None:
            label, _ = self._teacher.act(self)          # the teacher's decision for the CURRENT state
        obs, reward, terminated, truncated, info = super().step(action)
        if label is not None:
            info["teacher_action_obs"] = label
            # commitment term follows what was actually flown, not what the teacher wanted
            self._teacher.prev_offset = float(getattr(self, "_offset_fraction", 0.0)) * self.action_cfg.residual_deg
        info["reward_components"] = dict(self.reward_tracker.components)
        info["scenario_type"] = getattr(self.scenario_generator, "last_scenario_type", "normal")
        info["replayed"] = self._replayed
        self._episode_violated |= self._violated_this_step
        if self.reward_cfg.terminate_on_violation and self._violated_this_step and not terminated:
            truncated = True
        if (terminated or truncated) and self.replay_cfg.enabled and self._fixed_scenario is None:
            failed = self._episode_violated or not info["waypoint_reached"]
            if failed and not self._replayed:
                self._replay_pool.append(self.scenario)
        return obs, reward, terminated, truncated, info

    def _hazards(self):
        if self._hz_scenario is not self.scenario:
            self._hz = HazardField.from_env(self)
            self._hz_scenario = self.scenario
        return self._hz

    # --------------------------------------------------------------- action
    def _goal_bearing(self, ac_idx):
        qdr, _ = kwikqdrdist(bs.traf.lat[ac_idx], bs.traf.lon[ac_idx], self.goal_lat, self.goal_lon)
        return float(qdr) % 360.0

    def _get_action(self, ac_id, action):
        raw = np.nan_to_num(np.asarray(action, dtype=float), nan=0.0, posinf=1.0, neginf=-1.0)
        a_hdg = float(np.clip(raw[0], -1.0, 1.0))
        a_spd = float(np.clip(raw[1], -1.0, 1.0))
        ac_idx = bs.traf.id2idx(ac_id)
        ac = self.action_cfg
        goal_brg = self._goal_bearing(ac_idx)
        if ac.heading_mode == "residual":
            target = (goal_brg + residual_offset_deg(a_hdg, ac)) % 360.0
        else:
            target = (float(bs.traf.hdg[ac_idx]) + a_hdg * ac.d_heading_deg) % 360.0
        if not np.isfinite(target):
            # a transient non-finite sim state would otherwise reach the BlueSky
            # stack as "HDG KL001 nan" (seen twice in 1.5M steps); hold heading
            current = float(bs.traf.hdg[ac_idx])
            target = current % 360.0 if np.isfinite(current) else 0.0
            goal_brg = target
        self._offset_fraction = float(wrap180(target - goal_brg)) / ac.residual_deg
        if not np.isfinite(self._offset_fraction):
            self._offset_fraction = 0.0
        bs.stack.stack(f"HDG {ac_id} {target}")
        bs.stack.stack(f"SPD {ac_id} {speed_target_ms(a_spd, ac) * MpS2Kt}")
        self.obs_builder.record_action(a_hdg, a_spd, float(wrap180(target - goal_brg)))

    # ---------------------------------------------------------- observation
    def _get_obs(self, ac_id):
        hz = self._hazards()
        self._ctx = build_context(self, hz, self.obs_cfg, self.fan, self.ahead_fan, ac_id,
                                  rich_fan=self.rich_fan, action_cfg=self.action_cfg)
        ceiling = float(turn_ceiling_deg_per_s(self._ctx.tas)) * self.action_cfg.action_frequency
        obs = self.obs_builder.build(self._ctx, hz, self.episode_time_limit, ceiling)
        # never let a non-finite value reach the network or the replay buffer
        return {k: np.nan_to_num(v, nan=0.0, posinf=3.0, neginf=-3.0) for k, v in obs.items()}

    # --------------------------------------------------------------- reward
    def _get_reward(self, ac_id):
        dt = self.action_frequency * self.sim_dt
        reward, violated = self.reward_tracker.step(
            self.metrics[ac_id], self._reward_baseline, self._ctx, self.episode_time_limit, dt,
            offset_fraction=getattr(self, "_offset_fraction", 0.0))
        self._violated_this_step = violated
        return reward if np.isfinite(reward) else 0.0


def make_env(n_intruders=10, n_obstacles=5, scenario_mix=None, obs_cfg=None, action_cfg=None,
             reward_cfg=None, replay_cfg=None, render_mode=None, teacher_labels=False):
    return AtcEnv(obs_cfg=obs_cfg, action_cfg=action_cfg, reward_cfg=reward_cfg, replay_cfg=replay_cfg,
                  n_intruders=n_intruders, n_obstacles=n_obstacles, scenario_mix=scenario_mix,
                  render_mode=render_mode, teacher_labels=teacher_labels)
