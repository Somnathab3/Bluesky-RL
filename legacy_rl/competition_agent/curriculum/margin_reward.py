"""Performance-driven safety-margin reward environment wrapper.

Implements the clean 11-component reward priority:
1. SAFETY (Anticipatory PBRS + Event Penalties + Severity/Duration)
2. GOAL / CONTROLLABILITY (Goal reach + Progress + Time cost)

R = R_goal + R_terminal + R_progress + R_time + R_safety_predictive
    + R_los_event + R_los_severity
    + R_obstacle_event + R_obstacle_severity
    + R_sector_event + R_sector_severity
"""

import numpy as np
import bluesky as bs

from competition_agent.env.observation_wrapper import PhysicsObservationEnv, HORIZON_S, NM2M, PROTECTED_RADIUS_M
from competition_agent.features import coordinate_frames as cf
from competition_agent.features import cpa as cpa_mod
from competition_agent.features import obstacle_geometry as og
from competition_agent.features import sector_geometry as sg
from competition_agent.curriculum.config import RewardConfig, CurriculumConfig
from core.tools import kwikqdrdist
from bluesky_gym.envs.common.functions import bound_angle_positive_negative_180


OBSTACLE_SECTOR_HORIZON_S = 60.0
OBSTACLE_SECTOR_DT = 5.0


class MarginRewardEnv(PhysicsObservationEnv):
    """PhysicsObservationEnv + Safety-Margin Reward + Absolute Bounded Target Speed Action."""

    MpS2Kt = 1.94384

    def __init__(self, reward_config: RewardConfig = None, max_intruders: int = CurriculumConfig.MAX_INTRUDERS, delta_v_max: float = 15.0, **kwargs):
        super().__init__(max_intruders=max_intruders, **kwargs)
        self.delta_v_max = float(delta_v_max)
        self.reward_cfg = reward_config or RewardConfig()
        self.gamma = self.reward_cfg.gamma
        self._last_reward_components = {}
        self._los_active_set = set()

    def reset(self, seed=None, options=None):
        self._last_action_arr = np.zeros(2)
        self._action_before_this_step = np.zeros(2)
        self._los_active_set = set()
        obs, info = super().reset(seed=seed, options=options)
        self._reward_prev_goal_distance = self._get_goal_distance()
        self._prev_safety_potential = self._compute_unified_safety_potential()
        self._last_reward_components = {}
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["reward_components"] = self._last_reward_components
        ac_idx = bs.traf.id2idx(self.agent)
        info["ownship_speed_ms"] = float(bs.traf.tas[ac_idx])
        info["ownship_heading_deg"] = float(bs.traf.hdg[ac_idx])
        info["goal_distance_nm"] = float(self._get_goal_distance() / NM2M)
        return obs, reward, terminated, truncated, info

    def normalized_speed_to_target_mps(self, action) -> float:
        """Map a normalized speed action to the exact bounded CAS target."""
        sanitized = float(np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0))
        clipped = float(np.clip(sanitized, -1.0, 1.0))
        return float(self.ac_spd) + clipped * self.delta_v_max

    def _get_action(self, ac_id, action):
        raw = np.nan_to_num(np.asarray(action, dtype=float), nan=0.0, posinf=1.0, neginf=-1.0)
        a_heading = float(np.clip(raw[0], -1.0, 1.0))
        a_speed   = float(np.clip(raw[1], -1.0, 1.0))

        self._action_before_this_step = self._last_action_arr.copy()
        self._last_action_arr = np.array([a_heading, a_speed], dtype=float)

        self._prev_heading_action = a_heading
        self._prev_speed_action = a_speed

        ac_idx = bs.traf.id2idx(ac_id)
        if getattr(self, "residual_heading_deg", None) is None:
            # upstream mapping: relative to own heading, so a_heading = 0 means
            # "hold whatever you are doing" and nothing anchors to the goal
            new_hdg = (bs.traf.hdg[ac_idx] + a_heading * self.d_heading) % 360.0
        else:
            # RESIDUAL mapping: relative to the GOAL BEARING, re-aimed every
            # decision, so a_heading = 0 means "fly direct" and the policy only
            # learns the deviation needed to miss something.
            #
            # Measured justification: the direct start->goal line stays inside
            # the sector in 1000/1000 official seed-42 scenarios, and flying it
            # scores 100% goal, 785 s mean flight time (the physical floor) and
            # exactly ZERO sector exits -- containment and efficiency are free
            # to anything that does not wander. The shipped policy instead
            # spends 12.5% of its steps pointed more than 90 deg from its goal,
            # flies 56% above the floor and leaves the sector in 71 episodes.
            # Under this mapping that drift is not expressible.
            #
            # The action mapping is explicitly the participant's to choose:
            # docs/competition/COMPETITION.md, "Action mapping & rate".
            qdr, _ = kwikqdrdist(bs.traf.lat[ac_idx], bs.traf.lon[ac_idx],
                                 self.goal_lat, self.goal_lon)
            new_hdg = (qdr + a_heading * float(self.residual_heading_deg)) % 360.0
        bs.stack.stack(f"HDG {ac_id} {new_hdg}")

        v_target_ms = self.normalized_speed_to_target_mps(a_speed)
        v_target_kt = v_target_ms * self.MpS2Kt
        bs.stack.stack(f"SPD {ac_id} {v_target_kt}")

    def _get_goal_distance(self):
        ac_idx = bs.traf.id2idx(self.agent)
        center = np.array(self.scenario.center)
        own_n, own_e = self._ll_to_m(center, bs.traf.lat[ac_idx], bs.traf.lon[ac_idx])
        goal_n, goal_e = self._ll_to_m(center, self.goal_lat, self.goal_lon)
        _, dist_m = cf.bearing_distance(own_n, own_e, goal_n, goal_e)
        return dist_m

    def _compute_traffic_potential(self):
        ac_idx = bs.traf.id2idx(self.agent)
        center = np.array(self.scenario.center)
        own_n, own_e = self._ll_to_m(center, bs.traf.lat[ac_idx], bs.traf.lon[ac_idx])
        own_hdg = float(bs.traf.hdg[ac_idx])
        own_spd = float(bs.traf.tas[ac_idx])

        pair_risks = []
        for int_id in self.intruder_ids:
            j = bs.traf.id2idx(int_id)
            if j < 0:
                continue
            o_n, o_e = self._ll_to_m(center, bs.traf.lat[j], bs.traf.lon[j])
            state = cf.relative_state_body_frame(
                own_n, own_e, own_hdg, own_spd,
                o_n, o_e, float(bs.traf.hdg[j]), float(bs.traf.tas[j]),
            )
            tcpa, dcpa = cpa_mod.compute_tcpa_dcpa(
                state["x"], state["y"], state["vx"], state["vy"], horizon_s=HORIZON_S)
            closing = -(state["x"] * state["vx"] + state["y"] * state["vy"]) / max(state["range"], 1e-9)
            approaching = 1.0 if (state["range"] < self.reward_cfg.traffic_warning_nm * NM2M or closing > 0) else 0.0

            dcpa_nm = dcpa / NM2M
            tcpa_s = max(0.0, tcpa)

            risk_dist = 1.0 / (1.0 + np.exp(-(self.reward_cfg.traffic_warning_nm - dcpa_nm) / self.reward_cfg.sigma_distance_nm))
            risk_time = 1.0 / (1.0 + np.exp(-(self.reward_cfg.traffic_lookahead_s - tcpa_s) / self.reward_cfg.sigma_time_s))
            risk_pair = risk_dist * risk_time * approaching
            pair_risks.append(float(risk_pair))

        risk_total = 1.0 - float(np.prod([1.0 - r for r in pair_risks])) if pair_risks else 0.0
        return -self.reward_cfg.w_traffic_pred * risk_total

    def _compute_obstacle_potential(self):
        ac_idx = bs.traf.id2idx(self.agent)
        center = np.array(self.scenario.center)
        own_n, own_e = self._ll_to_m(center, bs.traf.lat[ac_idx], bs.traf.lon[ac_idx])
        own_hdg = float(bs.traf.hdg[ac_idx])
        own_spd = float(bs.traf.tas[ac_idx])
        v_n, v_e = cf.heading_to_ne_velocity(own_hdg, own_spd)

        obstacle_risk = 0.0
        for obstacle in self.scenario.obstacles:
            verts_m = [self._ll_to_m(center, lat, lon) for lat, lon in obstacle.vertices]
            pred_clearance_nm = og.predicted_closest_approach(
                verts_m, (own_n, own_e), (v_n, v_e),
                horizon_s=OBSTACLE_SECTOR_HORIZON_S, dt=OBSTACLE_SECTOR_DT) / NM2M
            # Centered at 3.0 NM warning boundary
            risk = 1.0 / (1.0 + np.exp(-(self.reward_cfg.obstacle_warning_nm - pred_clearance_nm) / self.reward_cfg.sigma_obstacle_nm))
            obstacle_risk = max(obstacle_risk, float(risk))

        return -self.reward_cfg.w_obs_pred * obstacle_risk

    def _compute_sector_potential(self):
        ac_idx = bs.traf.id2idx(self.agent)
        center = np.array(self.scenario.center)
        own_n, own_e = self._ll_to_m(center, bs.traf.lat[ac_idx], bs.traf.lon[ac_idx])
        own_hdg = float(bs.traf.hdg[ac_idx])
        own_spd = float(bs.traf.tas[ac_idx])
        v_n, v_e = cf.heading_to_ne_velocity(own_hdg, own_spd)

        sector_verts_m = [self._ll_to_m(center, lat, lon) for lat, lon in self.scenario.sector]
        pred_exit_nm = sg.predicted_sector_exit(
            sector_verts_m, (own_n, own_e), (v_n, v_e),
            horizon_s=OBSTACLE_SECTOR_HORIZON_S, dt=OBSTACLE_SECTOR_DT) / NM2M
        # Centered at 5.0 NM warning boundary
        sector_risk = 1.0 / (1.0 + np.exp(-(self.reward_cfg.sector_warning_nm - pred_exit_nm) / self.reward_cfg.sigma_sector_nm))
        return -self.reward_cfg.w_sec_pred * sector_risk

    def _compute_unified_safety_potential(self):
        r_traffic = self._compute_traffic_potential()
        r_obs = self._compute_obstacle_potential()
        r_sec = self._compute_sector_potential()
        return r_traffic + r_obs + r_sec

    def _get_reward(self, ac_id):
        m = self.metrics[ac_id]
        base = self._reward_baseline

        reached = bool(m["waypoint_reached"] - base["waypoint_reached"])
        truncated_now = bool(m["flight_time"] >= self.episode_time_limit)
        terminal_now = reached or truncated_now

        # 1. Mission Rewards
        r_goal = self.reward_cfg.goal_reward if reached else 0.0
        r_terminal = self.reward_cfg.timeout_penalty if (truncated_now and not reached) else 0.0

        curr_goal_dist = self._get_goal_distance()
        delta_goal_nm = (self._reward_prev_goal_distance - curr_goal_dist) / NM2M
        self._reward_prev_goal_distance = curr_goal_dist
        r_progress = self.reward_cfg.progress_weight * delta_goal_nm

        dt_sim = max(self.action_frequency * self.sim_dt, 1e-9)
        r_time = self.reward_cfg.time_cost_per_s * dt_sim

        # 2. Unified Safety Potential PBRS
        curr_safety_potential = 0.0 if terminal_now else self._compute_unified_safety_potential()
        r_safety_predictive = self.gamma * curr_safety_potential - self._prev_safety_potential
        self._prev_safety_potential = curr_safety_potential

        # 3. Traffic Failures (LoS Event + LoS Severity from Official Metric Deltas)
        ac_idx = bs.traf.id2idx(ac_id)
        center = np.array(self.scenario.center)
        own_n, own_e = self._ll_to_m(center, bs.traf.lat[ac_idx], bs.traf.lon[ac_idx])

        # Heading alignment bonus (gently nudge agent to face goal each step)
        if self.reward_cfg.heading_alignment_weight > 0.0:
            qdr, _ = kwikqdrdist(
                bs.traf.lat[ac_idx], bs.traf.lon[ac_idx],
                self.goal_lat, self.goal_lon
            )
            heading_err_rad = abs(np.deg2rad(
                bound_angle_positive_negative_180(bs.traf.hdg[ac_idx] - qdr)
            ))
            heading_alignment = float(1.0 - (2.0 * heading_err_rad / np.pi))
            r_heading = self.reward_cfg.heading_alignment_weight * heading_alignment
        else:
            r_heading = 0.0

        d_intrusion_events = m["intrusion_events"] - base["intrusion_events"]
        d_intrusion_time = m["intrusion_time"] - base["intrusion_time"]

        r_los_event = self.reward_cfg.r_los_entry * float(d_intrusion_events)

        max_los_depth = 0.0
        for int_id in self.intruder_ids:
            j = bs.traf.id2idx(int_id)
            if j < 0:
                continue
            o_n, o_e = self._ll_to_m(center, bs.traf.lat[j], bs.traf.lon[j])
            _, d_m = cf.bearing_distance(own_n, own_e, o_n, o_e)
            d_nm = d_m / NM2M
            if d_nm < self.reward_cfg.official_los_nm:
                depth = (self.reward_cfg.official_los_nm - d_nm) / self.reward_cfg.official_los_nm
                max_los_depth = max(max_los_depth, depth)

        # Strictly negative penalty
        r_los_severity = -self.reward_cfg.w_los_severity * d_intrusion_time * (1.0 + 1.5 * max_los_depth)

        # 4. Obstacle Failures (Obstacle Entry Event + Obstacle Severity from Official Metric Deltas)
        d_obs_events = m["restricted_area_events"] - base["restricted_area_events"]
        d_obs_time = m["time_in_restricted_area"] - base["time_in_restricted_area"]
        r_obstacle_event = self.reward_cfg.r_obstacle_entry * float(d_obs_events)

        max_pen_depth = 0.0
        for obstacle in self.scenario.obstacles:
            verts_m = [self._ll_to_m(center, lat, lon) for lat, lon in obstacle.vertices]
            signed_clearance_nm = og.polygon_clearance(verts_m, (own_n, own_e)) / NM2M
            if signed_clearance_nm < 0.0:
                max_pen_depth = max(max_pen_depth, -signed_clearance_nm)

        # Strictly negative penalty
        r_obstacle_severity = -self.reward_cfg.w_obstacle_severity * d_obs_time * (1.0 + 1.5 * max_pen_depth)

        # 5. Sector Failures (Sector Exit Event + Sector Severity from Official Metric Deltas)
        d_sec_events = m["sector_exit_events"] - base["sector_exit_events"]
        d_sec_time = m["time_outside_sector"] - base["time_outside_sector"]
        r_sector_event = self.reward_cfg.r_sector_exit * float(d_sec_events)

        # Strictly negative penalty
        r_sector_severity = -self.reward_cfg.w_sector_severity * d_sec_time

        # ---- action damping -------------------------------------------------
        # A reversal is the pathology, not movement as such: a turn held for
        # three steps buys 2 km of displacement, the same three steps
        # alternating buy nothing. So the sign flip is penalised separately
        # from the magnitude of the change, and only the heading channel
        # reverses meaningfully -- speed has no equivalent failure mode.
        cfg = self.reward_cfg
        r_action_change = 0.0
        r_heading_reversal = 0.0
        if cfg.w_action_change > 0.0 or cfg.w_heading_reversal > 0.0:
            prev = self._action_before_this_step
            now = self._last_action_arr
            if cfg.w_action_change > 0.0:
                r_action_change = -cfg.w_action_change * float(
                    np.abs(now - prev).sum())
            if cfg.w_heading_reversal > 0.0 and prev[0] * now[0] < 0.0:
                # scaled by how committed both turns were, so crossing zero
                # between two near-straight commands costs almost nothing
                r_heading_reversal = -cfg.w_heading_reversal * float(
                    min(abs(prev[0]), abs(now[0])))

        components = {
            "goal": r_goal,
            "terminal": r_terminal,
            "progress": r_progress,
            "heading_alignment": r_heading,
            "action_change": r_action_change,
            "heading_reversal": r_heading_reversal,
            "time": r_time,
            "safety_predictive": r_safety_predictive,
            "los_event": r_los_event,
            "los_severity": r_los_severity,
            "obstacle_event": r_obstacle_event,
            "obstacle_severity": r_obstacle_severity,
            "sector_event": r_sector_event,
            "sector_severity": r_sector_severity,
        }
        self._last_reward_components = components

        total_reward = sum(components.values())
        return total_reward
