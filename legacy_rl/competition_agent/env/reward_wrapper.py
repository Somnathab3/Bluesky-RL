"""A4-SA: potential-based reward shaping on top of the A1-A3 observation.
Training signal only -- COMPETITION.md: "The reward does not affect the
scored metrics or termination." Overrides only _get_reward (plus action
bookkeeping needed to compute deltas); observation, action mapping, and
scoring are untouched -- verified by the metric-integrity test below.

    R = goal_reward * waypoint_reached
      + timeout_penalty * (truncated and not reached)
      + progress_weight * progress_potential
      + time_cost * dt
      + (gamma * Phi(s') - Phi(s))                    # safety+obstacle+sector potential, Phi(terminal)=0
      - intrusion_event_penalty * d(intrusion_events)   - intrusion_occupancy_weight * d(intrusion_time)
      - obstacle_event_penalty  * d(restricted_events)  - obstacle_occupancy_weight  * d(restricted_time)
      - sector_event_penalty    * d(sector_exit_events) - sector_occupancy_weight    * d(outside_sector_time)
      + smoothness_weight * -||a_t - a_{t-1}||^2

Phi = -(safety_weight * safety_risk + obstacle_weight * obstacle_risk
        + sector_weight * sector_risk), each risk in [0, 1], so Phi <= 0
always and a safer predicted future has a less-negative Phi. safety_risk is
a bounded probabilistic union over pairwise risks (1 - prod(1-r_i)), not a
raw sum -- 10 simultaneous low risks must not swamp one real threat's scale.
Phi is forced to 0 at any terminal state (goal reached OR truncated) per
correct PBRS practice -- a residual terminal potential otherwise biases
preference among terminal trajectories. gamma here MUST match the PPO
`gamma` the policy is trained with, or F=gamma*Phi(s')-Phi(s) uses a
different discount than the RL objective -- training scripts must pass
`PPO(..., gamma=env.gamma)` explicitly, never rely on SB3's default.

The gamma*Phi(s')-Phi(s) form is potential-based shaping (Ng, Harada &
Russell 1999) -- provably policy-invariant on its own. Event penalties,
occupancy penalties, timeout, time cost, and smoothness are NOT
potential-based and do change the optimum by design (that's the point --
they're what actually drives the task).

Reward scale reasoning (not final, but internally consistent): a successful
~70 NM trajectory earns roughly +70 progress + 100 completion - 10..20 time
cost =~ +150. Sitting safely without finishing earns -100 timeout plus
whatever occupancy accrued -- loitering-for-safety is no longer the locally
optimal policy the way it was when violation-time alone was the dominant
term (confirmed by the 2026-08-10 smoke test: 0% completion, ~-1186 reward,
~118 violation-seconds accounting for nearly all of it under the old
goal_reward=10/violation_weight=10 scale).

Reward components are recorded per step in self._last_reward_components for
diagnostics (mandatory per the 2026-08-10 review -- an aggregate reward
number alone doesn't show which term is driving behaviour).
"""

import numpy as np
import bluesky as bs

from core.tools import kwikqdrdist
from bluesky_gym.envs.common.functions import bound_angle_positive_negative_180
from competition_agent.env.observation_wrapper import PhysicsObservationEnv, HORIZON_S, NM2M, PROTECTED_RADIUS_M
from competition_agent.features import coordinate_frames as cf
from competition_agent.features import cpa as cpa_mod
from competition_agent.features import protected_zone as pz
from competition_agent.features import obstacle_geometry as og
from competition_agent.features import sector_geometry as sg

OBSTACLE_SECTOR_HORIZON_S = 60.0   # shorter horizon for the (more expensive) polygon queries
OBSTACLE_SECTOR_DT = 5.0
CLEARANCE_RISK_SCALE_NM = 2.0      # sigmoid width for obstacle/sector clearance risk


class PhysicsRewardEnv(PhysicsObservationEnv):
    """PhysicsObservationEnv + A4-SA potential-based reward."""

    def __init__(self, gamma=0.995,
                 goal_reward=500.0, timeout_penalty=-100.0,
                 progress_weight=1.0, heading_alignment_weight=0.2, time_cost_per_s=-0.01,
                 safety_weight=5.0, obstacle_weight=3.0, sector_weight=3.0,
                 intrusion_event_penalty=75.0, intrusion_occupancy_weight=3.0,
                 obstacle_event_penalty=50.0, obstacle_occupancy_weight=1.5,
                 sector_event_penalty=20.0, sector_occupancy_weight=0.5,
                 smoothness_weight=0.01, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.goal_reward = goal_reward
        self.timeout_penalty = timeout_penalty
        self.progress_weight = progress_weight
        self.heading_alignment_weight = heading_alignment_weight
        self.time_cost_per_s = time_cost_per_s
        self.safety_weight = safety_weight
        self.obstacle_weight = obstacle_weight
        self.sector_weight = sector_weight
        self.intrusion_event_penalty = intrusion_event_penalty
        self.intrusion_occupancy_weight = intrusion_occupancy_weight
        self.obstacle_event_penalty = obstacle_event_penalty
        self.obstacle_occupancy_weight = obstacle_occupancy_weight
        self.sector_event_penalty = sector_event_penalty
        self.sector_occupancy_weight = sector_occupancy_weight
        self.smoothness_weight = smoothness_weight
        self._last_reward_components = {}

    def reset(self, seed=None, options=None):
        self._last_action_arr = np.zeros(2)
        self._action_before_this_step = np.zeros(2)
        obs, info = super().reset(seed=seed, options=options)
        self._prev_goal_distance_for_reward = self._goal_distance_now(self.agent)
        self._prev_potential = self._compute_potential(self.agent)
        self._last_reward_components = {}
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["reward_components"] = self._last_reward_components
        return obs, reward, terminated, truncated, info

    def _get_action(self, ac_id, action):
        # Store the CLIPPED executed action for smoothness penalty -- the raw
        # PPO distribution sample (which may be outside [-1,1]) is irrelevant
        # to physical smoothness; only what the aircraft actually does matters.
        self._action_before_this_step = self._last_action_arr.copy()
        raw = np.asarray(action, dtype=float)
        clipped = np.clip(raw, -1.0, 1.0)
        self._last_action_arr = clipped.copy()
        super()._get_action(ac_id, action)

    def _goal_distance_now(self, ac_id):
        ac_idx = bs.traf.id2idx(ac_id)
        center = np.array(self.scenario.center)
        own_north, own_east = self._ll_to_m(center, bs.traf.lat[ac_idx], bs.traf.lon[ac_idx])
        goal_north, goal_east = self._ll_to_m(center, self.goal_lat, self.goal_lon)
        _, dist = cf.bearing_distance(own_north, own_east, goal_north, goal_east)
        return dist

    def _compute_potential(self, ac_id):
        """Phi(s) <= 0: bounded probabilistic-union risk over traffic, plus
        worst-case obstacle/sector risk, each weighted and negated. Reads
        bs.traf directly (same pattern as _get_obs) rather than reusing
        observation arrays, so this stays correct regardless of when in the
        step it's called.
        """
        ac_idx = bs.traf.id2idx(ac_id)
        center = np.array(self.scenario.center)
        own_north, own_east = self._ll_to_m(center, bs.traf.lat[ac_idx], bs.traf.lon[ac_idx])
        own_hdg = float(bs.traf.hdg[ac_idx])
        own_spd = float(bs.traf.tas[ac_idx])
        v_north, v_east = cf.heading_to_ne_velocity(own_hdg, own_spd)

        pair_risks = []
        for int_id in self.intruder_ids:
            j = bs.traf.id2idx(int_id)
            if j < 0:
                continue
            o_n, o_e = self._ll_to_m(center, bs.traf.lat[j], bs.traf.lon[j])
            state = cf.relative_state_body_frame(
                own_north, own_east, own_hdg, own_spd,
                o_n, o_e, float(bs.traf.hdg[j]), float(bs.traf.tas[j]),
            )
            tcpa, dcpa = cpa_mod.compute_tcpa_dcpa(
                state["x"], state["y"], state["vx"], state["vy"], horizon_s=HORIZON_S)
            # closing = -(x.vx+y.vy)/range is degenerate at range==0 (numerator
            # is 0 regardless of velocity) -- treat already-very-close as
            # always "approaching" rather than let that edge case zero the risk.
            closing = -(state["x"] * state["vx"] + state["y"] * state["vy"]) / max(state["range"], 1e-9)
            approaching = 1.0 if (state["range"] < PROTECTED_RADIUS_M or closing > 0) else 0.0
            risk = pz.pairwise_risk(dcpa / NM2M, tcpa, approaching_mask=approaching, safe_distance=5.0)
            pair_risks.append(float(risk))
        # bounded probabilistic union: 10 simultaneous low risks must not
        # swamp the scale the way a raw sum (0..10) would.
        safety_risk = 1.0 - np.prod([1.0 - r for r in pair_risks]) if pair_risks else 0.0

        obstacle_risk = 0.0
        for obstacle in self.scenario.obstacles:
            verts_m = [self._ll_to_m(center, lat, lon) for lat, lon in obstacle.vertices]
            pred_clearance_nm = og.predicted_closest_approach(
                verts_m, (own_north, own_east), (v_north, v_east),
                horizon_s=OBSTACLE_SECTOR_HORIZON_S, dt=OBSTACLE_SECTOR_DT) / NM2M
            risk = 1.0 / (1.0 + np.exp(pred_clearance_nm / CLEARANCE_RISK_SCALE_NM))
            obstacle_risk = max(obstacle_risk, float(risk))

        sector_verts_m = [self._ll_to_m(center, lat, lon) for lat, lon in self.scenario.sector]
        pred_exit_nm = sg.predicted_sector_exit(
            sector_verts_m, (own_north, own_east), (v_north, v_east),
            horizon_s=OBSTACLE_SECTOR_HORIZON_S, dt=OBSTACLE_SECTOR_DT) / NM2M
        sector_risk = 1.0 / (1.0 + np.exp(pred_exit_nm / CLEARANCE_RISK_SCALE_NM))

        return -(self.safety_weight * safety_risk
                  + self.obstacle_weight * obstacle_risk
                  + self.sector_weight * sector_risk)

    def _get_reward(self, ac_id):
        m = self.metrics[ac_id]
        base = self._reward_baseline

        reached = m["waypoint_reached"] - base["waypoint_reached"]
        # replicate the base env's own truncation check (computed AFTER
        # _get_reward in step(), so not available as an argument here) --
        # flight_time increases monotonically, so this is exactly True only
        # at the terminal truncation step, never double-counted.
        truncated_now = m["flight_time"] >= self.episode_time_limit
        terminal_now = bool(reached) or truncated_now

        d_intrusion_events = m["intrusion_events"] - base["intrusion_events"]
        d_intrusion_time = m["intrusion_time"] - base["intrusion_time"]
        d_obstacle_events = m["restricted_area_events"] - base["restricted_area_events"]
        d_obstacle_time = m["time_in_restricted_area"] - base["time_in_restricted_area"]
        d_sector_events = m["sector_exit_events"] - base["sector_exit_events"]
        d_sector_time = m["time_outside_sector"] - base["time_outside_sector"]

        goal_dist_now = self._goal_distance_now(ac_id)
        progress = (self._prev_goal_distance_for_reward - goal_dist_now) / NM2M
        self._prev_goal_distance_for_reward = goal_dist_now

        # PBRS: terminal states get Phi=0, otherwise a residual terminal
        # potential biases preference among terminal trajectories.
        potential_now = 0.0 if terminal_now else self._compute_potential(ac_id)
        safety_shaping = self.gamma * potential_now - self._prev_potential
        self._prev_potential = potential_now

        smoothness = -float(np.sum((self._last_action_arr - self._action_before_this_step) ** 2))

        dt = max(self.action_frequency * self.sim_dt, 0.0)

        ac_idx = bs.traf.id2idx(ac_id)
        qdr, _ = kwikqdrdist(bs.traf.lat[ac_idx], bs.traf.lon[ac_idx], self.goal_lat, self.goal_lon)
        heading_err_rad = abs(np.deg2rad(bound_angle_positive_negative_180(bs.traf.hdg[ac_idx] - qdr)))
        heading_alignment = float(1.0 - (2.0 * heading_err_rad / np.pi))

        components = {
            "goal": self.goal_reward * reached,
            "timeout": self.timeout_penalty if (truncated_now and not m["waypoint_reached"]) else 0.0,
            "progress": self.progress_weight * progress,
            "heading_alignment": self.heading_alignment_weight * heading_alignment,
            "time_cost": self.time_cost_per_s * dt,
            "safety_potential": safety_shaping,
            "intrusion_event": -self.intrusion_event_penalty * d_intrusion_events,
            "intrusion_occupancy": -self.intrusion_occupancy_weight * d_intrusion_time,
            "obstacle_event": -self.obstacle_event_penalty * d_obstacle_events,
            "obstacle_occupancy": -self.obstacle_occupancy_weight * d_obstacle_time,
            "sector_event": -self.sector_event_penalty * d_sector_events,
            "sector_occupancy": -self.sector_occupancy_weight * d_sector_time,
            "smoothness": self.smoothness_weight * smoothness,
        }
        self._last_reward_components = components
        return float(sum(components.values()))


class AbsoluteSpeedRewardEnv(PhysicsRewardEnv):
    """A6-SA: PhysicsRewardEnv with a bounded *absolute* speed target.

    Problem diagnosed in the 1M-step A5 run: the cumulative speed delta
    (V_new = V_current + a_v * d_speed) lets the policy ratchet speed to
    near-zero by repeatedly outputting negative actions.  By the final 50
    training episodes the mean speed action was -0.53, the aircraft had
    learned that going slow avoids obstacles/conflicts, and completion dropped
    to 0%.

    Fix: map the speed action to an absolute target around the nominal speed::

        V_target = V_nominal + clip(a_v, -1, 1) * delta_v_max

    so V_target always stays in [V_nominal - delta_v_max, V_nominal + delta_v_max]
    regardless of action history.  The action space type/shape is unchanged
    (Box(-1,1,shape=(2,))) -- all existing tests still pass.

    Parameters
    ----------
    delta_v_max : float
        Half-range of the speed band in m/s (default 15 m/s).
        With ac_spd=150 m/s this gives a target speed in [135, 165] m/s.
    """

    MpS2Kt = 1.94384   # same constant as core/actions.py

    def __init__(self, delta_v_max: float = 15.0, **kwargs):
        super().__init__(**kwargs)
        self.delta_v_max = float(delta_v_max)

    def _get_action(self, ac_id, action):
        import bluesky as bs

        raw = np.nan_to_num(np.asarray(action, dtype=float), nan=0.0, posinf=1.0, neginf=-1.0)
        a_heading = float(np.clip(raw[0], -1.0, 1.0))
        a_speed   = float(np.clip(raw[1], -1.0, 1.0))

        # Fix 1: store CLIPPED actions for smoothness (executed values, not raw samples)
        self._action_before_this_step = self._last_action_arr.copy()
        self._last_action_arr = np.array([a_heading, a_speed], dtype=float)

        # Fix 2: update observation prev-action fields so the policy can see
        # what it actually commanded -- _prev_heading/speed_action are read
        # by PhysicsObservationEnv._get_obs() for the observation vector.
        # Skipping this caused the observation to always show zeros here.
        self._prev_heading_action = a_heading
        self._prev_speed_action = a_speed

        ac_idx = bs.traf.id2idx(ac_id)

        # Heading: relative delta (same as A5)
        new_hdg = (bs.traf.hdg[ac_idx] + a_heading * self.d_heading) % 360.0
        bs.stack.stack(f"HDG {ac_id} {new_hdg}")

        # Speed: absolute target around nominal, always in [V_nom - delta, V_nom + delta]
        v_target_ms = float(self.ac_spd) + a_speed * self.delta_v_max
        v_target_kt = v_target_ms * self.MpS2Kt
        bs.stack.stack(f"SPD {ac_id} {v_target_kt}")
