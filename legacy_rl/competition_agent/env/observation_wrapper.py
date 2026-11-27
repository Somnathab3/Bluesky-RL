"""A1+A2+A3-SA combined: physics-informed structured observation for
CompetitionEnv-v0. Replaces the official flat Dict with explicit entity
groups (ownship/goal, traffic, obstacle, sector) built from the Phase 2
physics feature layer (competition_agent/features/). Action and reward are
untouched here -- see reward_wrapper.py for A4-SA.

Legal under the competition's design surface (COMPETITION.md: "Change [the
observation] however you like ... or design your own from scratch ...
Horizontal information only"). Does not touch `_update_metrics`/`_get_info`
or any scoring path -- verified by tests/test_metric_integrity.py.

Units: physics runs in metres / m*s^-1 internally (BlueSky's own native
speed unit). Normalisation constants are ported from the official
observation classes (core/observations.py) so magnitudes stay comparable.
"""

import numpy as np
import bluesky as bs
from gymnasium import spaces

import bluesky_gym.envs.common.functions as fn
from bluesky_gym.envs.competition_env import CompetitionEnv

from competition_agent.features import coordinate_frames as cf
"""A1+A2+A3-SA combined: physics-informed structured observation for
CompetitionEnv-v0. Replaces the official flat Dict with explicit entity
groups (ownship/goal, traffic, obstacle, sector) built from the Phase 2
physics feature layer (competition_agent/features/). Action and reward are
untouched here -- see reward_wrapper.py for A4-SA.

Legal under the competition's design surface (COMPETITION.md: "Change [the
observation] however you like ... or design your own from scratch ...
Horizontal information only"). Does not touch `_update_metrics`/`_get_info`
or any scoring path -- verified by tests/test_metric_integrity.py.

Units: physics runs in metres / m*s^-1 internally (BlueSky's own native
speed unit). Normalisation constants are ported from the official
observation classes (core/observations.py) so magnitudes stay comparable.
"""

import numpy as np
import bluesky as bs
from gymnasium import spaces

import bluesky_gym.envs.common.functions as fn
from bluesky_gym.envs.competition_env import CompetitionEnv

from competition_agent.features import coordinate_frames as cf
from competition_agent.features import entity_builder as eb

NM2M = 1852.0
PROTECTED_RADIUS_M = 5.0 * NM2M   # official 5 NM intrusion threshold
HORIZON_S = 300.0

MAX_INTRUDERS = 5   # Top 5 most safety-critical intruders in observation space
MAX_OBSTACLES = 5
N_SECTOR_POINTS = 12

DIST_NORM = 170_000.0                          # m, matches official 170 km normalisation (goal distance only)
SPD_NORM = 150.0                                # m/s
RADIUS_NORM = float(np.sqrt(1000.0 / np.pi)) * NM2M   # matches official obstacle radius norm

# Safety-relevant scales (2026-08-10 review): the official POS_NORM=1,000,000m
# is fine for a generic stock observation but far too coarse for a
# physics-informed safety network -- the actual decision boundary (5 NM =
# 9260m) and a dangerous-vs-safe DCPA range (4-8 NM) both collapse to tiny
# numbers next to +-1-scale cos/sin features under that norm, and LayerNorm
# inside the entity encoder (applied AFTER the first linear layer) does not
# fix an input-scale problem at the input itself.
RANGE_NORM_M = 100_000.0            # 100 km -- traffic/obstacle/sector-point x/y/range
DCPA_NORM_M = 10.0 * NM2M           # 10 NM -- 5 NM danger sits at 0.5, not 0.009
CLEARANCE_NORM_M = 20.0 * NM2M      # 20 NM -- obstacle boundary/predicted clearance
SECTOR_CLEARANCE_NORM_M = 30.0 * NM2M   # 30 NM -- sector signed/nearest-edge clearance
NORM_CLIP = 3.0                     # clip extreme values rather than let them dominate


class PhysicsObservationEnv(CompetitionEnv):
    """CompetitionEnv-v0 with the A1-A3-SA physics-informed observation."""

    def __init__(self, max_intruders=MAX_INTRUDERS, residual_heading_deg=None,
                 **kwargs):
        self.max_intruders = max_intruders
        #: Residual heading mapping; None keeps the upstream relative
        #: mapping. Consumed by MarginRewardEnv._get_action, which owns the
        #: heading command for this stack.
        self.residual_heading_deg = residual_heading_deg
        super().__init__(**kwargs)
        self.observation_space = self._build_observation_space()


    def _build_observation_space(self):
        inf = np.inf
        traffic_shape = (self.max_intruders,)
        obstacle_shape = (MAX_OBSTACLES,)
        sector_shape = (N_SECTOR_POINTS,)
        return spaces.Dict({
            "goal_distance": spaces.Box(-inf, inf, shape=(1,), dtype=np.float32),
            "goal_cos_bearing": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
            "goal_sin_bearing": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
            "airspeed": spaces.Box(-inf, inf, shape=(1,), dtype=np.float32),
            "prev_heading_action": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
            "prev_speed_action": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
            "progress_rate": spaces.Box(-inf, inf, shape=(1,), dtype=np.float32),
            "sector_signed_clearance": spaces.Box(-inf, inf, shape=(1,), dtype=np.float32),
            "time_fraction_remaining": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),

            "traffic_total_count": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "traffic_warning_count": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "traffic_min_dcpa": spaces.Box(0.0, NORM_CLIP, shape=(1,), dtype=np.float32),
            "traffic_min_time_to_pz": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),

            "traffic_x": spaces.Box(-inf, inf, shape=traffic_shape, dtype=np.float32),
            "traffic_y": spaces.Box(-inf, inf, shape=traffic_shape, dtype=np.float32),
            "traffic_vx": spaces.Box(-inf, inf, shape=traffic_shape, dtype=np.float32),
            "traffic_vy": spaces.Box(-inf, inf, shape=traffic_shape, dtype=np.float32),
            "traffic_range": spaces.Box(-inf, inf, shape=traffic_shape, dtype=np.float32),
            "traffic_closing_speed": spaces.Box(-inf, inf, shape=traffic_shape, dtype=np.float32),
            "traffic_cos_track": spaces.Box(-1.0, 1.0, shape=traffic_shape, dtype=np.float32),
            "traffic_sin_track": spaces.Box(-1.0, 1.0, shape=traffic_shape, dtype=np.float32),
            "traffic_tcpa": spaces.Box(-inf, inf, shape=traffic_shape, dtype=np.float32),
            "traffic_dcpa": spaces.Box(-inf, inf, shape=traffic_shape, dtype=np.float32),
            "traffic_time_to_pz_entry": spaces.Box(-inf, inf, shape=traffic_shape, dtype=np.float32),
            "traffic_cone_margin": spaces.Box(-inf, inf, shape=traffic_shape, dtype=np.float32),
            "traffic_mask": spaces.Box(0.0, 1.0, shape=traffic_shape, dtype=np.float32),

            "obstacle_x": spaces.Box(-inf, inf, shape=obstacle_shape, dtype=np.float32),
            "obstacle_y": spaces.Box(-inf, inf, shape=obstacle_shape, dtype=np.float32),
            "obstacle_range": spaces.Box(-inf, inf, shape=obstacle_shape, dtype=np.float32),
            "obstacle_radius": spaces.Box(0.0, inf, shape=obstacle_shape, dtype=np.float32),
            "obstacle_boundary_clearance": spaces.Box(-inf, inf, shape=obstacle_shape, dtype=np.float32),
            "obstacle_cos_bearing": spaces.Box(-1.0, 1.0, shape=obstacle_shape, dtype=np.float32),
            "obstacle_sin_bearing": spaces.Box(-1.0, 1.0, shape=obstacle_shape, dtype=np.float32),
            "obstacle_predicted_clearance": spaces.Box(-inf, inf, shape=obstacle_shape, dtype=np.float32),
            "obstacle_mask": spaces.Box(0.0, 1.0, shape=obstacle_shape, dtype=np.float32),

            "sector_x": spaces.Box(-inf, inf, shape=sector_shape, dtype=np.float32),
            "sector_y": spaces.Box(-inf, inf, shape=sector_shape, dtype=np.float32),
            "sector_cos_bearing": spaces.Box(-1.0, 1.0, shape=sector_shape, dtype=np.float32),
            "sector_sin_bearing": spaces.Box(-1.0, 1.0, shape=sector_shape, dtype=np.float32),
            "sector_inside": spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "sector_nearest_edge_distance": spaces.Box(-inf, inf, shape=(1,), dtype=np.float32),
            "sector_nearest_edge_cos_bearing": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
            "sector_nearest_edge_sin_bearing": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
            "sector_predicted_exit_clearance": spaces.Box(-inf, inf, shape=(1,), dtype=np.float32),
        })

    def reset(self, seed=None, options=None):
        self._prev_heading_action = 0.0
        self._prev_speed_action = 0.0
        self._obs_prev_goal_distance = None
        return super().reset(seed=seed, options=options)

    def _get_action(self, ac_id, action):
        # record only -- the actual command is still the official mapping,
        # unchanged; verified by tests/test_metric_integrity.py.
        self._prev_heading_action = float(action[0])
        self._prev_speed_action = float(action[1])
        super()._get_action(ac_id, action)

    def _ll_to_m(self, center, lat, lon):
        north_nm, east_nm = fn.latlong_to_nm(center, np.array([lat, lon]))
        return north_nm * NM2M, east_nm * NM2M

    def _get_obs(self, ac_id):
        ac_idx = bs.traf.id2idx(ac_id)
        center = np.array(self.scenario.center)

        own_north, own_east = self._ll_to_m(center, bs.traf.lat[ac_idx], bs.traf.lon[ac_idx])
        own_hdg = float(bs.traf.hdg[ac_idx])
        own_spd = float(bs.traf.tas[ac_idx])
        v_north, v_east = cf.heading_to_ne_velocity(own_hdg, own_spd)

        goal_north, goal_east = self._ll_to_m(center, self.goal_lat, self.goal_lon)
        goal_bearing_deg, goal_dist_m = cf.bearing_distance(own_north, own_east, goal_north, goal_east)
        goal_rel_bearing_rad = np.deg2rad(goal_bearing_deg - own_hdg)

        dt = max(self.action_frequency * self.sim_dt, 1e-9)
        if self._obs_prev_goal_distance is None:
            progress_rate = 0.0
        else:
            progress_rate = (self._obs_prev_goal_distance - goal_dist_m) / dt
        self._obs_prev_goal_distance = goal_dist_m

        other_norths, other_easts, other_hdgs, other_spds = [], [], [], []
        for int_id in self.intruder_ids:
            j = bs.traf.id2idx(int_id)
            if j < 0:
                continue
            o_n, o_e = self._ll_to_m(center, bs.traf.lat[j], bs.traf.lon[j])
            other_norths.append(o_n)
            other_easts.append(o_e)
            other_hdgs.append(float(bs.traf.hdg[j]))
            other_spds.append(float(bs.traf.tas[j]))

        rcfg = getattr(self, "reward_cfg", None)
        w_nm = float(rcfg.traffic_warning_nm) if rcfg else 6.5
        sig_d = float(rcfg.sigma_distance_nm) if rcfg else 0.75
        look_s = float(rcfg.traffic_lookahead_s) if rcfg else 150.0
        sig_t = float(rcfg.sigma_time_s) if rcfg else 25.0

        traffic = eb.build_traffic_entities(
            own_north, own_east, own_hdg, own_spd,
            other_norths, other_easts, other_hdgs, other_spds,
            max_n=self.max_intruders, protected_radius=PROTECTED_RADIUS_M, horizon_s=HORIZON_S,
            warning_radius_nm=w_nm, sigma_distance_nm=sig_d,
            traffic_lookahead_s=look_s, sigma_time_s=sig_t,
        )

        obstacles = eb.build_obstacle_entities(
            own_north, own_east, own_hdg, (v_north, v_east),
            [[self._ll_to_m(center, lat, lon) for lat, lon in o.vertices] for o in self.scenario.obstacles],
            max_n=MAX_OBSTACLES, horizon_s=HORIZON_S,
        )

        sector_verts = [self._ll_to_m(center, lat, lon) for lat, lon in self.scenario.sector]
        sector = eb.build_sector_entities(
            own_north, own_east, own_hdg, (v_north, v_east),
            sector_verts, n_points=N_SECTOR_POINTS, horizon_s=HORIZON_S,
        )

        time_fraction_remaining = 1.0 - min(
            self.metrics[ac_id]["flight_time"] / self.episode_time_limit, 1.0)

        f32 = np.float32
        g_sum = traffic["global_summary"]

        return {
            "goal_distance": np.array([goal_dist_m / DIST_NORM], dtype=f32),
            "goal_cos_bearing": np.array([np.cos(goal_rel_bearing_rad)], dtype=f32),
            "goal_sin_bearing": np.array([np.sin(goal_rel_bearing_rad)], dtype=f32),
            "airspeed": np.array([(own_spd - self.ac_spd) / 20.0], dtype=f32),
            "prev_heading_action": np.array([self._prev_heading_action], dtype=f32),
            "prev_speed_action": np.array([self._prev_speed_action], dtype=f32),
            "progress_rate": np.array([progress_rate / SPD_NORM], dtype=f32),
            "sector_signed_clearance": np.array(
                [np.clip(sector["signed_clearance"][0] / SECTOR_CLEARANCE_NORM_M, -NORM_CLIP, NORM_CLIP)], dtype=f32),
            "time_fraction_remaining": np.array([time_fraction_remaining], dtype=f32),

            "traffic_total_count": np.array([g_sum["total_count"] / 15.0], dtype=f32),
            "traffic_warning_count": np.array([g_sum["warning_count"] / 15.0], dtype=f32),
            "traffic_min_dcpa": np.array([np.clip(g_sum["min_dcpa"] / DCPA_NORM_M, 0.0, NORM_CLIP)], dtype=f32),
            "traffic_min_time_to_pz": np.array([g_sum["min_time_to_pz"] / HORIZON_S], dtype=f32),

            "traffic_x": np.clip(traffic["x"] / RANGE_NORM_M, -NORM_CLIP, NORM_CLIP).astype(f32),
            "traffic_y": np.clip(traffic["y"] / RANGE_NORM_M, -NORM_CLIP, NORM_CLIP).astype(f32),
            "traffic_vx": (traffic["vx"] / SPD_NORM).astype(f32),
            "traffic_vy": (traffic["vy"] / SPD_NORM).astype(f32),
            "traffic_range": np.clip(traffic["range"] / RANGE_NORM_M, 0.0, NORM_CLIP).astype(f32),
            "traffic_closing_speed": (traffic["closing_speed"] / SPD_NORM).astype(f32),
            "traffic_cos_track": traffic["cos_track"].astype(f32),
            "traffic_sin_track": traffic["sin_track"].astype(f32),
            "traffic_tcpa": (traffic["tcpa"] / HORIZON_S).astype(f32),
            "traffic_dcpa": np.clip(traffic["dcpa"] / DCPA_NORM_M, 0.0, NORM_CLIP).astype(f32),
            "traffic_time_to_pz_entry": (traffic["time_to_pz_entry"] / HORIZON_S).astype(f32),
            "traffic_cone_margin": (traffic["cone_margin"] / np.pi).astype(f32),
            "traffic_mask": traffic["mask"].astype(f32),

            "obstacle_x": np.clip(obstacles["x"] / RANGE_NORM_M, -NORM_CLIP, NORM_CLIP).astype(f32),
            "obstacle_y": np.clip(obstacles["y"] / RANGE_NORM_M, -NORM_CLIP, NORM_CLIP).astype(f32),
            "obstacle_range": np.clip(obstacles["range"] / RANGE_NORM_M, 0.0, NORM_CLIP).astype(f32),
            "obstacle_radius": (obstacles["radius"] / RADIUS_NORM).astype(f32),
            "obstacle_boundary_clearance": np.clip(
                obstacles["boundary_clearance"] / CLEARANCE_NORM_M, -NORM_CLIP, NORM_CLIP).astype(f32),
            "obstacle_cos_bearing": obstacles["cos_bearing"].astype(f32),
            "obstacle_sin_bearing": obstacles["sin_bearing"].astype(f32),
            "obstacle_predicted_clearance": np.clip(
                obstacles["predicted_clearance"] / CLEARANCE_NORM_M, -NORM_CLIP, NORM_CLIP).astype(f32),
            "obstacle_mask": obstacles["mask"].astype(f32),

            "sector_x": np.clip(sector["x"] / RANGE_NORM_M, -NORM_CLIP, NORM_CLIP).astype(f32),
            "sector_y": np.clip(sector["y"] / RANGE_NORM_M, -NORM_CLIP, NORM_CLIP).astype(f32),
            "sector_cos_bearing": sector["cos_bearing"].astype(f32),
            "sector_sin_bearing": sector["sin_bearing"].astype(f32),
            "sector_inside": sector["inside_sector"].astype(f32),
            "sector_nearest_edge_distance": np.clip(
                sector["nearest_edge_distance"] / SECTOR_CLEARANCE_NORM_M, 0.0, NORM_CLIP).astype(f32),
            "sector_nearest_edge_cos_bearing": sector["nearest_edge_cos_bearing"].astype(f32),
            "sector_nearest_edge_sin_bearing": sector["nearest_edge_sin_bearing"].astype(f32),
            "sector_predicted_exit_clearance": np.clip(
                sector["predicted_exit_clearance"] / SECTOR_CLEARANCE_NORM_M, -NORM_CLIP, NORM_CLIP).astype(f32),
        }
