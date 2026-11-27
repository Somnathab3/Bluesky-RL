"""Held-out deterministic evaluation engine and safety-margin telemetry calculation."""

from typing import Dict, Any, List
import numpy as np
import bluesky as bs

from competition_agent.env.observation_wrapper import NM2M
from competition_agent.features import coordinate_frames as cf
from competition_agent.features import cpa as cpa_mod
from competition_agent.features import obstacle_geometry as og
from competition_agent.features import sector_geometry as sg


def evaluate_curriculum_deterministic(env, model, n_episodes: int = 50, seed_start: int = 1000) -> Dict[str, Any]:
    """Runs deterministic evaluation over n_episodes using fixed RNG stream starting at seed_start.
    Returns official metrics + deep safety-margin metrics.
    """
    completion_list = []
    flight_time_list = []
    restricted_events_list = []
    restricted_time_list = []
    sector_events_list = []
    sector_time_list = []
    intrusion_events_list = []
    intrusion_time_list = []
    max_single_intrusion_list = []

    min_separations_nm = []
    time_under_5_0_list = []
    time_5_0_to_5_5_list = []
    time_5_5_to_6_0_list = []
    time_6_0_to_6_5_list = []

    min_dcpa_nm_list = []
    min_tcpa_s_list = []
    min_obs_clearance_nm_list = []
    min_sec_clearance_nm_list = []

    heading_actions = []
    speed_actions = []
    action_tv_list = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed_start if ep == 0 else None)
        terminated = truncated = False
        prev_action = np.zeros(2)
        ep_tv = 0.0

        ep_min_sep_m = float("inf")
        ep_time_under_5_0 = 0.0
        ep_time_5_0_to_5_5 = 0.0
        ep_time_5_5_to_6_0 = 0.0
        ep_time_6_0_to_6_5 = 0.0

        ep_min_dcpa_m = float("inf")
        ep_min_tcpa_s = float("inf")
        ep_min_obs_clearance_m = float("inf")
        ep_min_sec_clearance_m = float("inf")

        ep_max_single_intrusion = 0.0
        curr_intrusion_duration = 0.0

        dt = max(env.action_frequency * env.sim_dt, 1e-9)

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            act_arr = np.asarray(action, dtype=float)
            heading_actions.append(float(act_arr[0]))
            speed_actions.append(float(act_arr[1]))
            ep_tv += float(np.sum(np.abs(act_arr - prev_action)))
            prev_action = act_arr

            obs, reward, terminated, truncated, info = env.step(action)

            # Measure frame state
            ac_idx = bs.traf.id2idx(env.agent)
            center = np.array(env.scenario.center)
            own_n, own_e = env._ll_to_m(center, bs.traf.lat[ac_idx], bs.traf.lon[ac_idx])
            own_hdg = float(bs.traf.hdg[ac_idx])
            own_spd = float(bs.traf.tas[ac_idx])

            # Traffic separation
            sep_step_min = float("inf")
            for int_id in env.intruder_ids:
                j = bs.traf.id2idx(int_id)
                if j < 0:
                    continue
                o_n, o_e = env._ll_to_m(center, bs.traf.lat[j], bs.traf.lon[j])
                _, d_m = cf.bearing_distance(own_n, own_e, o_n, o_e)
                sep_step_min = min(sep_step_min, d_m)

                # CPA
                state = cf.relative_state_body_frame(
                    own_n, own_e, own_hdg, own_spd,
                    o_n, o_e, float(bs.traf.hdg[j]), float(bs.traf.tas[j]),
                )
                tcpa, dcpa = cpa_mod.compute_tcpa_dcpa(state["x"], state["y"], state["vx"], state["vy"])
                ep_min_dcpa_m = min(ep_min_dcpa_m, dcpa)
                if tcpa > 0:
                    ep_min_tcpa_s = min(ep_min_tcpa_s, tcpa)

            if sep_step_min < float("inf"):
                ep_min_sep_m = min(ep_min_sep_m, sep_step_min)
                sep_nm = sep_step_min / NM2M
                if sep_nm < 5.0:
                    ep_time_under_5_0 += dt
                    curr_intrusion_duration += dt
                    ep_max_single_intrusion = max(ep_max_single_intrusion, curr_intrusion_duration)
                else:
                    curr_intrusion_duration = 0.0

                if 5.0 <= sep_nm < 5.5:
                    ep_time_5_0_to_5_5 += dt
                elif 5.5 <= sep_nm < 6.0:
                    ep_time_5_5_to_6_0 += dt
                elif 6.0 <= sep_nm < 6.5:
                    ep_time_6_0_to_6_5 += dt

            # Obstacles
            for obstacle in env.scenario.obstacles:
                verts_m = [env._ll_to_m(center, lat, lon) for lat, lon in obstacle.vertices]
                c_m = og.polygon_clearance(verts_m, (own_n, own_e))
                ep_min_obs_clearance_m = min(ep_min_obs_clearance_m, c_m)

            # Sector
            sector_verts_m = [env._ll_to_m(center, lat, lon) for lat, lon in env.scenario.sector]
            signed_sec_c = sg.sector_clearance(sector_verts_m, (own_n, own_e))
            ep_min_sec_clearance_m = min(ep_min_sec_clearance_m, signed_sec_c)

        action_tv_list.append(ep_tv)

        # Record official metrics
        m = env.metrics[env.agent]
        completion_list.append(float(m["waypoint_reached"]))
        flight_time_list.append(float(m["flight_time"]))
        restricted_events_list.append(int(m["restricted_area_events"]))
        restricted_time_list.append(float(m["time_in_restricted_area"]))
        sector_events_list.append(int(m["sector_exit_events"]))
        sector_time_list.append(float(m["time_outside_sector"]))
        intrusion_events_list.append(int(m["intrusion_events"]))
        intrusion_time_list.append(float(m["intrusion_time"]))
        max_single_intrusion_list.append(ep_max_single_intrusion)

        # Safety margin metrics
        min_separations_nm.append(ep_min_sep_m / NM2M if ep_min_sep_m < float("inf") else 100.0)
        time_under_5_0_list.append(ep_time_under_5_0)
        time_5_0_to_5_5_list.append(ep_time_5_0_to_5_5)
        time_5_5_to_6_0_list.append(ep_time_5_5_to_6_0)
        time_6_0_to_6_5_list.append(ep_time_6_0_to_6_5)

        min_dcpa_nm_list.append(ep_min_dcpa_m / NM2M if ep_min_dcpa_m < float("inf") else 100.0)
        min_tcpa_s_list.append(ep_min_tcpa_s if ep_min_tcpa_s < float("inf") else 300.0)
        min_obs_clearance_nm_list.append(ep_min_obs_clearance_m / NM2M if ep_min_obs_clearance_m < float("inf") else 100.0)
        min_sec_clearance_nm_list.append(ep_min_sec_clearance_m / NM2M if ep_min_sec_clearance_m < float("inf") else 100.0)

    min_sep_arr = np.array(min_separations_nm)

    results = {
        "n_episodes": n_episodes,
        "completion_rate": float(np.mean(completion_list)),
        "mean_flight_time": float(np.mean(flight_time_list)),
        "restricted_area_events": int(np.sum(restricted_events_list)),
        "restricted_area_time": float(np.sum(restricted_time_list)),
        "sector_exit_events": int(np.sum(sector_events_list)),
        "sector_exit_time": float(np.sum(sector_time_list)),
        "intrusion_events": int(np.sum(intrusion_events_list)),
        "intrusion_time": float(np.sum(intrusion_time_list)),
        "mean_intrusion_time": float(np.mean(intrusion_time_list)),
        "max_single_intrusion_time": float(np.max(max_single_intrusion_list)),
        
        # Safety Margin Metrics
        "mean_min_separation_nm": float(np.mean(min_sep_arr)),
        "p05_min_separation_nm": float(np.percentile(min_sep_arr, 5)),
        "frac_episodes_under_5_0_nm": float(np.mean(min_sep_arr < 5.0)),
        "frac_episodes_under_5_5_nm": float(np.mean(min_sep_arr < 5.5)),
        "frac_episodes_under_6_0_nm": float(np.mean(min_sep_arr < 6.0)),
        "frac_episodes_under_6_5_nm": float(np.mean(min_sep_arr < 6.5)),
        
        "mean_time_under_5_0_s": float(np.mean(time_under_5_0_list)),
        "mean_time_5_0_to_5_5_s": float(np.mean(time_5_0_to_5_5_list)),
        "mean_time_5_5_to_6_0_s": float(np.mean(time_5_5_to_6_0_list)),
        "mean_time_6_0_to_6_5_s": float(np.mean(time_6_0_to_6_5_list)),
        
        "min_dcpa_nm": float(np.min(min_dcpa_nm_list)),
        "min_tcpa_s": float(np.min(min_tcpa_s_list)),
        "min_obstacle_clearance_nm": float(np.min(min_obs_clearance_nm_list)),
        "min_sector_clearance_nm": float(np.min(min_sec_clearance_nm_list)),
        
        "mean_heading_action": float(np.mean(heading_actions)),
        "mean_speed_action": float(np.mean(speed_actions)),
        "action_total_variation": float(np.mean(action_tv_list)),
    }
    return results
