"""Generic entity-tensor assembly: padding + explicit masking for
variable-count entity groups (traffic, obstacles, sector boundary points).

Environment-independent on purpose -- SA and MA both feed this module lists
of "other aircraft state" of different lengths (10 scripted intruders vs.
up to 9 learning peers), and it doesn't care which. It also doesn't care
which exact fields Phase 3's observation wrapper ultimately keeps; it only
handles the padding/masking mechanics, in a flat, frame/unit-agnostic
Cartesian (north, east)-style plane -- lat/lon <-> flat-frame conversion is
the BlueSky-aware observation wrapper's job, not this module's.

Absent entities must never look like a real entity at zero range/velocity --
confirmed as a real official-environment gap in
docs/research/competition_contract.md Q4 (a departed multi-agent neighbour's
observation slot reads as exact zeros with no mask). Every build_* function
here returns an explicit `mask` array (1.0 = real entity, 0.0 = padding)
alongside the data; consumers (the entity-attention network, Phase 5) must
use it, not infer presence from the values.

Entities are kept in input order -- this module does not sort or dedupe.
Permutation invariance is the attention mechanism's job (Phase 5), not this
one's.
"""

import numpy as np
from shapely.geometry import LineString

from competition_agent.features import coordinate_frames as cf
from competition_agent.features import cpa as cpa_mod
from competition_agent.features import obstacle_geometry as og
from competition_agent.features import sector_geometry as sg


def pad_entities(field_arrays, max_n):
    """field_arrays: dict of {name: 1-D array-like of length k <= max_n}.
    Returns (padded_fields, mask): every array zero-padded to length max_n,
    and mask is a (max_n,) float array, 1.0 for real entities, 0.0 padding.
    """
    k = 0 if not field_arrays else len(next(iter(field_arrays.values())))
    assert k <= max_n, f"{k} entities exceed max_n={max_n}"
    mask = np.zeros(max_n, dtype=np.float64)
    mask[:k] = 1.0
    padded = {}
    for name, arr in field_arrays.items():
        arr = np.atleast_1d(np.asarray(arr, dtype=np.float64))
        out = np.zeros(max_n, dtype=np.float64)
        out[:k] = arr
        padded[name] = out
    return padded, mask


TRAFFIC_FIELDS = ["x", "y", "vx", "vy", "range", "closing_speed",
                   "cos_track", "sin_track", "tcpa", "dcpa",
                   "time_to_pz_entry", "cone_margin"]


def _empty_traffic_entities(max_n):
    z = np.zeros(max_n)
    return {**{f: z.copy() for f in TRAFFIC_FIELDS}, "mask": z.copy()}


def build_traffic_entities(own_north, own_east, own_heading_deg, own_speed,
                            other_norths, other_easts, other_headings_deg, other_speeds,
                            max_n, protected_radius, horizon_s,
                            warning_radius_nm=6.5, sigma_distance_nm=0.75,
                            traffic_lookahead_s=150.0, sigma_time_s=25.0):
    """Full per-traffic-entity physics feature set for top max_n risk-ranked
    intruders, padded/masked to max_n slots. Includes a global_summary dict of
    all k population threats.
    """
    warning_radius_m = warning_radius_nm * 1852.0
    k = len(other_norths)
    if k == 0:
        empty = _empty_traffic_entities(max_n)
        empty["global_summary"] = {
            "total_count": 0.0,
            "warning_count": 0.0,
            "min_dcpa": 10.0 * 1852.0,
            "min_time_to_pz": horizon_s,
        }
        return empty

    other_norths = np.asarray(other_norths, dtype=float)
    other_easts = np.asarray(other_easts, dtype=float)
    other_headings_deg = np.asarray(other_headings_deg, dtype=float)
    other_speeds = np.asarray(other_speeds, dtype=float)

    state = cf.relative_state_body_frame(
        own_north, own_east, own_heading_deg, own_speed,
        other_norths, other_easts, other_headings_deg, other_speeds,
    )
    x, y, vx, vy, rng = state["x"], state["y"], state["vx"], state["vy"], state["range"]

    closing_speed = -(x * vx + y * vy) / np.maximum(rng, 1e-9)
    rel_speed = np.hypot(vx, vy)
    track = np.arctan2(vy, vx)
    cos_track = np.where(rel_speed > 1e-9, np.cos(track), 0.0)
    sin_track = np.where(rel_speed > 1e-9, np.sin(track), 0.0)

    tcpa, dcpa = cpa_mod.compute_tcpa_dcpa(x, y, vx, vy, horizon_s=horizon_s)
    t_entry = cpa_mod.time_to_protected_zone_entry(x, y, vx, vy, protected_radius, horizon_s=horizon_s)
    cone_margin = cpa_mod.collision_cone_margin(x, y, vx, vy, protected_radius)
    cone_margin = np.where(np.isinf(cone_margin), np.pi, cone_margin)

    # 1. Global Traffic Summary across all k intruders
    global_summary = {
        "total_count": float(k),
        "warning_count": float(np.sum(rng < warning_radius_m)),
        "min_dcpa": float(np.min(dcpa)),
        "min_time_to_pz": float(np.min(t_entry)),
    }

    # 2. Risk Ranking for Top-K Selection using RewardConfig risk parameters
    dcpa_nm = dcpa / 1852.0
    tcpa_s = np.maximum(0.0, tcpa)
    approaching = (rng < warning_radius_m) | (closing_speed > 0.0)

    risk_dist = 1.0 / (1.0 + np.exp(-(warning_radius_nm - dcpa_nm) / max(sigma_distance_nm, 1e-6)))
    risk_time = 1.0 / (1.0 + np.exp(-(traffic_lookahead_s - tcpa_s) / max(sigma_time_s, 1e-6)))

    risk_score = (
        10.0 * (rng < warning_radius_m).astype(float)
        + 5.0 * (t_entry < horizon_s).astype(float)
        + risk_dist * risk_time * approaching.astype(float)
        - (rng / 100_000.0)
    )

    rank_indices = np.argsort(-risk_score)[:max_n]

    fields = {
        "x": x[rank_indices], "y": y[rank_indices], "vx": vx[rank_indices], "vy": vy[rank_indices], "range": rng[rank_indices],
        "closing_speed": closing_speed[rank_indices], "cos_track": cos_track[rank_indices], "sin_track": sin_track[rank_indices],
        "tcpa": tcpa[rank_indices], "dcpa": dcpa[rank_indices], "time_to_pz_entry": t_entry[rank_indices], "cone_margin": cone_margin[rank_indices],
    }
    padded, mask = pad_entities(fields, max_n)
    padded["mask"] = mask
    padded["global_summary"] = global_summary
    return padded


OBSTACLE_FIELDS = ["x", "y", "range", "radius", "boundary_clearance",
                    "cos_bearing", "sin_bearing", "predicted_clearance"]


def _empty_obstacle_entities(max_n):
    z = np.zeros(max_n)
    return {**{f: z.copy() for f in OBSTACLE_FIELDS}, "mask": z.copy()}


def build_obstacle_entities(own_north, own_east, own_heading_deg, own_velocity_ne,
                             obstacles_vertices_list, max_n, horizon_s, dt=5.0):
    """obstacles_vertices_list: list of polygons, each an unclosed ring of
    (north, east) vertices in the SAME frame as own_north/own_east.
    own_velocity_ne: (v_north, v_east) of the ownship, for the predicted-
    closest-approach projection. Padded/masked to exactly max_n slots.
    """
    k = len(obstacles_vertices_list)
    if k == 0:
        return _empty_obstacle_entities(max_n)

    centroids_n, centroids_e, radii = [], [], []
    boundary_clearance, predicted_clearance = [], []
    own_point = (own_north, own_east)
    for verts in obstacles_vertices_list:
        verts_arr = np.asarray(verts, dtype=float)
        c_n, c_e = verts_arr[:, 0].mean(), verts_arr[:, 1].mean()
        radius = float(np.max(np.hypot(verts_arr[:, 0] - c_n, verts_arr[:, 1] - c_e)))
        centroids_n.append(c_n)
        centroids_e.append(c_e)
        radii.append(radius)
        boundary_clearance.append(og.polygon_clearance(verts, own_point))
        predicted_clearance.append(
            og.predicted_closest_approach(verts, own_point, own_velocity_ne, horizon_s, dt=dt))

    centroids_n = np.array(centroids_n)
    centroids_e = np.array(centroids_e)
    x, y = cf.to_body_frame_position(own_north, own_east, own_heading_deg, centroids_n, centroids_e)
    bearing_deg, rng = cf.bearing_distance(own_north, own_east, centroids_n, centroids_e)
    rel_bearing_rad = np.deg2rad(bearing_deg - own_heading_deg)

    fields = {
        "x": x, "y": y, "range": rng, "radius": np.array(radii),
        "boundary_clearance": np.array(boundary_clearance),
        "cos_bearing": np.cos(rel_bearing_rad), "sin_bearing": np.sin(rel_bearing_rad),
        "predicted_clearance": np.array(predicted_clearance),
    }
    padded, mask = pad_entities(fields, max_n)
    padded["mask"] = mask
    return padded


def build_sector_entities(own_north, own_east, own_heading_deg, own_velocity_ne,
                           sector_vertices, n_points, horizon_s, dt=5.0):
    """Resample the sector boundary to n_points (evenly spaced by arc
    length), transform to body frame, plus nearest-edge distance/bearing and
    signed inside/outside clearance. The sector always exists, so there is
    no mask field here (unlike traffic/obstacles) -- every returned array is
    fully "real".
    """
    ring = LineString(list(sector_vertices) + [sector_vertices[0]])
    length = ring.length
    pts = [ring.interpolate((i / n_points) * length) for i in range(n_points)]
    pts_n = np.array([p.x for p in pts])
    pts_e = np.array([p.y for p in pts])

    x, y = cf.to_body_frame_position(own_north, own_east, own_heading_deg, pts_n, pts_e)
    bearing_deg, rng = cf.bearing_distance(own_north, own_east, pts_n, pts_e)
    rel_bearing_rad = np.deg2rad(bearing_deg - own_heading_deg)

    own_point = (own_north, own_east)
    clearance = sg.sector_clearance(sector_vertices, own_point)
    inside = 1.0 if clearance >= 0 else 0.0
    nearest_brg = sg.nearest_edge_bearing(sector_vertices, own_point)
    nearest_rel_brg_rad = np.deg2rad(nearest_brg - own_heading_deg)
    predicted_exit_clearance = sg.predicted_sector_exit(
        sector_vertices, own_point, own_velocity_ne, horizon_s, dt=dt)

    return {
        "x": x, "y": y, "range": rng,
        "cos_bearing": np.cos(rel_bearing_rad), "sin_bearing": np.sin(rel_bearing_rad),
        "inside_sector": np.array([inside]),
        "signed_clearance": np.array([clearance]),
        "nearest_edge_distance": np.array([abs(clearance)]),
        "nearest_edge_cos_bearing": np.array([np.cos(nearest_rel_brg_rad)]),
        "nearest_edge_sin_bearing": np.array([np.sin(nearest_rel_brg_rad)]),
        "predicted_exit_clearance": np.array([predicted_exit_clearance]),
    }
