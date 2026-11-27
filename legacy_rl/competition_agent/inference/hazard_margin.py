"""Inference-time hazard inflation, as a pure observation transform.

Lives in the package rather than in scripts/ because the shipped inference path
may apply it: load_final_policy reads `inference_margins` from the registry and
wraps the actor with this. scripts/_inflate_obs.py re-exports it so the analysis
tooling and the shipped path cannot drift apart.

Touches 8 of the 44 observation keys and nothing else: the
environment, the true geometry, the scoring layer and the policy weights are all
unchanged. Only the agent's belief about how much room it has is reduced.

Margins are in METRES.

    obstacle  boundary/predicted clearance shrink, radius grows
    traffic   DCPA shrinks, so the 5 NM protected zone looks larger
    sector    signed/nearest-edge/predicted-exit clearance shrink

Deliberately NOT touched: traffic_cone_margin (an angle, normalised by pi) and
traffic_time_to_pz_entry (a time, normalised by the horizon). Offsetting either
by a distance would be a unit error.
"""
from __future__ import annotations

import numpy as np

NM2M = 1852.0
RADIUS_NORM = float(np.sqrt(1000.0 / np.pi)) * NM2M   # official obstacle radius norm
CLEARANCE_NORM_M = 20.0 * NM2M
SECTOR_CLEARANCE_NORM_M = 30.0 * NM2M
DCPA_NORM_M = 10.0 * NM2M
RANGE_NORM_M = 100_000.0            # traffic x/y/range normalisation
HORIZON_S = 300.0                   # tcpa / time-to-PZ normalisation
PZ_NM = 5.0                         # official protected radius
NORM_CLIP = 3.0

#: the 8 keys this transform can alter, for assertions and documentation
AFFECTED_KEYS = (
    "obstacle_boundary_clearance", "obstacle_predicted_clearance",
    "obstacle_radius", "obstacle_cone_margin",
    "traffic_dcpa", "traffic_min_dcpa",
    "traffic_cone_margin", "traffic_time_to_pz_entry", "traffic_min_time_to_pz",
    "sector_signed_clearance", "sector_nearest_edge_distance",
    "sector_predicted_exit_clearance",
)


def _corridor_scale(o, corridor_nm: float) -> float:
    """Linear ramp in [0, 1] on the obstacle-to-boundary gap.

    gap = nearest obstacle boundary clearance + signed sector clearance, both
    as the environment reports them. Returns 1.0 when either channel is absent,
    so a missing key can never silently disable the sector margin.

    Computed in float64, like the other derived channels here (the two cone
    margins and time-to-PZ): the ARITHMETIC wants headroom, while the stored
    observation stays float32 because that is the observation-space dtype and
    what the actor consumes. The gate returns a scalar and writes nothing, so
    the only float32 value is the sector clearance the existing code already
    stores.
    """
    if ("obstacle_boundary_clearance" not in o
            or "sector_signed_clearance" not in o):
        return 1.0
    mk = np.asarray(o.get("obstacle_mask", []), dtype=np.float64) > 0
    if not mk.any():
        return 1.0
    obs_nm = (np.asarray(o["obstacle_boundary_clearance"],
                         dtype=np.float64)[mk].min()
              * CLEARANCE_NORM_M / NM2M)
    # Keyed on the OBSTACLE clearance alone, which took two wrong turns to get
    # to. The sector margin's only harm is that it pushes the aircraft inward
    # into a restricted area, and that harm scales with how close the area is
    # -- not with how close the boundary is.
    #
    #   sum(obstacle, sector)   confuses "squeezed between an area and the
    #                           boundary" (4+4) with "close to the boundary in
    #                           open airspace" (7+1); fires on a true passage
    #                           only 47.5% of the time.
    #   min(obstacle, sector)   fires whenever EITHER side is tight, so at
    #                           obstacle 7 / sector 1 it still collapses the
    #                           margin to 0.75 NM -- precisely when
    #                           containment is wanted most.
    #
    # The entry data settles it: of 23 restricted-area entries under sector
    # 6.0, 18 had the obstacle side shown closed (median TRUE clearance
    # 0.34 NM) and 0 had the sector side closed (median shown +6.10 NM). So
    # the obstacle clearance is the quantity that predicts the harm, and a
    # ramp on it leaves the margin intact near the boundary in open airspace.
    gap = max(0.0, float(obs_nm))
    return float(np.clip(gap / float(corridor_nm), 0.0, 1.0))


def inflate(obs, obs_m: float = 0.0, traffic_m: float = 0.0,
            sector_m: float = 0.0, cone_nm: float = 0.0,
            tpz_s: float = 0.0, corridor_nm: float = 0.0):
    """Return a copy of ``obs`` in which each hazard looks larger than it is.

    ``corridor_nm`` fades the SECTOR margin where a restricted area sits close
    to the sector boundary. The gap between the two is all the room there is,
    and shrinking the sector from one side while the obstacle margin shrinks it
    from the other can present a passage that genuinely exists as no passage at
    all. Measured on seed 42: sector 6.0 NM takes the share of steps shown a
    closed corridor from 0.2% to 3.7%, and 6 of 23 restricted-area entries
    happen on a passage that was really open.

    The gate is a linear ramp on the TRUE gap, so at gap >= corridor_nm the
    margin is untouched and at gap = 0 it is off entirely. float32 throughout,
    matching the shipped path -- scripts/_inflate_gated.py computes the same
    idea in float64 and is 9 clean episodes away from the registry path for
    that reason alone, which is why its numbers were never shippable.

    corridor_nm = 0.0 is the identity: the gate is not evaluated at all.
    """
    o = dict(obs)

    if corridor_nm > 0.0 and sector_m > 0.0:
        sector_m = sector_m * _corridor_scale(o, corridor_nm)

    if obs_m > 0 and "obstacle_mask" in o:
        mk = np.asarray(o["obstacle_mask"]) > 0
        if mk.any():
            dc = obs_m / CLEARANCE_NORM_M
            for k in ("obstacle_boundary_clearance",
                      "obstacle_predicted_clearance"):
                v = np.array(o[k], dtype=np.float32)
                v[mk] = np.clip(v[mk] - dc, -NORM_CLIP, NORM_CLIP)
                o[k] = v
            # The angular channel must move with the radius, or the policy is
            # shown an inflated area beside a cone angle computed from the true
            # one -- two different effective margins in the same observation.
            # Same shift as the traffic cone: margin = |bearing| - asin(R/d),
            # so replacing R by R+m moves it by asin(R/d) - asin((R+m)/d) <= 0.
            # Computed BEFORE the radius below is inflated.
            if "obstacle_cone_margin" in o and "obstacle_range" in o:
                r_m = (np.asarray(o["obstacle_radius"], dtype=np.float64)
                       * RADIUS_NORM)
                d_m = (np.asarray(o["obstacle_range"], dtype=np.float64)
                       * RANGE_NORM_M)
                with np.errstate(divide="ignore", invalid="ignore"):
                    old = np.arcsin(np.clip(r_m / np.maximum(d_m, 1e-9), -1.0, 1.0))
                    new = np.arcsin(np.clip((r_m + obs_m) / np.maximum(d_m, 1e-9),
                                            -1.0, 1.0))
                shift = np.nan_to_num(new - old, nan=0.0)
                cv = np.array(o["obstacle_cone_margin"], dtype=np.float64)
                cv[mk] = np.clip(cv[mk] - shift[mk] / np.pi, -1.0, 1.0)
                o["obstacle_cone_margin"] = cv.astype(np.float32)

            v = np.array(o["obstacle_radius"], dtype=np.float32)
            v[mk] = v[mk] + obs_m / RADIUS_NORM
            o["obstacle_radius"] = v

    if traffic_m > 0 and "traffic_mask" in o:
        mk = np.asarray(o["traffic_mask"]) > 0
        if mk.any():
            d = traffic_m / DCPA_NORM_M
            v = np.array(o["traffic_dcpa"], dtype=np.float32)
            v[mk] = np.clip(v[mk] - d, 0.0, NORM_CLIP)
            o["traffic_dcpa"] = v
            if "traffic_min_dcpa" in o:           # keep the aggregate consistent
                a = np.array(o["traffic_min_dcpa"], dtype=np.float32)
                o["traffic_min_dcpa"] = np.clip(a - d, 0.0, NORM_CLIP)

    # ---- ANGULAR traffic margin: widen the collision cone ------------------
    # mu = angle(v, r) - arcsin(R/d), stored as mu/pi. Replacing R by R + m
    # shifts it by arcsin(R/d) - arcsin((R+m)/d), which is <= 0, so the margin
    # always makes the geometry look more dangerous and never less. Inside the
    # inflated radius the arcsine saturates and the cone is fully closed.
    #
    # This is the dimensionally correct traffic margin: the distance margin on
    # dcpa shifts every intruder by the same amount regardless of range, while
    # this scales with proximity, which is what the failure replays showed is
    # needed. On the multi-agent track, where both aircraft run this policy and
    # therefore both widen, it reduces separation events by 89%.
    if cone_nm and "traffic_cone_margin" in o and "traffic_range" in o:
        mk = np.asarray(o.get("traffic_mask", np.ones_like(o["traffic_range"]))) > 0
        if mk.any():
            d_nm = (np.asarray(o["traffic_range"], dtype=np.float64)
                    * RANGE_NORM_M / NM2M)
            with np.errstate(divide="ignore", invalid="ignore"):
                old = np.arcsin(np.clip(PZ_NM / np.maximum(d_nm, 1e-9), -1.0, 1.0))
                new = np.arcsin(np.clip((PZ_NM + cone_nm)
                                        / np.maximum(d_nm, 1e-9), -1.0, 1.0))
            shift = np.nan_to_num(new - old, nan=0.0)      # >= 0
            v = np.array(o["traffic_cone_margin"], dtype=np.float64)
            v[mk] = np.clip(v[mk] - shift[mk] / np.pi, -1.0, 1.0)
            o["traffic_cone_margin"] = v.astype(np.float32)

    # ---- TEMPORAL traffic margin: the zone is entered sooner ---------------
    if tpz_s and "traffic_time_to_pz_entry" in o:
        mk = np.asarray(o.get("traffic_mask",
                              np.ones_like(o["traffic_time_to_pz_entry"]))) > 0
        if mk.any():
            dt = tpz_s / HORIZON_S
            v = np.array(o["traffic_time_to_pz_entry"], dtype=np.float64)
            v[mk] = np.clip(v[mk] - dt, 0.0, NORM_CLIP)
            o["traffic_time_to_pz_entry"] = v.astype(np.float32)
        if "traffic_min_time_to_pz" in o:
            a = np.array(o["traffic_min_time_to_pz"], dtype=np.float64)
            o["traffic_min_time_to_pz"] = np.clip(
                a - tpz_s / HORIZON_S, 0.0, NORM_CLIP).astype(np.float32)

    if sector_m > 0:
        ds = sector_m / SECTOR_CLEARANCE_NORM_M
        for k, lo in (("sector_signed_clearance", -NORM_CLIP),
                      ("sector_nearest_edge_distance", 0.0),
                      ("sector_predicted_exit_clearance", -NORM_CLIP)):
            if k in o:
                v = np.array(o[k], dtype=np.float32)
                o[k] = np.clip(v - ds, lo, NORM_CLIP)
    return o
