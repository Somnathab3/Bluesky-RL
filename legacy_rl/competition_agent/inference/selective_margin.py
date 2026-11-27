"""Two margins the shipped transform does not have, both pure observation code.

NOT WIRED INTO INFERENCE. Research module in the working repo; nothing in
``configs/final_models.json`` reads it. Promote only after a development-seed
sweep and one official-seed confirmation, and only then port it to the
submission repository.

WHY THESE TWO
-------------
The shipped margin is unconditional, and the measurements say that is what it
costs us. Pairing multi-agent aircraft against the checkpoint, 494 newly leave
the sector; 280 of them (57%) were flying cleanly before, with no restricted
entry and no separation loss, and they account for 59,884 of the 113,350 added
seconds outside the sector. A gate that switched the margin off for exactly
those aircraft and nowhere else is worth +23 single-agent and +268 multi-agent
violation-free flights -- 768 and 9,153 against the shipped 745 and 8,885. That
is the ceiling both mechanisms here aim at, and no gate will reach it.

Every gate built before this one (sector taper, relevance taper, corridor)
tapered on distance to ONE hazard type, so suppressing the margin near a sector
edge also suppressed it where an area genuinely had to be avoided: on
development seed 2042 the sector cost came back in full (26,122 s -> 17,041 s)
while restricted-area events went 57 -> 96 and separation 203 -> 217. Both
mechanisms below are built to avoid that exchange.

  DIRECTIONAL OBSTACLE MARGIN
      The obstacle margin is an isotropic distance offset: it subtracts the
      same amount from every area's clearance whatever its bearing, so an
      aircraft passing tangentially is pushed away from an area it was never
      going to enter. That push is the measured mechanism of the sector cost.
      The traffic channel already solved this -- the angular cone margin scales
      with proximity rather than offsetting every intruder equally, and took
      multi-agent separation events from 94 to 14 where the distance offset
      alone took them to 94. This is that idea in the obstacle channel.

      There is no obstacle cone feature to shift, so the geometry is carried by
      the clearance keys instead. An area of radius R at range d and relative
      bearing theta is pierced by the current track iff d*sin(theta) < R, and
      d*sin(theta) is recoverable because obstacle_sin_bearing is measured from
      ownship heading. The margin is applied in proportion to how nearly the
      track pierces the INFLATED disc, and not at all to an area that is abeam,
      behind, or comfortably off the track.

  ABSENCE GATE
      Suppress every margin when no hazard is relevant at all -- not when one
      particular hazard is far, which is what the earlier gates keyed on. An
      aircraft with clear air ahead and no area near its track flies the
      un-inflated policy, which is the configuration that put 280 of those
      aircraft inside the sector in the first place.

      It is a taper rather than a switch: a hard threshold puts a step change
      in the policy's input as an aircraft drifts across it, and the policy was
      never trained through that discontinuity.

BOTH REDUCE TO THE SHIPPED TRANSFORM. With no directional taper and no absence
gate this module delegates to ``inflate`` rather than reimplementing it, for
the reason that cost this project two separate reproducibility failures: NumPy
2's weak promotion keeps ``float32_array - python_float`` in float32, a single
ULP of disagreement flips about a fifth of the episodes on this benchmark, and
an earlier transform that ran one margin in float64 produced 746 / 8,895 where
the shipped path gives 745 / 8,885. With the gates fully open the per-slot path
must also equal the scalar path bit for bit; ``test_selective_margin.py``
asserts both, and that test is the gate on any number this module produces.
"""
from __future__ import annotations

import numpy as np

from competition_agent.inference.hazard_margin import (
    CLEARANCE_NORM_M,
    DCPA_NORM_M,
    NM2M,
    NORM_CLIP,
    RADIUS_NORM,
    inflate,
)

RANGE_NORM_M = 100_000.0        # obstacle/traffic range normalisation
PZ_NM = 5.0                     # official protected radius


def _taper(x, zero_at, one_at):
    """1 at or below ``one_at``, 0 at or above ``zero_at``, linear between.

    Returned in float32 so every weight that multiplies an observation stays in
    the observation's own precision.
    """
    one_at = np.float32(one_at)
    zero_at = np.float32(zero_at)
    if zero_at <= one_at:                      # degenerate band: a hard switch
        return (np.asarray(x, dtype=np.float32) <= one_at).astype(np.float32)
    w = (zero_at - np.asarray(x, dtype=np.float32)) / (zero_at - one_at)
    return np.clip(w, np.float32(0.0), np.float32(1.0)).astype(np.float32)


def obstacle_track_miss_nm(o):
    """Perpendicular distance in NM from each area's centre to the track line.

    Bearings are measured from ownship heading (``entity_builder`` builds them
    as ``bearing - own_heading``), so the along-track and across-track split is
    a rotation we already have: across-track miss is ``range * |sin bearing|``.
    Areas behind the aircraft are returned as infinitely far off-track, since
    no margin applied to them can change where the aircraft is going.
    """
    rng_nm = np.asarray(o["obstacle_range"], dtype=np.float32) * np.float32(
        RANGE_NORM_M / NM2M)
    sin_b = np.asarray(o["obstacle_sin_bearing"], dtype=np.float32)
    cos_b = np.asarray(o["obstacle_cos_bearing"], dtype=np.float32)
    miss = rng_nm * np.abs(sin_b)
    return np.where(cos_b > 0, miss, np.float32(np.inf)).astype(np.float32)


def obstacle_radius_nm(o):
    return np.asarray(o["obstacle_radius"], dtype=np.float32) * np.float32(
        RADIUS_NORM / NM2M)


def traffic_dcpa_nm(o):
    return np.asarray(o["traffic_dcpa"], dtype=np.float32) * np.float32(
        DCPA_NORM_M / NM2M)


def relevance(o, obs_nm=0.0, traffic_trigger_nm=2.0, obstacle_trigger_nm=2.0,
              taper_nm=4.0):
    """How much any hazard matters right now, in [0, 1].

    The maximum over every unmasked hazard of its own relevance: an intruder by
    how far its predicted closest approach falls inside the protected zone plus
    the trigger band, an area by how nearly the current track pierces it. One
    relevant hazard anywhere is enough to inflate everything -- this gate exists
    to find the aircraft with NOTHING near them, not to decide which hazard to
    widen.
    """
    best = np.float32(0.0)

    if "traffic_dcpa" in o:
        mk = np.asarray(o.get("traffic_mask", np.ones_like(o["traffic_dcpa"])),
                        dtype=np.float32) > 0
        if mk.any():
            w = _taper(traffic_dcpa_nm(o),
                       zero_at=PZ_NM + traffic_trigger_nm + taper_nm,
                       one_at=PZ_NM + traffic_trigger_nm)
            best = max(best, np.float32(w[mk].max()))

    if "obstacle_range" in o and "obstacle_sin_bearing" in o:
        mk = np.asarray(o.get("obstacle_mask", np.ones_like(o["obstacle_range"])),
                        dtype=np.float32) > 0
        if mk.any():
            edge = obstacle_radius_nm(o) + np.float32(obs_nm + obstacle_trigger_nm)
            miss = obstacle_track_miss_nm(o)
            # distance from the track to the trigger ring around the area
            w = _taper(miss - edge, zero_at=taper_nm, one_at=0.0)
            best = max(best, np.float32(w[mk].max()))

    return best


def directional_obstacle_weights(o, obs_nm, taper_nm):
    """Per-area share of the obstacle margin, in [0, 1].

    Full strength where the track already pierces the inflated disc, falling to
    zero ``taper_nm`` beyond it. An area the aircraft is flying past rather than
    at gets little or none, which is the whole point: the isotropic margin's
    cost is paid by exactly those areas.
    """
    edge = obstacle_radius_nm(o) + np.float32(obs_nm)
    return _taper(obstacle_track_miss_nm(o) - edge, zero_at=taper_nm, one_at=0.0)


def inflate_selective(obs, obs_m=0.0, traffic_m=0.0, sector_m=0.0,
                      cone_nm=0.0, tpz_s=0.0,
                      directional_taper_nm=None,
                      absence_taper_nm=None,
                      traffic_trigger_nm=2.0, obstacle_trigger_nm=2.0):
    """Inflate hazards, directionally and only when a hazard is in play.

    ``directional_taper_nm``  width of the band beyond the inflated area edge
                              over which the obstacle margin falls to zero.
                              None disables -- the margin stays isotropic.
    ``absence_taper_nm``      width of the band over which EVERY margin falls to
                              zero as the nearest relevant hazard recedes.
                              None disables -- the margin is unconditional.

    With both None this is the shipped transform, by delegation rather than by
    reimplementation.
    """
    if directional_taper_nm is None and absence_taper_nm is None:
        return inflate(obs, obs_m=obs_m, traffic_m=traffic_m, sector_m=sector_m,
                       cone_nm=cone_nm, tpz_s=tpz_s)

    obs_nm = obs_m / NM2M

    # ---- absence gate: one scalar, applied to every margin ------------------
    g = np.float32(1.0)
    if absence_taper_nm is not None:
        g = relevance(obs, obs_nm=obs_nm,
                      traffic_trigger_nm=traffic_trigger_nm,
                      obstacle_trigger_nm=obstacle_trigger_nm,
                      taper_nm=absence_taper_nm)
        if g <= np.float32(0.0):
            return dict(obs)                   # nothing near: fly un-inflated

    # The traffic, cone, sector and t_PZ margins are uniform in bearing already
    # -- the cone margin is angular by construction -- so the absence gate is
    # the only thing that changes them. Scaling the arguments and delegating
    # keeps that arithmetic in one place.
    o = inflate(obs,
                obs_m=0.0,
                traffic_m=traffic_m * float(g),
                sector_m=sector_m * float(g),
                cone_nm=cone_nm * float(g),
                tpz_s=tpz_s * float(g))

    # ---- obstacle margin, per area ------------------------------------------
    if obs_m > 0 and "obstacle_mask" in o:
        mk = np.asarray(o["obstacle_mask"], dtype=np.float32) > 0
        if mk.any():
            if directional_taper_nm is None:
                w = np.ones_like(np.asarray(o["obstacle_range"], dtype=np.float32))
            else:
                w = directional_obstacle_weights(o, obs_nm, directional_taper_nm)
            w = (w * g).astype(np.float32)

            # Same arithmetic as the shipped transform, with a per-area margin
            # in place of the scalar. np.float32 on each quotient so the result
            # matches the scalar path exactly where w == 1.
            dc = np.float32(obs_m / CLEARANCE_NORM_M) * w
            for k in ("obstacle_boundary_clearance", "obstacle_predicted_clearance"):
                v = np.array(o[k], dtype=np.float32)
                v[mk] = np.clip(v[mk] - dc[mk], -NORM_CLIP, NORM_CLIP)
                o[k] = v
            dr = np.float32(obs_m / RADIUS_NORM) * w
            v = np.array(o["obstacle_radius"], dtype=np.float32)
            v[mk] = v[mk] + dr[mk]
            o["obstacle_radius"] = v

    return o
