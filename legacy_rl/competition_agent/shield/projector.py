"""Forward projection of ownship state over one 10 s control step.

Calibrated against 115 884 recorded control steps in
``artifacts/final/results/single_agent/dev1000_A_seed3042.parquet`` (frozen
TQC-v1 reward-A policy, dev seed 3042). See ``validate.py`` for the harness
that reproduces the constants below.

Action mapping is MarginRewardEnv's, NOT core.actions.SpeedAction:

    heading:  target = hdg + a_hdg * 45 deg      (absolute, re-issued each step)
    speed:    target = 150 + a_spd * 15 m/s CAS  (absolute, re-issued each step)

Both targets are re-commanded every step, so the projection is memoryless in
the action and depends only on the committed sim state.

MEASURED DYNAMICS
-----------------
Heading. Below the bank limit the commanded delta is delivered *exactly* within
one 10 s step: over 84 044 non-terminal steps with |command| <= 17 deg the p99
absolute error is 0.000000 deg and the maximum is 1.16 deg.

The bank limit itself is speed dependent, which reports/finalization/
13_dynamics_feasibility.md missed by probing only at the 150 m/s nominal. A
coordinated turn at fixed bank gives omega = g*tan(phi)/V, so the per-step
ceiling falls as 1/V:

    ceiling(V) ~ TURN_K / V     degrees per 10 s step,  TURN_K = 2729

    135 m/s -> 20.2 deg     150 m/s -> 18.2 deg     165 m/s -> 16.5 deg

Empirical p99 of delivered |dpsi| per TAS bin, saturated commands only:

    TAS 137.5 -> 19.10      TAS 152.0 -> 18.16      TAS 164.3 -> 16.68

Speed. Inside the reachable band the CAS target is met exactly (102 269 steps,
|requested delta| <= 8 m/s: mean absolute error 0.052 m/s, max 2.00 m/s). The
per-step rate limits are asymmetric and set by the autothrottle law, not thrust.

LIMITS OF THIS CALIBRATION
--------------------------
Validated at 10 s step boundaries only. The recorded traces carry no lat/lon
and no sub-step samples, so the constant-rate interpolation used for the
per-second sampling in ``project_step`` is a physical assumption, not a
measured fact. Position propagation is likewise unvalidated here. Both need a
live-env replay to confirm -- and they matter, because the scored metrics are
sampled every 1 s inside the step loop (competition_env.py:246), so a shield
that only checks the endpoint will miss short penetrations entirely.
"""

from __future__ import annotations

import numpy as np

#: Speed-dependent turn ceiling constant, deg*(m/s) per 10 s step. Fitted as the
#: p99 of |delivered dpsi| * TAS over saturated commands (|command| > 25 deg).
TURN_K = 2729.0

#: Per-step CAS rate limits, m/s per 10 s step (asymmetric, autothrottle-bound).
ACCEL_MAX_MS = 10.87
DECEL_MAX_MS = -10.77

#: MarginRewardEnv action mapping constants.
V_NOMINAL_MS = 150.0
DELTA_V_MAX_MS = 15.0
D_HEADING_DEG = 45.0

STEP_S = 10.0


def turn_ceiling_deg(tas_ms: float, dt_s: float = STEP_S) -> float:
    """Maximum deliverable heading change over ``dt_s`` seconds at ``tas_ms``.

    Falls as 1/V: slowing from 165 to 135 m/s buys about 22% more turn
    authority, which is why the shield prefers the deceleration branch when a
    turn alone cannot clear.
    """
    return TURN_K / max(float(tas_ms), 1e-6) * (dt_s / STEP_S)


def _wrap180(angle_deg):
    return ((angle_deg + 180.0) % 360.0) - 180.0


def speed_target_symmetric(a_speed: float) -> float:
    """MarginRewardEnv (reward A / the C3 hero lineage): CAS target in [135, 165]."""
    return V_NOMINAL_MS + a_speed * DELTA_V_MAX_MS


def speed_target_asymmetric(a_speed: float, v_min: float = 100.0,
                            v_max: float = 163.0) -> float:
    """AsymmetricSpeedRewardEnv (the 'S'/v2 lineage): piecewise CAS target in
    [100, 163], nominal-preserving at a = 0. A linear fit to these traces
    reports ~137 + 28.8*a, which is the piecewise kink, not the mapping."""
    if a_speed >= 0.0:
        return V_NOMINAL_MS + a_speed * (v_max - V_NOMINAL_MS)
    return V_NOMINAL_MS + a_speed * (V_NOMINAL_MS - v_min)


def project_step(hdg_deg, cas_ms, tas_ms, a_heading, a_speed, dt_s=1.0, n=10,
                 speed_target=speed_target_symmetric):
    """Roll the ownship forward ``n`` samples of ``dt_s`` seconds under one action.

    Returns (headings, cas, tas) arrays of length ``n``, one entry per sample,
    so callers can test every second the metric samples rather than only the
    endpoint.

    Heading and speed both converge toward their commanded target at the
    measured rate limits; the target is held constant across the step because
    the env re-issues it only once per control step.

    ``speed_target`` must match the env the policy was trained under.
    Passing the symmetric mapping for an asymmetric-envelope policy is a
    silent-corruption bug: on the v2 traces it inflates mean CAS error from
    0.11 to 2.43 m/s and mean heading error from 0.19 to 3.22 deg, because
    the turn ceiling is evaluated against a wrong speed.
    """
    a_heading = float(np.clip(np.nan_to_num(a_heading, nan=0.0), -1.0, 1.0))
    a_speed = float(np.clip(np.nan_to_num(a_speed, nan=0.0), -1.0, 1.0))

    target_hdg = (float(hdg_deg) + a_heading * D_HEADING_DEG) % 360.0
    target_cas = float(speed_target(a_speed))

    # TAS/CAS offset is very nearly constant over one step; carry it along so
    # the turn ceiling is evaluated against TAS, which is what sets omega.
    tas_offset = float(tas_ms) - float(cas_ms)

    hdg, cas = float(hdg_deg), float(cas_ms)
    headings = np.empty(n, dtype=np.float64)
    cas_out = np.empty(n, dtype=np.float64)
    tas_out = np.empty(n, dtype=np.float64)

    for i in range(n):
        tas = cas + tas_offset
        ceiling = turn_ceiling_deg(tas, dt_s)
        hdg = (hdg + np.clip(_wrap180(target_hdg - hdg), -ceiling, ceiling)) % 360.0

        accel = ACCEL_MAX_MS * (dt_s / STEP_S)
        decel = DECEL_MAX_MS * (dt_s / STEP_S)
        cas = cas + np.clip(target_cas - cas, decel, accel)

        headings[i] = hdg
        cas_out[i] = cas
        tas_out[i] = cas + tas_offset

    return headings, cas_out, tas_out
