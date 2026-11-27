"""Measured A320 response under BlueSky, used to project candidate manoeuvres.

Calibrated in the v1 repository against 115 884 recorded control steps
(reports/hardening_20260924/FINDINGS.md section 3): the heading command is
delivered exactly up to a bank-limited ceiling that falls as 1/V,

    ceiling(V) = TURN_K / V  degrees per 10 s,  TURN_K = 2729  (V = TAS m/s)
    135 m/s -> 20.2 deg   150 m/s -> 18.2 deg   163 m/s -> 16.7 deg

and CAS moves at most +10.87 / -10.77 m/s per 10 s step. The practical
consequence for action design: a per-step heading delta above ~17 deg is
inert, and slowing down buys turn authority.
"""

from __future__ import annotations

import numpy as np

from .geometry import NM2M, wrap180

TURN_K = 2729.0
ACCEL_MAX_MS_PER_S = 1.087
DECEL_MAX_MS_PER_S = 1.077
CAS_MAX_MS = 163.0          # OpenAP A320 vmax at this altitude; higher targets settle here
CAS_MIN_MS = 67.0


def turn_ceiling_deg_per_s(tas_ms):
    return TURN_K / np.maximum(np.asarray(tas_ms, dtype=float), 1.0) / 10.0


def project_tracks(x0, y0, hdg0_deg, tas_ms, target_hdg_deg, n_samples, dt_s):
    """Roll ownship forward under K held heading targets at constant speed.

    Returns xs, ys (K, n_samples) in NM and hdgs (K, n_samples) in degrees,
    sample i being the state after (i + 1) * dt_s seconds. Turn rate is the
    measured bank-limited ceiling; speed is held (the speed command is slow
    and its effect over 90 s is second order next to the heading choice).
    """
    targets = np.atleast_1d(np.asarray(target_hdg_deg, dtype=float))
    K = targets.shape[0]
    hdg = np.full(K, float(hdg0_deg))
    x = np.full(K, float(x0))
    y = np.full(K, float(y0))
    ceiling = float(turn_ceiling_deg_per_s(tas_ms)) * dt_s
    step_nm = float(tas_ms) * dt_s / NM2M
    xs = np.empty((K, n_samples))
    ys = np.empty((K, n_samples))
    hs = np.empty((K, n_samples))
    for i in range(n_samples):
        hdg = (hdg + np.clip(wrap180(targets - hdg), -ceiling, ceiling)) % 360.0
        h = np.radians(hdg)
        x = x + step_nm * np.cos(h)
        y = y + step_nm * np.sin(h)
        xs[:, i], ys[:, i], hs[:, i] = x, y, hdg
    return xs, ys, hs
