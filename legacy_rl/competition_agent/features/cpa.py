"""Vectorised closest-point-of-approach physics: TCPA, DCPA, time to
protected-zone entry, and a collision-cone margin.

Frame-agnostic: every function here takes relative position (x, y) and
relative velocity (vx, vy) in *any* consistent Cartesian frame (own-ship
body frame from coordinate_frames.py, or a flat north/east frame) — the
math itself doesn't care which, only that position and velocity use the
same frame and the same distance/time units throughout.

TCPA is bounded to a look-ahead horizon (default 300 s): diverging or
(near-)stationary-relative pairs get TCPA clamped to the horizon rather than
a meaningless negative or infinite value, and DCPA falls back to the current
range for those pairs (a sound bound — if not closing, the future minimum
separation is at least the current one).
"""

import numpy as np

DEFAULT_HORIZON_S = 300.0


def _wrap_pi(angle_rad):
    return (angle_rad + np.pi) % (2 * np.pi) - np.pi


def compute_tcpa_dcpa(x, y, vx, vy, horizon_s=DEFAULT_HORIZON_S):
    """TCPA (seconds, clamped to [0, horizon_s]) and DCPA (same distance
    unit as x/y) for relative position (x, y) and relative velocity
    (vx, vy). Vectorised — all four arguments may be scalars or arrays of
    the same shape.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    vx = np.asarray(vx, dtype=float)
    vy = np.asarray(vy, dtype=float)

    range_now = np.hypot(x, y)
    speed2 = vx**2 + vy**2

    with np.errstate(divide="ignore", invalid="ignore"):
        tcpa_raw = -(x * vx + y * vy) / np.where(speed2 < 1e-9, np.nan, speed2)

    diverging_or_stationary = (speed2 < 1e-9) | (tcpa_raw < 0) | np.isnan(tcpa_raw)

    tcpa = np.clip(np.where(diverging_or_stationary, horizon_s, tcpa_raw), 0.0, horizon_s)

    dx = x + tcpa * vx
    dy = y + tcpa * vy
    dcpa_at_tcpa = np.hypot(dx, dy)
    # Diverging/stationary pairs: the future minimum separation is bounded
    # by the current range, not by extrapolating to the clamped horizon.
    dcpa = np.where(diverging_or_stationary, np.minimum(dcpa_at_tcpa, range_now), dcpa_at_tcpa)

    return tcpa, dcpa


def time_to_protected_zone_entry(x, y, vx, vy, protected_radius, horizon_s=DEFAULT_HORIZON_S):
    """Time (seconds, clamped to [0, horizon_s]) until range first drops to
    `protected_radius` under constant-velocity extrapolation. 0 if already
    inside; horizon_s if it never happens within the horizon.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    vx = np.asarray(vx, dtype=float)
    vy = np.asarray(vy, dtype=float)

    range_now = np.hypot(x, y)
    already_inside = range_now <= protected_radius

    a = vx**2 + vy**2
    b = 2.0 * (x * vx + y * vy)
    c = range_now**2 - protected_radius**2

    with np.errstate(divide="ignore", invalid="ignore"):
        disc = b**2 - 4.0 * a * c
        sqrt_disc = np.sqrt(np.clip(disc, 0.0, None))
        t_enter = (-b - sqrt_disc) / np.where(a > 1e-9, 2.0 * a, 1.0)

    never_enters = (a <= 1e-9) | (disc < 0) | (t_enter < 0) | (t_enter > horizon_s)
    t = np.where(already_inside, 0.0, np.where(never_enters, horizon_s, t_enter))
    return np.clip(t, 0.0, horizon_s)


def collision_cone_margin(x, y, vx, vy, protected_radius):
    """Velocity-obstacle-style margin (radians). At range d, directions that
    lead into the circle of radius `protected_radius` around the other
    aircraft span +/- asin(R/d) around the bearing to it. Margin =
    angle(relative-velocity direction, bearing to other) - that half-angle:
    <= 0 means currently on a collision-course heading (within the cone),
    > 0 means the current heading passes outside it. +inf when relative
    velocity is (near-)zero — there's no cone to violate.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    vx = np.asarray(vx, dtype=float)
    vy = np.asarray(vy, dtype=float)

    range_now = np.hypot(x, y)
    speed = np.hypot(vx, vy)

    # (vx, vy) is the relative velocity of other w.r.t. own, so a direct
    # collision course points it from other's position back toward own --
    # i.e. opposite the bearing to other, not along it.
    closing_direction = np.arctan2(y, x) + np.pi
    vel_dir = np.arctan2(vy, vx)
    angle_off = np.abs(_wrap_pi(vel_dir - closing_direction))

    half_angle = np.arcsin(np.clip(protected_radius / np.maximum(range_now, 1e-9), 0.0, 1.0))

    margin = angle_off - half_angle
    return np.where(speed < 1e-9, np.inf, margin)
