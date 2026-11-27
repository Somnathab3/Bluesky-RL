"""Vectorised hazard geometry in a local flat NM frame.

Mirrors what the scored metric checks (competition_env.py:_update_metrics):

  * restricted areas -- the TRUE obstacle polygons (``scenario.obstacles[i].vertices``).
    ``env.obstacle_radius`` is a circumscribing radius built for ObstacleObservation
    only; using it here would fire on clearance the aircraft actually has.
  * sector          -- ``scenario.sector``, inside is safe.
  * traffic         -- centre distance to each intruder against ``intrusion_distance``
    (5 NM), matching the kwikqdrdist test in _update_metrics.

Frame: x = north NM, y = east NM, about ``scenario.center``, identical to
``bluesky_gym.envs.common.functions.latlong_to_nm``. Everything is evaluated on
arrays of sample points so a whole candidate trajectory costs one pass.

Sign convention throughout: clearance > 0 is safe margin, < 0 is in violation.
"""

from __future__ import annotations

import numpy as np

NM2M = 1852.0


def latlong_to_nm(center, lat, lon):
    """Vectorised copy of functions.latlong_to_nm (x = north NM, y = east NM)."""
    x = (np.asarray(lat) - center[0]) * 60.0
    y = (np.asarray(lon) - center[1]) * 60.0 * np.cos(np.radians(center[0]))
    return x, y


def _point_in_poly(px, py, vx, vy):
    """Ray-casting point-in-polygon for many points against one polygon."""
    inside = np.zeros(px.shape, dtype=bool)
    n = len(vx)
    j = n - 1
    for i in range(n):
        cond = ((vy[i] > py) != (vy[j] > py))
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (vx[j] - vx[i]) * (py - vy[i]) / (vy[j] - vy[i] + 1e-300) + vx[i]
        inside ^= cond & (px < xint)
        j = i
    return inside


def _dist_to_boundary(px, py, vx, vy):
    """Unsigned distance from many points to a closed polygon's boundary."""
    ax, ay = vx, vy
    bx, by = np.roll(vx, -1), np.roll(vy, -1)
    ex, ey = bx - ax, by - ay
    seg2 = ex * ex + ey * ey
    wx = px[:, None] - ax[None, :]
    wy = py[:, None] - ay[None, :]
    t = np.clip((wx * ex[None, :] + wy * ey[None, :]) / np.maximum(seg2, 1e-300), 0.0, 1.0)
    dx = wx - t * ex[None, :]
    dy = wy - t * ey[None, :]
    return np.sqrt(dx * dx + dy * dy).min(axis=1)


def _signed_clearance(px, py, vx, vy, inside_is_safe):
    d = _dist_to_boundary(px, py, vx, vy)
    inside = _point_in_poly(px, py, vx, vy)
    safe = inside if inside_is_safe else ~inside
    return np.where(safe, d, -d)


class HazardField:
    """Per-episode static geometry, prepared once at reset.

    Built from ``env.scenario`` rather than from the observation, so the shield
    sees exactly the geometry the metric is scored against.
    """

    def __init__(self, center, obstacles_nm, sector_nm, intrusion_distance_nm):
        self.center = center
        self.obstacles_nm = obstacles_nm            # list of (vx, vy) arrays, NM
        self.sector_nm = sector_nm                  # (vx, vy) arrays, NM
        self.intrusion_distance_nm = float(intrusion_distance_nm)

    @classmethod
    def from_env(cls, env):
        env = getattr(env, "unwrapped", env)
        center = np.asarray(env.scenario.center, dtype=float)
        obstacles = []
        for obs in env.scenario.obstacles:
            v = np.asarray(obs.vertices, dtype=float)
            vx, vy = latlong_to_nm(center, v[:, 0], v[:, 1])
            obstacles.append((vx, vy))
        s = np.asarray(env.scenario.sector, dtype=float)
        sx, sy = latlong_to_nm(center, s[:, 0], s[:, 1])
        return cls(center, obstacles, (sx, sy), env.intrusion_distance)

    # ------------------------------------------------------------- clearances
    def obstacle_clearance_nm(self, px, py):
        """Signed clearance to the nearest restricted area, positive outside."""
        if not self.obstacles_nm:
            return np.full(px.shape, np.inf)
        per = [_signed_clearance(px, py, vx, vy, inside_is_safe=False)
               for vx, vy in self.obstacles_nm]
        return np.min(np.stack(per, axis=0), axis=0)

    def sector_clearance_nm(self, px, py):
        """Signed clearance to the sector boundary, positive inside."""
        vx, vy = self.sector_nm
        return _signed_clearance(px, py, vx, vy, inside_is_safe=True)

    def traffic_clearance_nm(self, px, py, intruder_x, intruder_y):
        """Separation margin above the 5 NM threshold, over all intruders.

        ``intruder_*`` are (n_samples, n_intruders): each intruder is propagated
        alongside the ownship so the comparison is time-aligned.
        """
        if intruder_x.size == 0:
            return np.full(px.shape, np.inf)
        d = np.hypot(intruder_x - px[:, None], intruder_y - py[:, None])
        return d.min(axis=1) - self.intrusion_distance_nm
