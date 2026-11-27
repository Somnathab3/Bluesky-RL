"""Flat-frame geometry in nautical miles, vectorised over sample points.

Frame: x = north NM, y = east NM about ``scenario.center`` -- identical to
``bluesky_gym.envs.common.functions.latlong_to_nm`` so every clearance here is
measured in the same frame the scored metric uses. Sign convention: a
clearance > 0 is safe margin, < 0 is a violation (inside an obstacle, outside
the sector, or inside 5 NM of an intruder).
"""

from __future__ import annotations

import numpy as np

NM2M = 1852.0
NM2KM = 1.852


def latlon_to_nm(center, lat, lon):
    x = (np.asarray(lat, dtype=float) - center[0]) * 60.0
    y = (np.asarray(lon, dtype=float) - center[1]) * 60.0 * np.cos(np.radians(center[0]))
    return x, y


def wrap180(angle_deg):
    return ((np.asarray(angle_deg, dtype=float) + 180.0) % 360.0) - 180.0


def bearing_deg(dx_north, dy_east):
    """Aviation bearing (0 = north, clockwise) of a displacement vector."""
    return np.degrees(np.arctan2(dy_east, dx_north)) % 360.0


def heading_to_velocity(hdg_deg, speed):
    h = np.radians(hdg_deg)
    return speed * np.cos(h), speed * np.sin(h)


def to_body(own_hdg_deg, d_north, d_east):
    """Rotate north/east deltas into ownship body frame (+x nose, +y starboard)."""
    h = np.radians(own_hdg_deg)
    x = d_north * np.cos(h) + d_east * np.sin(h)
    y = -d_north * np.sin(h) + d_east * np.cos(h)
    return x, y


def _point_in_poly(px, py, vx, vy):
    inside = np.zeros(px.shape, dtype=bool)
    n = len(vx)
    j = n - 1
    for i in range(n):
        cond = (vy[i] > py) != (vy[j] > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (vx[j] - vx[i]) * (py - vy[i]) / (vy[j] - vy[i] + 1e-300) + vx[i]
        inside ^= cond & (px < xint)
        j = i
    return inside


def _dist_to_boundary(px, py, vx, vy):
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


class Polygon2D:
    """A closed polygon in the NM frame with vectorised point queries."""

    def __init__(self, vx, vy):
        self.vx = np.asarray(vx, dtype=float)
        self.vy = np.asarray(vy, dtype=float)
        self.cx = float(self.vx.mean())
        self.cy = float(self.vy.mean())
        self.circumradius = float(np.hypot(self.vx - self.cx, self.vy - self.cy).max())

    @classmethod
    def from_latlon(cls, center, vertices):
        v = np.asarray(vertices, dtype=float)
        vx, vy = latlon_to_nm(center, v[:, 0], v[:, 1])
        return cls(vx, vy)

    def contains(self, px, py):
        return _point_in_poly(np.atleast_1d(px), np.atleast_1d(py), self.vx, self.vy)

    def boundary_distance(self, px, py):
        return _dist_to_boundary(np.atleast_1d(px), np.atleast_1d(py), self.vx, self.vy)

    def signed_clearance(self, px, py, inside_is_safe):
        px = np.atleast_1d(px).astype(float)
        py = np.atleast_1d(py).astype(float)
        d = _dist_to_boundary(px, py, self.vx, self.vy)
        inside = _point_in_poly(px, py, self.vx, self.vy)
        safe = inside if inside_is_safe else ~inside
        return np.where(safe, d, -d)

    def nearest_boundary_point(self, px, py):
        """Nearest point on the boundary to a single point (px, py)."""
        ax, ay = self.vx, self.vy
        bx, by = np.roll(self.vx, -1), np.roll(self.vy, -1)
        ex, ey = bx - ax, by - ay
        seg2 = ex * ex + ey * ey
        t = np.clip(((px - ax) * ex + (py - ay) * ey) / np.maximum(seg2, 1e-300), 0.0, 1.0)
        qx, qy = ax + t * ex, ay + t * ey
        k = int(np.argmin(np.hypot(qx - px, qy - py)))
        return float(qx[k]), float(qy[k])


class HazardField:
    """Static geometry of one episode, built once at reset from ``env.scenario``."""

    def __init__(self, center, obstacles, sector, intrusion_distance_nm=5.0):
        self.center = np.asarray(center, dtype=float)
        self.obstacles: list[Polygon2D] = obstacles
        self.sector: Polygon2D = sector
        self.intrusion_distance_nm = float(intrusion_distance_nm)

    @classmethod
    def from_env(cls, env):
        env = getattr(env, "unwrapped", env)
        center = np.asarray(env.scenario.center, dtype=float)
        obstacles = [Polygon2D.from_latlon(center, o.vertices) for o in env.scenario.obstacles]
        sector = Polygon2D.from_latlon(center, env.scenario.sector)
        return cls(center, obstacles, sector, env.intrusion_distance)

    def obstacle_clearance_each(self, px, py):
        """(n_obstacles, n_points) signed clearance, positive outside."""
        n = np.atleast_1d(px).shape[0]
        if not self.obstacles:
            return np.full((0, n), np.inf)
        return np.stack([o.signed_clearance(px, py, inside_is_safe=False) for o in self.obstacles])

    def obstacle_clearance(self, px, py):
        each = self.obstacle_clearance_each(px, py)
        if each.shape[0] == 0:
            return np.full(np.atleast_1d(px).shape, np.inf)
        return each.min(axis=0)

    def sector_clearance(self, px, py):
        return self.sector.signed_clearance(px, py, inside_is_safe=True)

    def traffic_clearance(self, px, py, intruder_x, intruder_y):
        """Separation margin above the threshold. ``intruder_*`` are (n_points, n_intruders)."""
        px = np.atleast_1d(px)
        if intruder_x.size == 0:
            return np.full(px.shape, np.inf)
        d = np.hypot(intruder_x - px[:, None], intruder_y - np.atleast_1d(py)[:, None])
        return d.min(axis=1) - self.intrusion_distance_nm
