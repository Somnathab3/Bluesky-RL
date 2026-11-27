"""Sector-boundary geometry. Unlike obstacles, the aircraft is supposed to
stay INSIDE this polygon, so the sign convention is deliberately the
opposite of obstacle_geometry.polygon_clearance: positive = inside (margin
before exiting), negative = outside (already past the boundary).

Frame-agnostic, same convention as obstacle_geometry.py.
"""

import numpy as np
from shapely.geometry import Point, Polygon


def sector_clearance(sector_vertices, point):
    """Signed distance to the sector boundary: positive inside, negative
    outside. `sector_vertices` is an unclosed ring of (x, y) pairs.
    """
    poly = Polygon(sector_vertices)
    pt = Point(point)
    distance = poly.exterior.distance(pt)
    return distance if poly.contains(pt) else -distance


def nearest_edge_point(sector_vertices, point):
    """Nearest point on the sector boundary to `point`. Returns (x, y)."""
    poly = Polygon(sector_vertices)
    pt = Point(point)
    nearest = poly.exterior.interpolate(poly.exterior.project(pt))
    return nearest.x, nearest.y


def nearest_edge_bearing(sector_vertices, point):
    """Aviation-convention bearing (degrees, 0=north/+x, clockwise) from
    `point` to the nearest boundary point, in whatever (x, y) axis
    convention the caller's frame uses (treated as (north, east) if global,
    or body-relative if `point` is already in own-ship body frame).
    """
    nx, ny = nearest_edge_point(sector_vertices, point)
    px, py = point
    dx, dy = nx - px, ny - py
    return np.degrees(np.arctan2(dy, dx)) % 360.0


def predicted_sector_exit(sector_vertices, point, velocity, horizon_s, dt=5.0):
    """Minimum signed clearance to the sector boundary over [0, horizon_s]
    under constant-velocity extrapolation (same sampling-cost note as
    obstacle_geometry.predicted_closest_approach). Same sign convention as
    sector_clearance -- a negative result means the aircraft is predicted to
    exit within the horizon.
    """
    poly = Polygon(sector_vertices)
    x0, y0 = point
    vx, vy = velocity
    ts = np.arange(0.0, horizon_s + dt, dt)
    clearances = []
    for t in ts:
        pt = Point(x0 + vx * t, y0 + vy * t)
        d = poly.exterior.distance(pt)
        clearances.append(d if poly.contains(pt) else -d)
    return float(np.min(clearances))
