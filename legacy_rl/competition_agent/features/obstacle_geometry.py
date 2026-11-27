"""Exact obstacle-polygon geometry.

The official observation (core/observations.py ObstacleObservation) reduces
each obstacle to a centroid + enclosing radius. Official *scoring*
(bs.tools.areafilter.checkInside) checks the real polygon. This module
closes that gap for the custom observation, without touching scoring.

Frame-agnostic: takes polygon vertices and points directly as (x, y) pairs
in whatever consistent flat Cartesian frame the caller uses (e.g. own-ship
body frame from coordinate_frames.py, or the NM frame core/scenario.py
already generates scenarios in) -- no lat/lon handling here.
"""

import numpy as np
from shapely.geometry import Point, Polygon


def polygon_clearance(polygon_vertices, point):
    """Signed distance from `point` to the polygon boundary: positive
    outside, negative when inside (penetration depth). `polygon_vertices` is
    an unclosed ring of (x, y) pairs, matching core/scenario.py's
    convention.
    """
    poly = Polygon(polygon_vertices)
    pt = Point(point)
    distance = poly.exterior.distance(pt)
    return -distance if poly.contains(pt) else distance


def nearest_boundary_point(polygon_vertices, point):
    """Nearest point on the polygon boundary to `point`. Returns (x, y)."""
    poly = Polygon(polygon_vertices)
    pt = Point(point)
    nearest = poly.exterior.interpolate(poly.exterior.project(pt))
    return nearest.x, nearest.y


def predicted_closest_approach(polygon_vertices, point, velocity, horizon_s, dt=5.0):
    """Minimum signed clearance to the polygon boundary over [0, horizon_s]
    under constant-velocity straight-line extrapolation, sampled every `dt`
    seconds (default 5s -- coarser than 1s on purpose: this runs per
    obstacle per env step, and 1s resolution over a 300s horizon is 300
    shapely queries per obstacle per step. Revisit dt if profiling
    (AGENTS.md section 46) shows this matters; not optimised without
    measurement). Same sign convention as polygon_clearance.
    """
    poly = Polygon(polygon_vertices)
    x0, y0 = point
    vx, vy = velocity
    ts = np.arange(0.0, horizon_s + dt, dt)
    clearances = []
    for t in ts:
        pt = Point(x0 + vx * t, y0 + vy * t)
        d = poly.exterior.distance(pt)
        clearances.append(-d if poly.contains(pt) else d)
    return float(np.min(clearances))
