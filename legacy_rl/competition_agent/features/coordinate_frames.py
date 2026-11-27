"""Own-ship body-frame geometry — the foundation every other physics feature
builds on. Get this wrong and every downstream observation, reward, and CPA
calculation is silently invalid.

Convention (aviation heading: 0deg = North, 90deg = East, clockwise):

    v_north = V * cos(heading)
    v_east  = V * sin(heading)

A common bug is writing ``vx = V*cos(h), vy = V*sin(h)`` while treating
``x = East, y = North`` — that silently swaps the axes. This module works in
an explicit north/east frame and never conflates the two.

Own-ship BODY frame (what every function here ultimately produces):

    +x = forward, along the ownship's own heading (nose)
    +y = starboard (right wing)

Rotation from north/east into body frame, for both position and velocity
deltas — this is the official environment's own convention
(``core/observations.py`` ``IntruderObservation``, ``frame="body"``),
verified correct against aviation heading semantics:

    x_body =  north * cos(hdg) + east * sin(hdg)
    y_body = -north * sin(hdg) + east * cos(hdg)

Equivalently, for a bearing/distance pair: ``x = dist*cos(brg-hdg)``,
``y = dist*sin(brg-hdg)``.

All functions are vectorised (NumPy broadcasting over arrays of aircraft),
angles in degrees in, radians only internally, distances/speeds in whatever
consistent unit the caller uses (metres+m/s or NM+kt — never mixed).
"""

import numpy as np


def heading_to_ne_velocity(heading_deg, speed):
    """Aviation heading + speed -> (v_north, v_east) in the same speed unit."""
    hdg = np.deg2rad(heading_deg)
    return speed * np.cos(hdg), speed * np.sin(hdg)


def bearing_distance(own_north, own_east, other_north, other_east):
    """Bearing (deg, aviation convention) and distance from own to other,
    in a flat north/east frame. Returns (bearing_deg, distance)."""
    dn = other_north - own_north
    de = other_east - own_east
    distance = np.hypot(dn, de)
    bearing = np.degrees(np.arctan2(de, dn)) % 360.0
    return bearing, distance


def to_body_frame_position(own_north, own_east, own_heading_deg, other_north, other_east):
    """Position of `other` relative to `own`, in own-ship body frame.
    +x = ownship nose, +y = starboard. Returns (x_body, y_body).
    """
    dn = np.asarray(other_north) - np.asarray(own_north)
    de = np.asarray(other_east) - np.asarray(own_east)
    hdg = np.deg2rad(own_heading_deg)
    x = dn * np.cos(hdg) + de * np.sin(hdg)
    y = -dn * np.sin(hdg) + de * np.cos(hdg)
    return x, y


def to_body_frame_velocity(own_heading_deg, v_north_rel, v_east_rel):
    """Rotate a north/east relative-velocity vector into own-ship body frame.
    Same rotation as position — heading defines the frame, not the velocity
    direction itself. Returns (vx_body, vy_body).
    """
    hdg = np.deg2rad(own_heading_deg)
    v_north_rel = np.asarray(v_north_rel)
    v_east_rel = np.asarray(v_east_rel)
    vx = v_north_rel * np.cos(hdg) + v_east_rel * np.sin(hdg)
    vy = -v_north_rel * np.sin(hdg) + v_east_rel * np.cos(hdg)
    return vx, vy


def relative_state_body_frame(own_north, own_east, own_heading_deg, own_speed,
                               other_north, other_east, other_heading_deg, other_speed):
    """Full relative state of `other` w.r.t. `own`, in own-ship body frame.

    Returns a dict: x, y (position, body frame), vx, vy (relative velocity,
    body frame), range (distance), bearing_deg (global aviation bearing,
    unrotated — useful for debugging/plots).
    """
    x, y = to_body_frame_position(own_north, own_east, own_heading_deg, other_north, other_east)
    vn_own, ve_own = heading_to_ne_velocity(own_heading_deg, own_speed)
    vn_other, ve_other = heading_to_ne_velocity(other_heading_deg, other_speed)
    vx, vy = to_body_frame_velocity(own_heading_deg, vn_other - vn_own, ve_other - ve_own)
    bearing_deg, distance = bearing_distance(own_north, own_east, other_north, other_east)
    return {
        "x": x, "y": y, "vx": vx, "vy": vy,
        "range": distance, "bearing_deg": bearing_deg,
    }
