"""Action-conditioned clearance forecasts: what each candidate heading buys.

The v1 oracle shield showed that a 3-step action-conditioned lookahead carries
enough information to fix 27 of 150 unsafe episodes with zero regressions,
but acting on it with a search is not reinforcement learning. Here the same
information is handed to the policy as an observation and the policy still
chooses every command.

For K candidate target headings the ownship is rolled forward under the
measured turn dynamics (dynamics.project_tracks) and the minimum signed
clearance to obstacles, to the sector boundary and to traffic is taken inside
each forecast window. Traffic is walked along its scripted route when the
route is known, so an intruder about to turn is forecast where it will be,
not where straight-line extrapolation puts it.
"""

from __future__ import annotations

import numpy as np
import bluesky as bs

from .dynamics import project_tracks
from .geometry import NM2M, HazardField, bearing_deg, latlon_to_nm


def live_intruders(env, center):
    """Current NM-frame state of each live intruder, in scenario route order.

    Returns x, y, hdg, gs (m/s) arrays and the list of (route_index, traf_index).
    """
    xs, ys, hs, gs, idx = [], [], [], [], []
    for k, int_id in enumerate(env.intruder_ids):
        j = bs.traf.id2idx(int_id)
        if j < 0:
            continue
        x, y = latlon_to_nm(center, bs.traf.lat[j], bs.traf.lon[j])
        xs.append(float(x))
        ys.append(float(y))
        hs.append(float(bs.traf.hdg[j]))
        gs.append(float(bs.traf.gs[j]))
        idx.append((k, j))
    return (np.asarray(xs), np.asarray(ys), np.asarray(hs), np.asarray(gs), idx)


def remaining_route_nm(env, center, route_index, traf_index):
    """Waypoints the intruder has still to fly, in NM, from BlueSky's active leg.

    BlueSky's route for an intruder holds ``route.waypoints[1:]`` (the spawn
    point is not a waypoint), so BlueSky index i is scenario index i + 1.
    Before the first sim step the route is still on the command stack and
    ``iactwp`` is -1; the first leg is then the active one.
    """
    route = env.scenario.intruder_routes[route_index]
    wps = np.asarray(route.waypoints, dtype=float)
    wx, wy = latlon_to_nm(center, wps[:, 0], wps[:, 1])
    r = bs.traf.ap.route[traf_index]
    if r.nwp > 0 and r.iactwp >= 0:
        active = int(r.iactwp) + 1
    else:
        active = 1
    if active >= len(wx):
        return np.empty(0), np.empty(0)
    # BlueSky never advances iactwp past the final waypoint: once the intruder has flown over it, LNAV is
    # switched off and the aircraft holds its heading. Walking it back to that waypoint would forecast it
    # flying in reverse (found 2026-10-16: a constant 1.8 NM error on every end-of-route intruder).
    if not bool(bs.traf.swlnav[traf_index]):
        return np.empty(0), np.empty(0)
    if active == len(wx) - 1:
        px, py = latlon_to_nm(center, bs.traf.lat[traf_index], bs.traf.lon[traf_index])
        h = np.radians(bs.traf.hdg[traf_index])
        if (wx[active] - px) * np.cos(h) + (wy[active] - py) * np.sin(h) < 0.0:   # final waypoint already behind
            return np.empty(0), np.empty(0)
    return wx[active:], wy[active:]


def predict_intruder_tracks(x, y, hdg, gs, routes, n_samples, dt_s):
    """(n, n_samples, 2) NM positions after (i + 1) * dt_s seconds.

    ``routes`` is a list of (wx, wy) remaining-waypoint arrays, one per
    intruder; an empty pair means straight-line extrapolation on the current
    heading. Along a route the intruder flies leg to leg at its current
    ground speed and continues on the last leg's bearing when the route ends.
    """
    n = x.shape[0]
    out = np.empty((n, n_samples, 2))
    for i in range(n):
        px, py = float(x[i]), float(y[i])
        h = np.radians(hdg[i])
        step = gs[i] * dt_s / NM2M
        wx, wy = routes[i]
        wi = 0
        for t in range(n_samples):
            remaining = step
            while remaining > 1e-9:
                if wi < len(wx):
                    dx, dy = wx[wi] - px, wy[wi] - py
                    d = float(np.hypot(dx, dy))
                    if d <= 1e-9:
                        wi += 1
                        continue
                    h = np.arctan2(dy, dx)
                    if d <= remaining:
                        px, py = float(wx[wi]), float(wy[wi])
                        remaining -= d
                        wi += 1
                    else:
                        px += dx / d * remaining
                        py += dy / d * remaining
                        remaining = 0.0
                else:
                    px += remaining * np.cos(h)
                    py += remaining * np.sin(h)
                    remaining = 0.0
            out[i, t, 0], out[i, t, 1] = px, py
    return out


def next_turn_features(x, y, gs, routes, horizon_s=300.0):
    """Per intruder: seconds until its next waypoint and the heading change there."""
    n = x.shape[0]
    t_next = np.full(n, horizon_s)
    d_hdg = np.zeros(n)
    for i in range(n):
        wx, wy = routes[i]
        if len(wx) == 0:
            continue
        dx, dy = wx[0] - x[i], wy[0] - y[i]
        d = float(np.hypot(dx, dy))
        t_next[i] = min(horizon_s, d * NM2M / max(gs[i], 1.0))
        if len(wx) >= 2:
            b_now = bearing_deg(dx, dy)
            b_next = bearing_deg(wx[1] - wx[0], wy[1] - wy[0])
            d_hdg[i] = ((b_next - b_now + 180.0) % 360.0) - 180.0
    return t_next, d_hdg


class ClearanceFan:
    def __init__(self, windows_s, dt_s):
        self.windows = tuple(windows_s)
        self.dt = float(dt_s)
        self.n_samples = int(round(max(b for _, b in self.windows) / self.dt))
        times = (np.arange(self.n_samples) + 1) * self.dt
        self.window_masks = [(times > a) & (times <= b) for a, b in self.windows]

    def __call__(self, hz: HazardField, x, y, hdg, tas, target_hdgs, intruder_tracks):
        """Returns dict of (K, W) minimum clearances in NM per channel, plus the tracks."""
        xs, ys, _ = project_tracks(x, y, hdg, tas, target_hdgs, self.n_samples, self.dt)
        K, T = xs.shape
        fx, fy = xs.ravel(), ys.ravel()
        obs_c = hz.obstacle_clearance(fx, fy).reshape(K, T)
        sec_c = hz.sector_clearance(fx, fy).reshape(K, T)
        if intruder_tracks.shape[0] > 0:
            ix = intruder_tracks[:, :, 0]        # (n, T)
            iy = intruder_tracks[:, :, 1]
            d = np.hypot(xs[:, None, :] - ix[None, :, :], ys[:, None, :] - iy[None, :, :])
            traf_c = d.min(axis=1) - hz.intrusion_distance_nm
        else:
            traf_c = np.full((K, T), np.inf)

        def by_window(c):
            return np.stack([c[:, m].min(axis=1) for m in self.window_masks], axis=1)

        return {
            "obstacle": by_window(obs_c),
            "sector": by_window(sec_c),
            "traffic": by_window(traf_c),
            "xs": xs,
            "ys": ys,
        }
