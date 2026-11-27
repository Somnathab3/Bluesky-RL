"""C4.0 scenario families: target the sector-containment regression C3 left behind.

WHY THIS EXISTS

C3 produced a large, statistically significant safety gain over TQC-v1 --
+64 clean completions (p=2.4e-06) and a restricted-area improvement at
p=1.3e-09 -- but it regressed sector containment, 967 -> 948 zero-sector-exit
episodes (p=0.0066). That single regression blocked EVERY checkpoint from 300k
onward from the strict-Pareto promotion gate.

The cause is visible in the C3 generator. `_place_blocking_obstacle` accepts a
blocker only if `safe_sector.contains(candidate)` with a 2 NM inward buffer, so
every avoidance manoeuvre C3 ever trained on had room to swing wide. Detouring
toward a sector edge was never penalised, because it never happened.

C4 adds the missing case: obstacles positioned so that the ONLY viable bypass
runs along the sector boundary. The aircraft must thread a corridor it cannot
escape by turning away from the sector.

This module is deliberately SEPARATE from c3_scenarios.py. That file is listed
in train_c3.py's SOURCE_PATHS, and its hash is what the sealed parity gate and
the passing smoke are bound to. Editing it would invalidate both.

NEW FAMILY

    sector_pressure   one blocker spanning from the far side of the route
                      across the direct line, stopping `gap` NM short of the
                      near sector boundary. The free corridor therefore hugs
                      the boundary, and its width is verified to lie in a band
                      that is tight enough to create pressure but wide enough
                      to remain flyable after the 2 NM inward buffer.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from core.scenario import Obstacle, Scenario
from competition_agent.curriculum.c3_scenarios import (
    MAX_GEN_ATTEMPTS,
    MIN_CLEARANCE_FROM_ENDPOINTS,
    SECTOR_INWARD_BUFFER,
    C3ScenarioGenerator,
    _agent_goal_nm,
    _agent_start_nm,
    _in_same_free_component,
    _latlon_to_nm,
    _nm_to_latlon,
    _sector_polygon,
    validate_scenario as validate_c3_scenario,
)

#: Free corridor between the blocker and the sector edge, in NM. The free-space
#: test shrinks the sector by SECTOR_INWARD_BUFFER (2 NM), so a 5-10 NM gap
#: leaves 3-8 NM genuinely navigable: demanding, not impossible.
CORRIDOR_GAP_RANGE = (5.0, 10.0)
#: The blocker must leave this much room on the far side of the sector too,
#: otherwise the scenario is a wall rather than a corridor.
FAR_SIDE_MARGIN = 1.5
#: A corridor narrower than this is not a training case, it is a wall.
MIN_CORRIDOR_NM = 2.5


def _boundary_distance(polygon: Polygon, origin: np.ndarray,
                       direction: np.ndarray, limit: float = 400.0) -> float:
    """Distance from `origin` to the polygon boundary along `direction`."""
    ray = LineString([origin, origin + direction * limit])
    hit = ray.intersection(polygon.boundary)
    if hit.is_empty:
        return 0.0
    points = [hit] if hit.geom_type == "Point" else list(getattr(hit, "geoms", []))
    distances = [float(np.hypot(p.x - origin[0], p.y - origin[1]))
                 for p in points if p.geom_type == "Point"]
    return min(distances) if distances else 0.0


def _transform_sector_pressure(scenario: Scenario, center,
                               rng: np.random.Generator,
                               obs_slot: int = 0) -> bool:
    """Force the bypass corridor against the sector boundary.

    Returns True only if a blocker was placed that genuinely creates a
    boundary-hugging corridor AND leaves start and goal connected.
    """
    if len(scenario.obstacles) <= obs_slot:
        return False
    start = _agent_start_nm(scenario, center)
    goal = _agent_goal_nm(scenario, center)
    direction = goal - start
    span = float(np.linalg.norm(direction))
    if span < 1e-3:
        return False
    direction_u = direction / span
    perp = np.array([-direction_u[1], direction_u[0]])
    direct_line = LineString([start, goal])
    safe_sector = _sector_polygon(scenario, center).buffer(-SECTOR_INWARD_BUFFER)
    if safe_sector.is_empty:
        return False

    for _ in range(80):
        fraction = float(rng.uniform(0.35, 0.65))
        origin = start + fraction * direction

        # Which side of the route is the sector edge closer on? The corridor
        # goes THERE, so the detour is pushed against the boundary.
        plus = _boundary_distance(safe_sector, origin, perp)
        minus = _boundary_distance(safe_sector, origin, -perp)
        if min(plus, minus) <= 0.0:
            continue
        if plus <= minus:
            near_dir, d_near, d_far = perp, plus, minus
        else:
            near_dir, d_near, d_far = -perp, minus, plus

        gap = float(rng.uniform(*CORRIDOR_GAP_RANGE))
        # The blocker must still cross the direct route, so the corridor has to
        # be narrower than the distance to the boundary.
        if d_near <= gap + 1.0:
            continue
        near_edge = d_near - gap                      # > 0: crosses the route
        far_edge = -(d_far - FAR_SIDE_MARGIN)         # < 0: reaches the far side
        if near_edge - far_edge < 4.0:
            continue

        offset = 0.5 * (near_edge + far_edge)
        half_width = 0.5 * (near_edge - far_edge)
        half_thick = float(rng.uniform(2.0, 4.0))
        mid = origin + offset * near_dir
        vertices = [
            mid + sx * half_thick * direction_u + sy * half_width * near_dir
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        candidate = Polygon(vertices)
        if not candidate.is_valid or candidate.is_empty:
            continue
        if not safe_sector.contains(candidate):
            continue
        if candidate.distance(Point(start)) < MIN_CLEARANCE_FROM_ENDPOINTS:
            continue
        if candidate.distance(Point(goal)) < MIN_CLEARANCE_FROM_ENDPOINTS:
            continue
        if not candidate.intersects(direct_line):
            continue

        previous = scenario.obstacles[obs_slot]
        scenario.obstacles[obs_slot] = Obstacle(
            vertices=[_nm_to_latlon(center, v)
                      for v in list(candidate.exterior.coords)[:-1]],
            kind="restricted",
        )
        if _in_same_free_component(scenario, center):
            return True
        scenario.obstacles[obs_slot] = previous      # undo; never leave a wall
    return False


def corridor_width_nm(scenario: Scenario, center) -> float:
    """Width of the free passage the aircraft must actually thread.

    Measured independently of the placement arithmetic: cut across the route at
    the blocker, intersect that cut with the navigable free space, and take the
    widest remaining opening.

    NOT `blocker.distance(sector.exterior)` -- that minimises over the WHOLE
    boundary, and this family deliberately runs the blocker up against the far
    edge, so it would report the far-side margin (~1.5 NM) instead of the
    corridor and pass validation vacuously.
    """
    safe_sector = _sector_polygon(scenario, center).buffer(-SECTOR_INWARD_BUFFER)
    if safe_sector.is_empty:
        return 0.0
    polygons = [Polygon([_latlon_to_nm(center, v) for v in o.vertices])
                for o in scenario.obstacles]
    if not polygons[0].is_valid:
        return 0.0
    free = safe_sector
    for polygon in polygons:
        if polygon.is_valid and not polygon.is_empty:
            free = free.difference(polygon)
    if free.is_empty:
        return 0.0

    start = _agent_start_nm(scenario, center)
    goal = _agent_goal_nm(scenario, center)
    direction = goal - start
    span = float(np.linalg.norm(direction))
    if span < 1e-3:
        return 0.0
    perp = np.array([-direction[1], direction[0]]) / span
    origin = np.asarray(polygons[0].centroid.coords[0])
    cut = LineString([origin - perp * 400.0, origin + perp * 400.0])

    opening = cut.intersection(free)
    if opening.is_empty:
        return 0.0
    parts = [opening] if opening.geom_type == "LineString" else list(
        getattr(opening, "geoms", []))
    lengths = [float(p.length) for p in parts if p.geom_type == "LineString"]
    return max(lengths) if lengths else 0.0


def validate_scenario(scenario, family, center=(52.0, 4.0)) -> bool:
    """C4 validation. Delegates every C3 family to the C3 validator unchanged."""
    if family != "sector_pressure":
        return validate_c3_scenario(scenario, family, center)

    if len(scenario.obstacles) != 5 or len(scenario.intruder_routes) != 10:
        return False
    if not _in_same_free_component(scenario, center):
        return False

    start = _agent_start_nm(scenario, center)
    goal = _agent_goal_nm(scenario, center)
    line = LineString([start, goal])
    polygons = [Polygon([_latlon_to_nm(center, v) for v in o.vertices])
                for o in scenario.obstacles]
    if not all(p.is_valid and not p.is_empty for p in polygons):
        return False
    # only the intended blocker may cross the direct route
    if [i for i, p in enumerate(polygons) if line.intersects(p)] != [0]:
        return False
    # The corridor must genuinely exist and genuinely be tight: wide enough to
    # fly after the inward buffer, narrow enough that the detour is pressed
    # against the sector edge rather than swinging freely wide.
    width = corridor_width_nm(scenario, center)
    return MIN_CORRIDOR_NM <= width <= CORRIDOR_GAP_RANGE[1] + 1.0


# --------------------------------------------------------------------- mixtures
#: C4 continues from the C3 825k checkpoint, so the ordinary-traffic share stays
#: high to protect what C3 earned. The new sector_pressure family replaces most
#: of the obstacle-heavy share, because obstacle performance is already the
#: strongest part of the C3 result and sector containment is the weakest.
C4_PHASE_A_MIX: dict[str, float] = {
    "normal": 0.60,
    "sector_pressure": 0.22,
    "single_block": 0.05,
    "multi_block": 0.03,
    "predictive_traffic": 0.05,
    "compound": 0.03,
    "spawn_recovery": 0.02,
}

C4_PHASE_B_MIX: dict[str, float] = {
    "normal": 0.75,
    "sector_pressure": 0.13,
    "single_block": 0.03,
    "multi_block": 0.02,
    "predictive_traffic": 0.03,
    "compound": 0.02,
    "spawn_recovery": 0.02,
}

C4_PHASE_C_MIX: dict[str, float] = {
    "normal": 0.93,
    "sector_pressure": 0.03,
    "single_block": 0.01,
    "multi_block": 0.005,
    "predictive_traffic": 0.01,
    "compound": 0.01,
    "spawn_recovery": 0.005,
}

#: C4 promotion gate. Unlike C3's strict Pareto test against TQC-v1, this
#: ACCEPTS the sector trade C3 made and asks C4 to claw it back while holding
#: everything C3 gained. Counts are per 1000 official episodes.
C4_PROMOTION_TARGETS = {
    "completion_count_min": 992,
    "clean_completion_count_min": 645,
    "intrusion_episode_count_max": 183,
    "restricted_episode_count_max": 185,
    "sector_episode_count_max": 45,
}


class C4ScenarioGenerator(C3ScenarioGenerator):
    """C3's families plus sector_pressure, with C4's mixtures."""

    categories = (
        "normal",
        "sector_pressure",
        "single_block",
        "multi_block",
        "predictive_traffic",
        "compound",
        "spawn_recovery",
    )

    def __init__(self, mixture: Mapping[str, float] | None = None,
                 center=(52.0, 4.0)):
        super().__init__(mixture or C4_PHASE_A_MIX, center=center)
        # A dedicated C3 generator handles the six inherited families, so their
        # retry and validation logic is reused verbatim rather than reimplemented.
        self._c3 = C3ScenarioGenerator(center=center)

    def generate(self, rng: np.random.Generator) -> Scenario:
        scenario_type = str(rng.choice(self.categories, p=self.probabilities))

        if scenario_type != "sector_pressure":
            self._c3.set_mixture({c: (1.0 if c == scenario_type else 0.0)
                                  for c in self._c3.categories})
            scenario = self._c3.generate(rng)
            self.last_scenario_type = self._c3.last_scenario_type
            return scenario

        for _ in range(MAX_GEN_ATTEMPTS):
            scenario = self.base.generate(rng)
            if (_transform_sector_pressure(scenario, self.center, rng)
                    and validate_scenario(scenario, scenario_type, self.center)):
                self.last_scenario_type = scenario_type
                return scenario
        raise RuntimeError(
            "C4ScenarioGenerator: could not generate a valid 'sector_pressure' "
            f"scenario in {MAX_GEN_ATTEMPTS} attempts."
        )
