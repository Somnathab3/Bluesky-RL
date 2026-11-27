"""C4.1 -- consolidation, under an explicit ATC safety hierarchy.

WHAT C4 TAUGHT US

C4 repaired sector containment (52 -> 40) but regressed restricted-area
avoidance badly (174 -> 207) and eventually clean completion (644 -> 633).
The paired diagnostic over 1000 identical seed-42 scenarios says why, and it is
NOT a local geometry trade:

    restricted-clean at 100k -> violated at 200k : 26 episodes
    of those, involving a sector exit either way :  2 / 26
    sector episodes repaired 100k -> 200k        :  8
    overlap between the two sets                 :  0 %
    mean incursion of the newly broken           : 22.1 s (vs 44.3 s overall)

Zero overlap. The episodes where sector improved and the episodes where
restricted broke are disjoint, and 24 of 26 have nothing to do with sector
boundaries. Phase A did not force a trade in tight corridors -- it taught a
GLOBALLY worse obstacle-avoidance habit, visible in ordinary scenarios, and the
short 22 s incursions say the habit is corner-clipping rather than blundering.

C4.1 therefore does two things: it cuts sector_pressure from 22% to 5%, and it
refuses to accept a bypass that merely clears an obstacle technically. A route
must clear it with MARGIN, so "cut the corner" stops being a viable solution to
the scenarios the policy trains on.

THE HIERARCHY

    1. avoid traffic
    2. ...but never by entering restricted airspace
    3. ...and never by leaving the sector
    4. complete the flight
    5. efficiency only as a tie-break

This is encoded twice: in the mixture, which gives traffic and obstacle
families more weight than sector; and in the lexicographic promotion gate,
which refuses to buy sector improvement with traffic or restricted safety.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from core.scenario import Scenario
from competition_agent.curriculum.c3_scenarios import (
    MAX_GEN_ATTEMPTS,
    SECTOR_INWARD_BUFFER,
    _agent_goal_nm,
    _agent_start_nm,
    _latlon_to_nm,
    _sector_polygon,
)
from competition_agent.curriculum import c4_scenarios as c4
from competition_agent.curriculum.c4_scenarios import (
    C4ScenarioGenerator,
    corridor_width_nm,
)

# ----------------------------------------------------------------- difficulty
#: Sector corridors are deliberately WIDER than C4's 5-10 NM. The goal is to
#: retain sector ~40-45, not to drive it to 20 by training against the tightest
#: boundary geometry the generator can produce.
CORRIDOR_GAP_RANGE_C41 = (7.0, 11.0)

#: The countermeasure to corner-clipping. A blocked scenario is only accepted
#: if a bypass exists that clears every restricted polygon by at least this
#: margin -- so "technically got around it" is not a solution the curriculum
#: ever rewards.
MIN_BYPASS_CLEARANCE_NM = 3.0

# ------------------------------------------------------------------- mixtures
#: Stage 1, repair. Traffic and obstacle families outweigh sector, matching the
#: hierarchy; sector drops 22% -> 5% because C4 showed the repair is cheap.
C41_STAGE_1_MIX: dict[str, float] = {
    "normal": 0.71,
    "predictive_traffic": 0.08,
    "single_block": 0.05,
    "multi_block": 0.04,
    "compound": 0.05,
    "sector_pressure": 0.05,
    "spawn_recovery": 0.02,
}

#: Stage 2, stabilise.
C41_STAGE_2_MIX: dict[str, float] = {
    "normal": 0.80,
    "predictive_traffic": 0.05,
    "single_block": 0.04,
    "multi_block": 0.03,
    "compound": 0.02,
    "sector_pressure": 0.04,
    "spawn_recovery": 0.02,
}

#: Stage 3, consolidate on something close to the official distribution.
C41_STAGE_3_MIX: dict[str, float] = {
    "normal": 0.90,
    "predictive_traffic": 0.03,
    "single_block": 0.02,
    "multi_block": 0.01,
    "compound": 0.01,
    "sector_pressure": 0.02,
    "spawn_recovery": 0.01,
}

C41_STAGES = ((0.0, "S1", C41_STAGE_1_MIX),
              (1 / 3, "S2", C41_STAGE_2_MIX),
              (2 / 3, "S3", C41_STAGE_3_MIX))

#: Starting point: C4@100k on the official seed-42 stream.
C4_100K_BASELINE = {
    "completion_count": 993,
    "clean_completion_count": 655,
    "intrusion_episode_count": 176,
    "restricted_episode_count": 182,
    "sector_episode_count": 43,
}

#: Lexicographic gate. Order matters: a candidate is judged on traffic safety
#: first, then restricted areas, then sector CONTAINMENT (a ceiling, never a
#: target to minimise), then completion as a floor. Efficiency never gates --
#: it only separates two otherwise-equal candidates.
C41_GATE = (
    ("intrusion_episode_count", "<=", 180, "traffic safety"),
    ("restricted_episode_count", "<=", 182, "restricted-area recovery"),
    ("sector_episode_count", "<=", 45, "sector containment ceiling"),
    ("completion_count", ">=", 990, "completion floor"),
)

#: What "done" looks like, and what "excellent" looks like.
C41_TARGET = {"completion_count": 992, "clean_completion_count": 655,
              "intrusion_episode_count": 176, "restricted_episode_count": 178,
              "sector_episode_count": 45}


def stage_for(completed: int, total: int):
    """Repair -> stabilise -> consolidate, by fraction of the run."""
    fraction = completed / max(total, 1)
    name, mixture = C41_STAGES[0][1], C41_STAGES[0][2]
    for threshold, label, mix in C41_STAGES:
        if fraction >= threshold:
            name, mixture = label, mix
    return name, mixture


def evaluate_gate(result: Mapping) -> tuple[bool, list[str]]:
    """Lexicographic: report every failed level, in priority order."""
    failures = []
    for key, op, bound, label in C41_GATE:
        value = result[key]
        ok = value <= bound if op == "<=" else value >= bound
        if not ok:
            failures.append(f"{label}({value}{op}{bound} failed)")
    return (not failures), failures


# ------------------------------------------------------------------ clearance
def bypass_clearance_nm(scenario: Scenario, center) -> float:
    """Widest obstacle clearance available on a route that gets start -> goal.

    Approximated by the largest inward buffer that still leaves start and goal
    connected through free space. If a route only exists when the aircraft
    hugs a restricted polygon, this returns a small number -- which is exactly
    the corner-clipping geometry C4 learned to exploit.
    """
    sector = _sector_polygon(scenario, center).buffer(-SECTOR_INWARD_BUFFER)
    polygons = [Polygon([_latlon_to_nm(center, v) for v in o.vertices])
                for o in scenario.obstacles]
    polygons = [p for p in polygons if p.is_valid and not p.is_empty]
    if sector.is_empty or not polygons:
        return float("inf")
    start, goal = _agent_start_nm(scenario, center), _agent_goal_nm(scenario, center)

    start_point, goal_point = Point(start), Point(goal)
    # Largest margin at which start and goal still share one free component.
    for margin in (5.0, 4.0, 3.0, 2.0, 1.0, 0.0):
        free = sector.difference(unary_union([p.buffer(margin) for p in polygons]))
        if free.is_empty:
            continue
        parts = [free] if free.geom_type == "Polygon" else list(free.geoms)
        for part in parts:
            if part.contains(start_point) and part.contains(goal_point):
                return margin
    return 0.0


def validate_scenario(scenario, family, center=(52.0, 4.0)) -> bool:
    """C4 validation plus C4.1's anti-corner-clipping clearance requirement."""
    if not c4.validate_scenario(scenario, family, center):
        return False
    if family in {"single_block", "multi_block", "compound"}:
        return bypass_clearance_nm(scenario, center) >= MIN_BYPASS_CLEARANCE_NM
    return True


class C41ScenarioGenerator(C4ScenarioGenerator):
    """C4's families with wider sector corridors and enforced bypass margin."""

    def __init__(self, mixture: Mapping[str, float] | None = None,
                 center=(52.0, 4.0)):
        super().__init__(mixture or C41_STAGE_1_MIX, center=center)

    def generate(self, rng: np.random.Generator) -> Scenario:
        # Wider corridors for the whole of C4.1: retain sector, do not chase it.
        previous = c4.CORRIDOR_GAP_RANGE
        c4.CORRIDOR_GAP_RANGE = CORRIDOR_GAP_RANGE_C41
        try:
            for _ in range(MAX_GEN_ATTEMPTS):
                scenario = super().generate(rng)
                family = self.last_scenario_type
                if validate_scenario(scenario, family, self.center):
                    return scenario
            raise RuntimeError(
                "C41ScenarioGenerator: could not satisfy the bypass-clearance "
                f"requirement ({MIN_BYPASS_CLEARANCE_NM} NM) in "
                f"{MAX_GEN_ATTEMPTS} attempts")
        finally:
            c4.CORRIDOR_GAP_RANGE = previous
