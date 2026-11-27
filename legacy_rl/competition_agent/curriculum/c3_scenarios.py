"""C3.0 Failure-Driven Safety Hardening — procedural scenario generator.

Six scenario families informed by the 1,000-episode forensic audit:

  normal (60%)            Baseline C2 random generation.
  single_block (15%)      LoS path strictly intersects exactly obstacle 0;
                          a safe bypass exists (free-space connectivity verified).
  multi_block (10%)       Two sequential blocking obstacles; feasibility verified
                          over all five obstacles.
  predictive_traffic (8%) All intruders start >= 8 NM (safely outside LoS);
                          2-4 converging aircraft have TCPA 30-90 s, DCPA 3.5-6 NM,
                          verified by recomputing CPA from final positions.
  compound (4%)           single_block + predictive_traffic combined.
  spawn_recovery (3%)     Exactly one initial intruder inside LoS (2.5-4.9 NM);
                          all others >= 8 NM; agent not inside obstacle.

Key safety invariants
---------------------
* A transform never silently degrades into another family. generate() retries the
  full base scenario when a transform fails, up to MAX_GEN_ATTEMPTS.
* Free-space connectivity (sector buffered inward minus all obstacles buffered
  outward) is checked for single_block and multi_block.
* CPA geometry is recomputed from final intruder positions; initial d0, TCPA and
  DCPA are all asserted against their spec windows.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from core.scenario import Obstacle, Route, Scenario, ScenarioGenerator, _nm_to_latlon

# ---------------------------------------------------------------------------
# Phase mixture tables
# ---------------------------------------------------------------------------
C3_PHASE_B_MIX: dict[str, float] = {
    "normal": 0.60,
    "single_block": 0.15,
    "multi_block": 0.10,
    "predictive_traffic": 0.08,
    "compound": 0.04,
    "spawn_recovery": 0.03,
}

C3_PHASE_C_MIX: dict[str, float] = {
    "normal": 0.75,
    "single_block": 0.10,
    "multi_block": 0.06,
    "predictive_traffic": 0.05,
    "compound": 0.02,
    "spawn_recovery": 0.02,
}

C3_PHASE_D_MIX: dict[str, float] = {
    "normal": 0.95,
    "single_block": 0.02,
    "multi_block": 0.01,
    "predictive_traffic": 0.01,
    "compound": 0.005,
    "spawn_recovery": 0.005,
}

MAX_GEN_ATTEMPTS: int = 100  # bounded whole-scenario retries, never family degradation

# Free-space construction buffers (NM)
SECTOR_INWARD_BUFFER: float = 2.0  # sector shrunk by this margin
OBSTACLE_OUTWARD_BUFFER: float = 1.5  # obstacles grown by this margin
MIN_CLEARANCE_FROM_ENDPOINTS: float = (
    8.0  # obstacle must be >= this far from start/goal
)
PREDICTIVE_MIN_D0: float = 8.0  # intruders start safely outside LoS
SPAWN_CONFLICT_MIN_D0: float = 2.5
SPAWN_CONFLICT_MAX_D0: float = 4.9
SAFE_MIN_D0: float = (
    8.0  # other intruders in spawn_recovery / predictive must be >= this
)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _latlon_to_nm(center: Sequence[float], point: Sequence[float]) -> np.ndarray:
    return np.array(
        [
            (point[0] - center[0]) * 60.0,
            (point[1] - center[1]) * 60.0 * math.cos(math.radians(center[0])),
        ]
    )


def _agent_start_nm(scenario: Scenario, center) -> np.ndarray:
    return _latlon_to_nm(center, scenario.agents[0].start)


def _agent_goal_nm(scenario: Scenario, center) -> np.ndarray:
    return _latlon_to_nm(center, scenario.agents[0].goal)


def _sector_polygon(scenario: Scenario, center) -> Polygon:
    return Polygon([_latlon_to_nm(center, v) for v in scenario.sector])


def _free_space(scenario: Scenario, center, active_obstacle_indices=None) -> Polygon:
    """Navigable free space = sector (shrunk) minus obstacle buffers."""
    sector = _sector_polygon(scenario, center).buffer(-SECTOR_INWARD_BUFFER)
    obs_list = [
        Polygon([_latlon_to_nm(center, v) for v in obs.vertices]).buffer(
            OBSTACLE_OUTWARD_BUFFER
        )
        for i, obs in enumerate(scenario.obstacles)
        if (active_obstacle_indices is None or i in active_obstacle_indices)
        and len(obs.vertices) >= 3
    ]
    if obs_list:
        return sector.difference(unary_union(obs_list))
    return sector


def _in_same_free_component(
    scenario: Scenario, center, active_obs_indices=None
) -> bool:
    """Return True iff start and goal are in the same connected free-space component."""
    fs = _free_space(scenario, center, active_obs_indices)
    if fs.is_empty:
        return False
    start_pt = Point(_agent_start_nm(scenario, center))
    goal_pt = Point(_agent_goal_nm(scenario, center))
    if isinstance(fs, Polygon):
        return fs.contains(start_pt) and fs.contains(goal_pt)
    # MultiPolygon — check both points are in the same component
    for geom in fs.geoms:
        if geom.contains(start_pt) and geom.contains(goal_pt):
            return True
    return False


def _intruder_d0_nm(scenario: Scenario, center, intruder_idx: int) -> float:
    """Initial separation (NM) between agent and a given intruder route's spawn point."""
    start = _agent_start_nm(scenario, center)
    wp = scenario.intruder_routes[intruder_idx].waypoints[0]
    intruder_start = _latlon_to_nm(center, wp)
    return float(np.linalg.norm(intruder_start - start))


def _recompute_cpa(
    own_pos: np.ndarray, own_vel: np.ndarray, int_pos: np.ndarray, int_vel: np.ndarray
):
    """Return (d0_nm, tcpa_s, dcpa_nm) from initial positions and velocities (NM, NM/s)."""
    d0 = float(np.linalg.norm(int_pos - own_pos))
    rel_pos = int_pos - own_pos
    rel_vel = int_vel - own_vel
    rel_speed_sq = float(np.dot(rel_vel, rel_vel))
    if rel_speed_sq < 1e-10:
        return d0, float("inf"), d0
    tcpa = max(0.0, float(-np.dot(rel_pos, rel_vel) / rel_speed_sq))
    cpa_pos = rel_pos + rel_vel * tcpa
    dcpa = float(np.linalg.norm(cpa_pos))
    return d0, tcpa, dcpa


# ---------------------------------------------------------------------------
# Scenario transform helpers — each returns True on success, False to retry
# ---------------------------------------------------------------------------
def _place_blocking_obstacle(
    scenario: Scenario,
    center,
    rng: np.random.Generator,
    obs_slot: int,
    fraction_range=(0.35, 0.65),
    half_width_range=(9.0, 16.0),
    half_thick_range=(2.0, 4.5),
    max_angle_deg: float = 25.0,
    avoid_polygons: list | None = None,
) -> bool:
    """Attempt to place a rectangular obstacle in obs_slot that:
    - intersects the direct start→goal line
    - stays inside the sector (with inward buffer)
    - is >= MIN_CLEARANCE_FROM_ENDPOINTS from start and goal
    - does not intersect any polygon in avoid_polygons (with 6 NM gap)

    Returns True on success, False if no valid placement found in 50 attempts.
    """
    if len(scenario.obstacles) <= obs_slot:
        return False
    start = _agent_start_nm(scenario, center)
    goal = _agent_goal_nm(scenario, center)
    direction = goal - start
    dist = float(np.linalg.norm(direction))
    if dist < 1e-3:
        return False
    direction_u = direction / dist
    perp = np.array([-direction_u[1], direction_u[0]])
    direct_line = LineString([start, goal])
    safe_sector = _sector_polygon(scenario, center).buffer(-SECTOR_INWARD_BUFFER)

    for _ in range(50):
        fraction = float(rng.uniform(*fraction_range))
        center_nm = start + fraction * direction
        angle = math.radians(float(rng.uniform(-max_angle_deg, max_angle_deg)))
        across = perp * math.cos(angle) + direction_u * math.sin(angle)
        along = np.array([across[1], -across[0]])
        half_w = float(rng.uniform(*half_width_range))
        half_t = float(rng.uniform(*half_thick_range))
        vertices = [
            center_nm + sx * half_t * along + sy * half_w * across
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        candidate = Polygon(vertices)
        if not candidate.is_valid:
            continue
        if not safe_sector.contains(candidate):
            continue
        if candidate.distance(Point(start)) < MIN_CLEARANCE_FROM_ENDPOINTS:
            continue
        if candidate.distance(Point(goal)) < MIN_CLEARANCE_FROM_ENDPOINTS:
            continue
        if not candidate.intersects(direct_line):
            continue
        if avoid_polygons and any(candidate.distance(p) < 6.0 for p in avoid_polygons):
            continue
        scenario.obstacles[obs_slot] = Obstacle(
            vertices=[
                _nm_to_latlon(center, v) for v in list(candidate.exterior.coords)[:-1]
            ],
            kind="restricted",
        )
        return True
    return False


def _transform_single_block(
    scenario: Scenario, center, rng: np.random.Generator
) -> bool:
    """Insert one blocking obstacle; verify free-space connectivity with all 5 obstacles."""
    if not _place_blocking_obstacle(scenario, center, rng, obs_slot=0):
        return False
    return _in_same_free_component(scenario, center)


def _transform_multi_block(
    scenario: Scenario, center, rng: np.random.Generator
) -> bool:
    """Insert two sequential blocking obstacles; verify obstacles don't overlap and
    free-space connectivity holds over all 5 obstacles."""
    if len(scenario.obstacles) < 2:
        return False
    if not _place_blocking_obstacle(
        scenario,
        center,
        rng,
        obs_slot=0,
        fraction_range=(0.28, 0.44),
        half_width_range=(8.0, 13.0),
        half_thick_range=(2.0, 3.5),
    ):
        return False
    obs0_poly = Polygon(
        [_latlon_to_nm(center, v) for v in scenario.obstacles[0].vertices]
    )
    if not _place_blocking_obstacle(
        scenario,
        center,
        rng,
        obs_slot=1,
        fraction_range=(0.58, 0.74),
        half_width_range=(8.0, 13.0),
        half_thick_range=(2.0, 3.5),
        avoid_polygons=[obs0_poly],
    ):
        return False
    obs1_poly = Polygon(
        [_latlon_to_nm(center, v) for v in scenario.obstacles[1].vertices]
    )
    if obs0_poly.intersects(obs1_poly):
        return False
    return _in_same_free_component(scenario, center)


def _transform_predictive_traffic(
    scenario: Scenario,
    center,
    rng: np.random.Generator,
    n_routes: int | None = None,
) -> bool:
    """Replace n_routes intruder routes with TCPA-designed converging traffic.

    All non-target intruders must start >= SAFE_MIN_D0 NM from the agent.
    CPA geometry is recomputed from final positions and verified against spec:
      d0     >= PREDICTIVE_MIN_D0 (8 NM)
      TCPA   in [30, 90] s
      DCPA   in [3.5, 6.0] NM
    """
    agent = scenario.agents[0]
    start = _agent_start_nm(scenario, center)
    goal = _agent_goal_nm(scenario, center)
    own_dir = goal - start
    own_norm = float(np.linalg.norm(own_dir))
    if own_norm < 1e-3:
        return False
    own_dir_u = own_dir / own_norm
    own_speed_nm_s = agent.speed / 1852.0  # m/s -> NM/s
    own_vel = own_dir_u * own_speed_nm_s

    count = n_routes if n_routes is not None else int(rng.integers(2, 5))
    shared_tcpa = float(rng.uniform(40.0, 85.0))
    routes = list(scenario.intruder_routes)

    for i in range(min(count, len(routes))):
        # Up to 10 attempts per intruder slot to find a valid CPA geometry
        success = False
        for _ in range(20):
            tcpa = shared_tcpa + float(rng.uniform(-6.0, 6.0))
            crossing = math.radians(float(rng.uniform(60.0, 120.0)))
            if i % 2:
                crossing *= -1.0
            c, s = math.cos(crossing), math.sin(crossing)
            vel_dir = np.array(
                [
                    c * own_dir_u[0] - s * own_dir_u[1],
                    s * own_dir_u[0] + c * own_dir_u[1],
                ]
            )
            int_speed = float(rng.uniform(140.0, 170.0))
            int_vel = vel_dir * (int_speed / 1852.0)
            rel_vel = int_vel - own_vel
            rel_norm_vec = np.array([-rel_vel[1], rel_vel[0]])
            rmag = float(np.linalg.norm(rel_norm_vec))
            if rmag < 1e-5:
                continue
            rel_norm_vec /= rmag
            dcpa_target = float(rng.uniform(3.5, 6.0))
            side = -1.0 if (i % 2) else 1.0
            rel_at_start = -rel_vel * tcpa + rel_norm_vec * dcpa_target * side
            start_i = start + rel_at_start
            end_i = start_i + int_vel * (tcpa + 200.0)
            # Recompute actual CPA from these positions
            d0, actual_tcpa, actual_dcpa = _recompute_cpa(
                start, own_vel, start_i, int_vel
            )
            if d0 < PREDICTIVE_MIN_D0:
                continue
            if not (30.0 <= actual_tcpa <= 90.0):
                continue
            if not (3.5 <= actual_dcpa <= 6.0):
                continue
            routes[i] = Route(
                ac_id=f"AC{i + 1}",
                waypoints=[
                    _nm_to_latlon(center, start_i),
                    _nm_to_latlon(center, end_i),
                ],
                speed=int_speed,
            )
            success = True
            break
        if not success:
            return False

    # Validate ALL non-target intruders start >= SAFE_MIN_D0 NM
    scenario.intruder_routes = routes
    for j in range(len(routes)):
        if j < count:
            continue
        if _intruder_d0_nm(scenario, center, j) < SAFE_MIN_D0:
            return False
    scenario._c3_target_count = count
    return True


def _transform_spawn_recovery(
    scenario: Scenario, center, rng: np.random.Generator
) -> bool:
    """Replace route[0] with exactly one unavoidable spawn conflict (2.5-4.9 NM).
    All other intruders must start >= SAFE_MIN_D0 NM. Agent must not be inside any obstacle.
    """
    start = _agent_start_nm(scenario, center)
    goal = _agent_goal_nm(scenario, center)
    own_dir = goal - start
    own_norm = float(np.linalg.norm(own_dir))
    if own_norm < 1e-3:
        return False
    own_dir_u = own_dir / own_norm

    # Verify agent is not inside any obstacle
    start_pt = Point(start)
    for obs in scenario.obstacles:
        if len(obs.vertices) < 3:
            continue
        if Polygon([_latlon_to_nm(center, v) for v in obs.vertices]).contains(start_pt):
            return False

    # Place the single deliberate conflict intruder
    for _ in range(20):
        d0 = float(rng.uniform(SPAWN_CONFLICT_MIN_D0, SPAWN_CONFLICT_MAX_D0))
        angle = math.radians(float(rng.uniform(-75.0, 75.0)))
        c, s = math.cos(angle), math.sin(angle)
        offset_dir = np.array(
            [c * own_dir_u[0] - s * own_dir_u[1], s * own_dir_u[0] + c * own_dir_u[1]]
        )
        start_i = start + offset_dir * d0

        heading_a = math.radians(
            float(rng.uniform(30.0, 90.0)) * (-1.0 if rng.random() < 0.5 else 1.0)
        )
        ch, sh = math.cos(heading_a), math.sin(heading_a)
        int_vel_dir = np.array(
            [
                ch * own_dir_u[0] - sh * own_dir_u[1],
                sh * own_dir_u[0] + ch * own_dir_u[1],
            ]
        )
        int_speed = float(rng.uniform(140.0, 165.0))
        end_i = start_i + int_vel_dir * int_speed / 1852.0 * 300.0

        routes = list(scenario.intruder_routes)
        routes[0] = Route(
            ac_id="AC1",
            waypoints=[_nm_to_latlon(center, start_i), _nm_to_latlon(center, end_i)],
            speed=int_speed,
        )
        scenario.intruder_routes = routes

        # Verify all other intruders are safely clear
        all_others_safe = all(
            _intruder_d0_nm(scenario, center, j) >= SAFE_MIN_D0
            for j in range(1, len(routes))
        )
        if all_others_safe:
            return True
    return False


# ---------------------------------------------------------------------------
# C3InfoWrapper
# ---------------------------------------------------------------------------
import gymnasium as gym


class C3InfoWrapper(gym.Wrapper):
    """Exposes scenario_type in info; routes set_c3_mixture through SubprocVecEnv."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        gen = getattr(self.env.unwrapped, "scenario_generator", None)
        info["scenario_type"] = getattr(gen, "last_scenario_type", "unknown")
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        gen = getattr(self.env.unwrapped, "scenario_generator", None)
        info["scenario_type"] = getattr(gen, "last_scenario_type", "unknown")
        return obs, reward, terminated, truncated, info

    def set_c3_mixture(self, mixture: dict) -> None:
        gen = getattr(self.env.unwrapped, "scenario_generator", None)
        if gen is None:
            raise RuntimeError("C3 generator missing from worker")
        gen.set_mixture(mixture)


def validate_scenario(scenario, family, center=(52.0, 4.0)):
    """Independent post-transform validation over final geometry and all traffic.

    Connectivity proves a geometric bypass, not dynamic controllability.
    CPA uses nominal scenario velocities, not a claim of unavoidable/avoidable LoS.
    """
    if family == "normal":
        return True
    if len(scenario.obstacles) != 5 or len(scenario.intruder_routes) != 10:
        return False
    start = _agent_start_nm(scenario, center)
    goal = _agent_goal_nm(scenario, center)
    line = LineString([start, goal])
    polygons = [
        Polygon([_latlon_to_nm(center, v) for v in o.vertices])
        for o in scenario.obstacles
    ]
    if not all(o.is_valid and not o.is_empty for o in polygons):
        return False
    if not _in_same_free_component(scenario, center):
        return False
    blocks = [i for i, o in enumerate(polygons) if line.intersects(o)]
    if family in {"single_block", "compound"} and blocks != [0]:
        return False
    if family == "multi_block" and blocks != [0, 1]:
        return False
    if family == "spawn_recovery":
        separations = [_intruder_d0_nm(scenario, center, j) for j in range(10)]
        if not (2.5 <= separations[0] <= 4.9 and all(v >= 8 for v in separations[1:])):
            return False
        if blocks:
            return False
    if family in {"predictive_traffic", "compound"}:
        count = getattr(scenario, "_c3_target_count", 0)
        if not 2 <= count <= 4:
            return False
        heading = math.radians(scenario.agents[0].heading)
        own_vel = (
            np.array([math.cos(heading), math.sin(heading)])
            * scenario.agents[0].speed
            / 1852.0
        )
        for j, route in enumerate(scenario.intruder_routes):
            pos = _latlon_to_nm(center, route.waypoints[0])
            vector = _latlon_to_nm(center, route.waypoints[1]) - pos
            if np.linalg.norm(vector) < 1e-9:
                return False
            vel = vector / np.linalg.norm(vector) * route.speed / 1852.0
            d0, tcpa, dcpa = _recompute_cpa(start, own_vel, pos, vel)
            if d0 < 8.0 - 1e-9:
                return False
            if j < count and not (
                30 - 1e-9 <= tcpa <= 90 + 1e-9 and 3.5 - 1e-9 <= dcpa <= 6 + 1e-9
            ):
                return False
    return True


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------
class C3ScenarioGenerator:
    """Procedural scenario generator for C3.0 failure-driven safety hardening.

    On generate() failure (a transform could not produce a feasible scenario after
    MAX_GEN_ATTEMPTS) raises RuntimeError so the caller knows the failure is
    structural (e.g., sector geometry incompatible with obstacle placement) rather
    than silently returning a degraded family.
    """

    categories = (
        "normal",
        "single_block",
        "multi_block",
        "predictive_traffic",
        "compound",
        "spawn_recovery",
    )

    def __init__(self, mixture: Mapping[str, float] | None = None, center=(52.0, 4.0)):
        self.center = center
        self.base = ScenarioGenerator(
            n_obstacles=5, n_intruders=10, agent_speed=150.0, center=center
        )
        self.set_mixture(mixture or C3_PHASE_B_MIX)
        self.last_scenario_type: str | None = None

    def set_mixture(self, mixture: Mapping[str, float]) -> None:
        if set(mixture) != set(self.categories):
            raise ValueError(
                f"C3 mixture must define exactly {self.categories}, got {sorted(mixture)}"
            )
        probs = np.asarray([mixture[c] for c in self.categories], dtype=float)
        if np.any(probs < 0) or not np.isclose(probs.sum(), 1.0):
            raise ValueError(
                f"Mixture probabilities must be >= 0 and sum to 1.0: {dict(mixture)}"
            )
        self.mixture = dict(mixture)
        self.probabilities = probs

    def generate(self, rng: np.random.Generator) -> Scenario:
        scenario_type = str(rng.choice(self.categories, p=self.probabilities))

        for attempt in range(MAX_GEN_ATTEMPTS):
            scenario = self.base.generate(rng)

            if scenario_type == "normal":
                self.last_scenario_type = scenario_type
                return scenario

            if scenario_type == "single_block":
                if _transform_single_block(
                    scenario, self.center, rng
                ) and validate_scenario(scenario, scenario_type, self.center):
                    self.last_scenario_type = scenario_type
                    return scenario

            elif scenario_type == "multi_block":
                if _transform_multi_block(
                    scenario, self.center, rng
                ) and validate_scenario(scenario, scenario_type, self.center):
                    self.last_scenario_type = scenario_type
                    return scenario

            elif scenario_type == "predictive_traffic":
                if _transform_predictive_traffic(
                    scenario, self.center, rng
                ) and validate_scenario(scenario, scenario_type, self.center):
                    self.last_scenario_type = scenario_type
                    return scenario

            elif scenario_type == "compound":
                if (
                    _transform_single_block(scenario, self.center, rng)
                    and _transform_predictive_traffic(
                        scenario, self.center, rng, n_routes=2
                    )
                    and validate_scenario(scenario, scenario_type, self.center)
                ):
                    self.last_scenario_type = scenario_type
                    return scenario

            elif (
                scenario_type == "spawn_recovery"
                and _transform_spawn_recovery(scenario, self.center, rng)
                and validate_scenario(scenario, scenario_type, self.center)
            ):
                self.last_scenario_type = scenario_type
                return scenario

        raise RuntimeError(
            f"C3ScenarioGenerator: could not generate a valid '{scenario_type}' scenario "
            f"in {MAX_GEN_ATTEMPTS} attempts. Check sector/obstacle geometry."
        )
