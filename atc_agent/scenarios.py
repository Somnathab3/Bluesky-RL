"""Procedural C2 hard-case mixture for post-curriculum policy hardening."""

from __future__ import annotations

import math
from typing import Mapping

import gymnasium as gym
import numpy as np
from shapely.geometry import Point, Polygon

from core.scenario import Obstacle, Route, ScenarioGenerator, _nm_to_latlon


DEFAULT_C2_HARD_MIX = {
    "normal": 0.70,
    "obstacle_deadlock": 0.15,
    "dense_traffic": 0.10,
    "compound": 0.05,
}

HARD_EVAL_MIX = {
    "normal": 0.0,
    "obstacle_deadlock": 0.50,
    "dense_traffic": 0.33,
    "compound": 0.17,
}


def _latlon_to_nm(center, point):
    return np.array([
        (point[0] - center[0]) * 60.0,
        (point[1] - center[1]) * 60.0 * math.cos(math.radians(center[0])),
    ])


class C2HardScenarioGenerator:
    """Generate normal C2 plus procedural obstacle, traffic, and compound cases."""

    categories = ("normal", "obstacle_deadlock", "dense_traffic", "compound")

    def __init__(self, mixture: Mapping[str, float] | None = None, center=(52.0, 4.0)):
        self.mixture = dict(mixture or DEFAULT_C2_HARD_MIX)
        if set(self.mixture) != set(self.categories):
            raise ValueError(f"Hard mixture must define exactly {self.categories}")
        probabilities = np.asarray([self.mixture[name] for name in self.categories], dtype=float)
        if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0):
            raise ValueError(f"Hard mixture probabilities must be non-negative and sum to 1: {self.mixture}")
        self.probabilities = probabilities
        self.center = center
        self.base = ScenarioGenerator(
            n_obstacles=5, n_intruders=10, agent_speed=150.0, center=center
        )
        self.last_scenario_type = None
        self.last_dense_route_count = 0

    def _blocking_obstacle(self, scenario, rng):
        start = _latlon_to_nm(self.center, scenario.agents[0].start)
        goal = _latlon_to_nm(self.center, scenario.agents[0].goal)
        direction = goal - start
        direction /= np.linalg.norm(direction)
        perpendicular = np.array([-direction[1], direction[0]])
        sector = Polygon([_latlon_to_nm(self.center, vertex) for vertex in scenario.sector])
        safe_sector = sector.buffer(-1.0)

        polygon = None
        for _ in range(40):
            fraction = float(rng.uniform(0.38, 0.68))
            center = start + fraction * (goal - start)
            angle = math.radians(float(rng.uniform(-22.0, 22.0)))
            across = perpendicular * math.cos(angle) + direction * math.sin(angle)
            along = np.array([across[1], -across[0]])
            half_width = float(rng.uniform(9.0, 18.0))
            half_thickness = float(rng.uniform(2.0, 5.0))
            vertices = [
                center + sx * half_thickness * along + sy * half_width * across
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
            candidate = Polygon(vertices)
            if (
                candidate.is_valid and safe_sector.contains(candidate)
                and candidate.distance(Point(start)) > 8.0
                and candidate.distance(Point(goal)) > 8.0
            ):
                polygon = candidate
                break
        if polygon is None:
            # rare (one failure in ~1M training steps); fall back to the unmodified
            # scenario rather than killing a worker and the whole training run
            self.last_scenario_type = "normal"
            return
        vertices = list(polygon.exterior.coords)[:-1]
        scenario.obstacles[0] = Obstacle(
            vertices=[_nm_to_latlon(self.center, vertex) for vertex in vertices],
            kind="restricted",
        )

    def _dense_routes(self, scenario, rng):
        agent = scenario.agents[0]
        start = _latlon_to_nm(self.center, agent.start)
        goal = _latlon_to_nm(self.center, agent.goal)
        own_direction = goal - start
        own_direction /= np.linalg.norm(own_direction)
        own_velocity = own_direction * (agent.speed / 1852.0)
        count = int(rng.integers(2, 5))
        self.last_dense_route_count = count
        shared_tcpa = float(rng.uniform(35.0, 90.0))

        routes = list(scenario.intruder_routes)
        for index in range(count):
            tcpa = shared_tcpa + float(rng.uniform(-8.0, 8.0))
            crossing = math.radians(float(rng.uniform(60.0, 120.0)))
            if index % 2:
                crossing *= -1.0
            c, s = math.cos(crossing), math.sin(crossing)
            velocity_direction = np.array([
                c * own_direction[0] - s * own_direction[1],
                s * own_direction[0] + c * own_direction[1],
            ])
            speed = float(rng.uniform(135.0, 175.0))
            intruder_velocity = velocity_direction * (speed / 1852.0)
            relative_velocity = intruder_velocity - own_velocity
            relative_normal = np.array([-relative_velocity[1], relative_velocity[0]])
            relative_normal /= np.linalg.norm(relative_normal)
            dcpa = float(rng.uniform(3.5, 6.5))
            relative_at_start = (
                -relative_velocity * tcpa
                + relative_normal * dcpa * (-1.0 if index % 2 else 1.0)
            )
            start_i = start + relative_at_start
            end_i = start_i + intruder_velocity * (tcpa + 180.0)
            routes[index] = Route(
                ac_id=f"AC{index + 1}",
                waypoints=[_nm_to_latlon(self.center, start_i), _nm_to_latlon(self.center, end_i)],
                speed=speed,
            )
        scenario.intruder_routes = routes

    def generate(self, rng):
        self.last_dense_route_count = 0
        scenario_type = str(rng.choice(self.categories, p=self.probabilities))
        scenario = self.base.generate(rng)
        if scenario_type in {"obstacle_deadlock", "compound"}:
            self._blocking_obstacle(scenario, rng)
        if scenario_type in {"dense_traffic", "compound"}:
            self._dense_routes(scenario, rng)
        self.last_scenario_type = scenario_type
        return scenario


class ScenarioTypeInfoWrapper(gym.Wrapper):
    """Expose the sampled hard-case category in reset and transition info."""

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        info = dict(info)
        info["scenario_type"] = self.env.unwrapped.scenario_generator.last_scenario_type
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        info["scenario_type"] = self.env.unwrapped.scenario_generator.last_scenario_type
        return observation, reward, terminated, truncated, info


# ---------------------------------------------------------------------------
# Scenario feasibility
# ---------------------------------------------------------------------------
def doomed_reasons(scenario, intrusion_nm=5.0):
    """Why a scenario is lost before the first command can take effect.

    The v1 spawn analysis found 11.7% of official scenarios begin inside a loss
    of separation (first metric sample at t = 1 s, first control effect at
    t = 10 s) and no scenario begins inside a restricted area. Those episodes
    can never be clean, so training on them only adds noise: the reward
    punishes geometry the policy did not choose. Evaluation never filters.
    """
    from .geometry import Polygon2D, latlon_to_nm

    center = scenario.center
    agent = scenario.agents[0]
    sx, sy = latlon_to_nm(center, *agent.start)
    gx, gy = latlon_to_nm(center, *agent.goal)
    reasons = []
    for route in scenario.intruder_routes:
        ix, iy = latlon_to_nm(center, *route.waypoints[0])
        if float(np.hypot(ix - sx, iy - sy)) < intrusion_nm:
            reasons.append("spawn_los")
            break
    for obs in scenario.obstacles:
        poly = Polygon2D.from_latlon(center, obs.vertices)
        if bool(poly.contains(np.array([sx]), np.array([sy]))[0]):
            reasons.append("start_in_restricted")
        if bool(poly.contains(np.array([gx]), np.array([gy]))[0]):
            reasons.append("goal_in_restricted")
    sector = Polygon2D.from_latlon(center, scenario.sector)
    if not bool(sector.contains(np.array([sx]), np.array([sy]))[0]):
        reasons.append("start_outside_sector")
    return reasons


def is_doomed(scenario, intrusion_nm=5.0):
    return bool(doomed_reasons(scenario, intrusion_nm))


class FeasibleScenarioGenerator:
    """Wrap any generator and redraw until the scenario is not doomed."""

    def __init__(self, base, max_tries=50):
        self.base = base
        self.max_tries = max_tries
        self.rejected = 0
        self.last_scenario_type = None

    def generate(self, rng):
        for _ in range(self.max_tries):
            scenario = self.base.generate(rng)
            self.last_scenario_type = getattr(self.base, "last_scenario_type", "normal")
            if not is_doomed(scenario):
                return scenario
            self.rejected += 1
        return scenario
