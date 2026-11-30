"""Draw a scenario, fly the shipped policy through it, watch what happens.

    python scripts/scenario_studio.py                              multi-agent network, then open http://localhost:8000
    python scripts/scenario_studio.py --model models/sa_final.pt   single-agent network (place one aircraft)

Stdlib only -- no FastAPI, no new dependencies. The page and the server are the
same origin, which is the whole point: a hosted page could not reach this
machine's GPU, so the editor is served from the process that owns the
checkpoint.

WHAT IT RUNS
------------
The submitted ``StudentPolicy`` (default models/ma_final.pt) flying every aircraft in ``AtcZooEnv`` with its own observation, the
same stack the official evaluation uses. One query per aircraft, not batched. A single aircraft flies the
single-agent environment instead, among N_INTRUDERS scripted intruders, as in the competition's SA track.

RECORDED RUNS
-------------
Every successful run is written to RUNS_DIR as JSON (scenario, intruders, tracks, metrics; nothing about the
visitor) and its id is returned to the page. On the Hugging Face Space the folder is also pushed to a private
dataset (STUDIO_RUNS_REPO, needs the HF_TOKEN secret).

WHAT IT DOES NOT TELL YOU
-------------------------
The policy was trained on a generator with a particular envelope: five
obstacles, sector area 15,000-23,000 NM^2, obstacle area 500-1,500 NM^2, goals
100-170 NM out, aircraft spawning at least 10 NM apart and 10 NM clear of any
area. A hand-drawn scenario outside that envelope is out of distribution, and
what the policy does there is not evidence about competition performance in
either direction. The page says so, and the server flags which bounds a drawn
scenario breaks.
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.scenario import (AgentSpec, Obstacle, Route, Scenario,  # noqa: E402
                           ScenarioGenerator, agent_callsigns)

PAGE = Path(__file__).with_suffix(".html")
PORT = 8000
MODEL = REPO / "models" / "ma_final.pt"   # --model models/sa_final.pt for the single-agent network

# MEASURED from 60 generated scenarios -- 300 areas and 600 aircraft -- not
# read off ScenarioGenerator's constructor. Its parameter names do not describe
# its output: goal_distance_range=(100,170) yields legs of 54-92 NM, and
# obstacle_area_range=(500,1500) yields polygons of 7-2,512 NM^2. Calibrating
# from the names made a scenario straight from the training distribution fail
# two of three checks.
ENVELOPE = {
    "sector_area_nm2": (15_000, 18_600),
    "obstacle_area_nm2": (5, 2_600),
    "goal_distance_nm": (50, 95),
    "agent_separation_nm": 10.0,
    "obstacle_clearance_nm": 10.0,
    "n_obstacles": 5,
}
CENTER = (52.0, 4.0)
AGENT_SPEED = 150.0
EPISODE_BUDGET_S = 3000.0   # the rules fix this
N_INTRUDERS = 10            # scripted traffic around a single aircraft, as in the competition SA env

_lock = threading.Lock()
_bundles = {}
DEVICE = "auto"
NETWORKS = {"ma": REPO / "models" / "ma_final.pt", "sa": REPO / "models" / "sa_final.pt"}
EVENT_KEYS = ("intrusion_events", "restricted_area_events", "sector_exit_events")

# Every successful run is saved as one JSON file (scenario, tracks, metrics) in RUNS_DIR.
# With STUDIO_RUNS_REPO (a Hugging Face dataset id) and HF_TOKEN set, as on the Space, the
# folder is also pushed to that dataset every few minutes, so runs survive restarts.
RUNS_DIR = Path(os.environ.get("STUDIO_RUNS_DIR", REPO / "runs" / "studio"))


def record_run(request, result):
    """Write one run to RUNS_DIR and return its id; never fails the run itself."""
    import datetime
    import uuid
    now = datetime.datetime.now(datetime.timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    try:
        day = RUNS_DIR / now.strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        (day / f"{run_id}.json").write_text(json.dumps(
            {"run_id": run_id, "time_utc": now.isoformat(), "network": request.get("network"),
             "sector": request.get("sector"), "obstacles": request.get("obstacles"),
             "agents": request.get("agents"), **result}))
        return run_id
    except OSError as exc:
        sys.stderr.write(f"  could not record run: {exc}\n")
        return None


def start_run_upload():
    """Push RUNS_DIR to the dataset STUDIO_RUNS_REPO every 5 minutes, in a background thread.

    Does nothing without STUDIO_RUNS_REPO (local use); without HF_TOKEN the runs stay on disk only."""
    repo = os.environ.get("STUDIO_RUNS_REPO")
    if not repo:
        return
    if not os.environ.get("HF_TOKEN"):
        print(f"  runs: STUDIO_RUNS_REPO={repo} but no HF_TOKEN; runs stay in {RUNS_DIR} only")
        return
    try:
        from huggingface_hub import CommitScheduler
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        CommitScheduler(repo_id=repo, repo_type="dataset", folder_path=RUNS_DIR,
                        path_in_repo="runs", every=5, private=True)
        print(f"  runs: pushed to the dataset {repo} every 5 min")
    except Exception as exc:  # the studio still works without the upload
        print(f"  runs: upload to {repo} disabled ({type(exc).__name__}: {exc})")


def _policy(path=None):
    """Load each network once; a checkpoint takes a few seconds."""
    path = Path(path or MODEL)
    if path not in _bundles:
        from atc_agent.student import StudentPolicy
        _bundles[path] = StudentPolicy(str(path), device=DEVICE)
        print(f"  {path.name} loaded on {_bundles[path].dev}", flush=True)
    return _bundles[path]


def _events(info):
    return int(sum(int(info.get(k, 0) or 0) for k in EVENT_KEYS))


def nm_to_latlon(xy):
    """(north, east) NM offset from CENTER -> (lat, lon) degrees."""
    north, east = float(xy[0]), float(xy[1])
    return (CENTER[0] + north / 60.0,
            CENTER[1] + east / (60.0 * math.cos(math.radians(CENTER[0]))))


def latlon_to_nm(ll):
    """Inverse of nm_to_latlon, so a generated scenario can be edited on the
    same flat canvas the editor draws in."""
    return [(float(ll[0]) - CENTER[0]) * 60.0,
            (float(ll[1]) - CENTER[1]) * 60.0 * math.cos(math.radians(CENTER[0]))]


def generate(seed, n_agents=5):
    """One scenario straight from the training generator, in NM."""
    import numpy as np

    gen = ScenarioGenerator(n_obstacles=ENVELOPE["n_obstacles"],
                            n_intruders=N_INTRUDERS if n_agents == 1 else 0,
                            n_agents=n_agents, center=CENTER)
    sc = gen.generate(np.random.default_rng(int(seed)))
    return {
        "seed": int(seed),
        "sector": [latlon_to_nm(p) for p in sc.sector],
        "obstacles": [[latlon_to_nm(v) for v in o.vertices] for o in sc.obstacles],
        "agents": [{"start": latlon_to_nm(a.start), "goal": latlon_to_nm(a.goal)}
                   for a in sc.agents],
        "intruders": [{"route": [latlon_to_nm(p) for p in r.waypoints], "speed": r.speed}
                      for r in sc.intruder_routes],
    }


def make_intruders(sector, obstacles, agent, seed=None):
    """Scripted traffic for a drawn single-aircraft scenario: the competition generator's own
    routes (sector edge to sector edge, clear of the areas, crossing near the aircraft's leg)."""
    import numpy as np
    from shapely.geometry import Polygon
    # _generate_routes is the generator's internal step; reusing it keeps drawn scenarios' traffic
    # identical in kind to the competition's. Both work in the same (north, east) NM frame as the page.
    gen = ScenarioGenerator(n_intruders=N_INTRUDERS, center=CENTER)
    sector_poly = Polygon(sector).buffer(0)
    obstacle_polys = [Polygon(o).buffer(0) for o in obstacles if len(o) >= 3]
    routes = gen._generate_routes(np.random.default_rng(seed), sector_poly, obstacle_polys,
                                  tuple(agent["start"]), tuple(agent["goal"]))
    return [{"route": [latlon_to_nm(p) for p in r.waypoints], "speed": r.speed} for r in routes]


def _poly_area_nm2(pts):
    """Shoelace, in NM^2, on the flat (north, east) frame."""
    n = len(pts)
    if n < 3:
        return 0.0
    s = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
            for i in range(n))
    return abs(s) / 2.0


def _bearing(a, b):
    """True heading in degrees from NM point a to NM point b."""
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 360.0


def check_envelope(sector, obstacles, agents):
    """Which training bounds this drawing breaks. Warnings, never errors."""
    out = []
    area = _poly_area_nm2(sector)
    lo, hi = ENVELOPE["sector_area_nm2"]
    if not lo <= area <= hi:
        out.append(f"sector area {area:,.0f} NM² is outside the trained "
                   f"{lo:,}-{hi:,} NM²")
    for i, o in enumerate(obstacles):
        a = _poly_area_nm2(o)
        lo, hi = ENVELOPE["obstacle_area_nm2"]
        if not lo <= a <= hi:
            out.append(f"area {i + 1} is {a:,.0f} NM², trained range {lo:,}-{hi:,}")
    if len(obstacles) != ENVELOPE["n_obstacles"]:
        out.append(f"{len(obstacles)} restricted areas; trained on "
                   f"{ENVELOPE['n_obstacles']}")
    # Reachability first: this one is physics, not distribution. At cruise for
    # the whole budget an aircraft covers 243 NM in a straight line, so a
    # longer leg times out however well the policy flies.
    reach_nm = AGENT_SPEED * EPISODE_BUDGET_S / 1852.0
    for i, ag in enumerate(agents):
        d = math.dist(ag["start"], ag["goal"])
        if d > reach_nm:
            out.append(f"IMPOSSIBLE: aircraft {i + 1} must fly {d:,.0f} NM but "
                       f"only {reach_nm:.0f} NM fits in the {EPISODE_BUDGET_S:.0f} s "
                       f"budget at cruise -- it times out flying dead straight")
        elif d > 0.9 * reach_nm:
            out.append(f"aircraft {i + 1} needs {100 * d / reach_nm:.0f}% of the "
                       f"budget flying straight; any avoidance turn will time it out")
        lo, hi = ENVELOPE["goal_distance_nm"]
        if not lo <= d <= hi:
            out.append(f"aircraft {i + 1} flies {d:,.0f} NM, trained range "
                       f"{lo}-{hi} NM")
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            d = math.dist(agents[i]["start"], agents[j]["start"])
            if d < ENVELOPE["agent_separation_nm"]:
                out.append(f"aircraft {i + 1} and {j + 1} start {d:.1f} NM apart; "
                           f"every trained scenario starts them "
                           f"{ENVELOPE['agent_separation_nm']:.0f} NM or more apart")
    return out


def build_scenario(sector, obstacles, agents, intruders=()):
    ids = agent_callsigns(len(agents))
    return Scenario(
        center=CENTER,
        sector=[nm_to_latlon(p) for p in sector],
        obstacles=[Obstacle(vertices=[nm_to_latlon(p) for p in poly])
                   for poly in obstacles],
        agents=[AgentSpec(ac_id=ids[i],
                          start=nm_to_latlon(a["start"]),
                          goal=nm_to_latlon(a["goal"]),
                          heading=_bearing(a["start"], a["goal"]),
                          speed=AGENT_SPEED)
                for i, a in enumerate(agents)],
        intruder_routes=[Route(ac_id=f"AC{i + 1}", waypoints=[nm_to_latlon(p) for p in r["route"]],
                               speed=float(r["speed"]))
                         for i, r in enumerate(intruders)],
    )


def fly(sector, obstacles, agents, model=None, intruders=None):
    """Run one episode and return the trajectories and the scored metrics. Each track point is
    [lat, lon, heading, violation events so far]. One aircraft flies the single-agent env among
    scripted intruders: the given ones, or N_INTRUDERS new ones when none are given."""
    import bluesky as bs
    from atc_agent.ma_env import AtcZooEnv

    model = Path(model or MODEL)
    bundle = _policy(model)
    if len(agents) == 1 and not intruders:
        intruders = make_intruders(sector, obstacles, agents[0])
    intruders = intruders if len(agents) == 1 else []   # the MA env has no scripted traffic
    scenario = build_scenario(sector, obstacles, agents, intruders)
    if len(agents) == 1:   # the competition MA env needs 2+ aircraft; one aircraft flies the SA env
        from atc_agent.config import ReplayConfig
        env = bundle.make_env(replay_cfg=ReplayConfig(enabled=False, skip_doomed=False))
    else:
        env = AtcZooEnv(obs_cfg=bundle.obs_cfg, action_cfg=bundle.action_cfg,
                        n_agents=len(agents))
    try:
        env.unwrapped._fixed_scenario = scenario
        obs, _ = env.reset()
        if len(agents) == 1:
            return _fly_single(env, bundle, obs, scenario.agents[0].ac_id, sector, obstacles, agents,
                               model, intruders)
        ids = list(env.agents)
        tracks = {a: [] for a in ids}
        metrics, ev = {}, {a: 0 for a in ids}

        def sample():
            for a in ids:
                k = bs.traf.id2idx(a)
                if k >= 0:
                    tracks[a].append([round(float(bs.traf.lat[k]), 5),
                                      round(float(bs.traf.lon[k]), 5),
                                      round(float(bs.traf.hdg[k]), 1), ev[a]])

        sample()
        while env.agents:
            live = list(env.agents)
            # one call per aircraft, matching the official harness
            actions = {a: bundle.act(obs[a]) for a in live}
            obs, _, term, trunc, infos = env.step(actions)
            for a, i in infos.items():
                ev[a] = _events(i)
            sample()
            for a in list(infos):
                if term[a] or trunc[a]:
                    metrics[a] = {k: float(v) for k, v in infos[a].items()
                                  if isinstance(v, (int, float))}
    finally:
        env.close()

    return {
        "center": CENTER,
        "model": model.name,
        "dt": _dt(tracks, metrics),
        "tracks": tracks,
        "metrics": metrics,
        "warnings": check_envelope(sector, obstacles, agents),
    }


def _dt(tracks, metrics):
    """Simulated seconds per track point, for the page's clock."""
    n = max(len(t) for t in tracks.values()) - 1
    return round(max(m.get("flight_time", 0.0) for m in metrics.values()) / max(n, 1), 2) if metrics else 1.0


def _fly_single(env, bundle, obs, ac, sector, obstacles, agents, model, intruders):
    import bluesky as bs
    track, done, info = [], False, {}
    ids = list(env.unwrapped.intruder_ids)
    others = {i: [] for i in ids}     # scripted traffic; a track ends when BlueSky removes the aircraft
    while True:
        k = bs.traf.id2idx(ac)
        track.append([round(float(bs.traf.lat[k]), 5), round(float(bs.traf.lon[k]), 5),
                      round(float(bs.traf.hdg[k]), 1), _events(info)])
        for i in ids:
            j = bs.traf.id2idx(i)
            if j >= 0 and len(others[i]) == len(track) - 1:
                others[i].append([round(float(bs.traf.lat[j]), 5), round(float(bs.traf.lon[j]), 5),
                                  round(float(bs.traf.hdg[j]), 1)])
        if done:
            break
        obs, _, t, tr, info = env.step(bundle.act(obs)); done = t or tr
    metrics = {ac: {k: float(v) for k, v in info.items() if isinstance(v, (int, float))}}
    return {"center": CENTER, "model": model.name, "dt": _dt({ac: track}, metrics), "tracks": {ac: track},
            "metrics": metrics, "warnings": check_envelope(sector, obstacles, agents),
            "intruders": intruders, "intruder_tracks": others}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        payload = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(payload)))
        self._cors()
        self.end_headers()
        self.wfile.write(payload)

    def _cors(self):
        # the page opened as a local file (origin "null") may call this server; no other site may
        if self.headers.get("Origin") == "null":
            self.send_header("Access-Control-Allow-Origin", "null")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html"):   # hosts may append a query string
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path.startswith("/generate"):
            from urllib.parse import parse_qs, urlparse
            q = parse_qs(urlparse(self.path).query)
            seed = int(q.get("seed", ["1"])[0])
            n = max(1, min(10, int(q.get("agents", ["5"])[0])))
            try:
                self._send(200, json.dumps(generate(seed, n)))
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self._send(500, json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        elif self.path == "/envelope":
            self._send(200, json.dumps(ENVELOPE))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if self.path != "/run":
            return self._send(404, json.dumps({"error": "not found"}))
        n = int(self.headers.get("Content-Length", 0))
        if n > 1_000_000:
            return self._send(413, json.dumps({"error": "request too large"}))
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError as exc:
            return self._send(400, json.dumps({"error": f"bad JSON: {exc}"}))

        net = req.get("network")
        if net is not None and net not in NETWORKS:
            return self._send(400, json.dumps({"error": "network must be 'sa' or 'ma'"}))
        sector = req.get("sector") or []
        obstacles = req.get("obstacles") or []
        agents = req.get("agents") or []
        intruders = req.get("intruders") or None
        if intruders is not None and (len(intruders) > 20 or any(
                not isinstance(r, dict) or not 2 <= len(r.get("route") or []) <= 10
                or not 50 <= float(r.get("speed", 0)) <= 300 for r in intruders)):
            return self._send(400, json.dumps(
                {"error": "intruders: at most 20, each a route of 2-10 points and a speed of 50-300 m/s"}))
        if len(sector) < 3:
            return self._send(400, json.dumps(
                {"error": "the sector needs at least three points"}))
        if not agents:
            return self._send(400, json.dumps(
                {"error": "place at least one aircraft"}))
        if (len(agents) > 10 or len(obstacles) > 20
                or len(sector) > 64 or any(len(o) > 64 for o in obstacles)):
            return self._send(400, json.dumps(
                {"error": "too large: max 10 aircraft, 20 areas, 64 points per polygon"}))

        # BlueSky is a process-wide singleton: one episode at a time.
        with _lock:
            try:
                result = fly(sector, obstacles, agents, NETWORKS[net] if net else None, intruders)
            except Exception as exc:  # surface it in the page, not just the console
                import traceback
                traceback.print_exc()
                return self._send(500, json.dumps(
                    {"error": f"{type(exc).__name__}: {exc}"}))
        result["run_id"] = record_run(req, result)   # None if the disk write failed
        self._send(200, json.dumps(result))

    def log_message(self, fmt, *args):
        if "/run" in (args[0] if args else ""):
            sys.stderr.write(f"  {fmt % args}\n")


def main():
    global DEVICE, MODEL
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="auto",
                    help="torch device for the actor: auto, cuda, cuda:0, cpu")
    ap.add_argument("--model", default=str(MODEL),
                    help="network file (default: models/ma_final.pt)")
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"),
                    help="interface to listen on; 0.0.0.0 shares the studio with other "
                         "machines on your network (no login -- trusted networks only)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", PORT)))
    a = ap.parse_args()
    DEVICE = a.device
    MODEL = Path(a.model)
    if not MODEL.exists():
        raise SystemExit(f"missing checkpoint {MODEL}")

    if not PAGE.exists():
        raise SystemExit(f"missing {PAGE}")

    import torch
    resolved = ("cuda" if (a.device in ("auto", "cuda") and torch.cuda.is_available())
                else ("cpu" if a.device == "auto" else a.device))
    if resolved.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"--device {a.device} requested but torch reports no CUDA")
    name = torch.cuda.get_device_name(0) if resolved.startswith("cuda") else "CPU"
    DEVICE = resolved

    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"Scenario studio on http://localhost:{a.port}")
    if a.host not in ("127.0.0.1", "localhost"):
        import socket
        try:
            ip = socket.gethostbyname(socket.gethostname())
        except OSError:
            ip = "<this-machine-ip>"
        print(f"  shared: others on your network open http://{ip}:{a.port}  "
              f"(runs are queued, one at a time)")
    print(f"  device: {resolved}  ({name})")
    print(f"  policy: {MODEL.name} (submitted network), one call per aircraft")
    print("  the checkpoint loads on the first run, which takes a few seconds")
    print(f"  runs: each one saved in {RUNS_DIR}")
    start_run_upload()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
