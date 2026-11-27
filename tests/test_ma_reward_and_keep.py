import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from atc_agent.config import RewardConfig
from atc_agent.ctde import CTDETrainer
from atc_agent.fastsim import FastSim
from atc_agent.reward import RewardTracker


def test_replica_reward_equals_bluesky_side_reward():
    """The vectorised training reward against the per-aircraft BlueSky-side one on random states."""
    rng = np.random.default_rng(0); rc = RewardConfig(); T = lambda v: torch.tensor([float(v)])
    ctx = lambda o, s, t, g: NS(goal_dist_nm=g, ahead=dict(obstacle=o, sector=s, traffic=t), obstacle_clear_each=np.array([o, o + 1]),
                                sector_clear=s, traffic_sep_min=t)
    keys = ("intrusion_events", "intrusion_time", "restricted_area_events", "time_in_restricted_area", "sector_exit_events", "time_outside_sector")
    short = ("intr_ev", "intr_t", "rest_ev", "rest_t", "sec_ev", "sec_t")
    for _ in range(300):
        a, b = rng.uniform(-3, 8, 4), rng.uniform(-3, 8, 4); a[3] += 10; b[3] += 10
        now = float(rng.choice([10, 500, 3000])); reached = bool(rng.random() < .3); off = float(rng.uniform(-1, 1))
        v = np.array([rng.integers(0, 2), rng.integers(0, 10)] * 3, float)
        tk = RewardTracker(rc); tk.reset(ctx(*a)); phi0 = tk.prev_potential
        zero = dict.fromkeys(keys, 0.0) | dict(waypoint_reached=0, flight_time=0)
        want, _ = tk.step(zero | dict(zip(keys, v)) | dict(waypoint_reached=int(reached), flight_time=now), zero, ctx(*b), 3000.0, 10.0, off)
        c = dict(gd=T(b[3]), a_obs=T(b[0]), a_sec=T(b[1]), a_traf=T(b[2]), obs_now=torch.tensor([[b[0], b[0] + 1]]).float(), sec_now=T(b[1]), sep_min=T(b[2]))
        s = NS(rc=rc, _ctx=c, reached=torch.tensor([reached]), t=T(now), prev_goal_d=T(a[3]), prev_phi=T(phi0), ac=NS(action_frequency=10),
               off_frac=T(off), ep_viol=torch.tensor([False]), **{"m_" + k: T(x) for k, x in zip(short, v)})
        got, _ = FastSim.reward(s, {k: T(0) for k in short} | {"reached": torch.tensor([False])})
        assert abs(float(got) - want) < 1e-4 * max(1.0, abs(want)), (float(got), want)


def test_keep_loss_is_zero_only_when_the_recorded_action_wins_by_the_margin():
    t = CTDETrainer.__new__(CTDETrainer); t.dev = torch.device("cpu"); t.nA = 4; t.demo_b = 16; t.demo_m = 0.5
    t.demo = {"x": torch.zeros(8, 1)}; t.demo_act = torch.full((8,), 2); t.demo_hard = torch.arange(3)
    for top, want in ((1.0, 0.0), (0.2, 0.3), (-1.0, 1.5)):
        t.model = NS(logits=lambda o, top=top: torch.tensor([0., 0., top, 0.]).repeat(len(o["x"]), 1))
        assert abs(float(t.keep_loss()) - want) < 1e-5
