"""Receding-horizon search controller (MPC) over the same forecast the policy sees.

DIAGNOSTIC AND TEACHER ONLY. COMPETITION.md excludes "a pure search /
optimizer" as the submitted solution, so this controller is never the entry.
It answers two questions: what is the fan's information worth when acted on
exhaustively (an upper bound on the policy), and, if that bound is high, it
can supply demonstrations for a behaviour-cloned warm start that RL then
fine-tunes.

At every decision it enumerates heading offsets relative to the goal bearing
and three speed targets, projects the ownship under the measured turn
dynamics and the intruders along their scripted routes over 90 s, and picks
the candidate with the lowest cost:

    cost = violation (any predicted clearance < 0, earlier windows weigh more)
         + margin shortfall below a buffer on each channel
         + goal distance at the end of the horizon
         + a commitment cost for reversing the side of an active detour
         + a small cost on speed deviation
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym

from .config import ActionConfig, ObsConfig
from .forecast import ClearanceFan, predict_intruder_tracks
from .observation import AHEAD_S


class MPCController:
    def __init__(self, obs_cfg: ObsConfig | None = None, action_cfg: ActionConfig | None = None,
                 offsets_deg=None, speeds=(-1.0, 0.0, 1.0), horizon_windows=None,
                 w_violation=100.0, w_margin=4.0, w_goal=1.0, w_commit=1.5, w_speed=0.15,
                 buffers_nm=(1.5, 1.5, 2.0)):
        self.obs_cfg = obs_cfg or ObsConfig()
        self.action_cfg = action_cfg or ActionConfig()
        self.offsets = np.asarray(offsets_deg if offsets_deg is not None
                                  else np.arange(-150.0, 150.1, 15.0))
        self.speeds = tuple(speeds)
        windows = horizon_windows or ((0.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 60.0), (60.0, 90.0))
        self.fan = ClearanceFan(windows, self.obs_cfg.fan_dt_s)
        self.window_weight = np.linspace(5.0, 1.0, len(windows))
        self.w_violation, self.w_margin, self.w_goal = w_violation, w_margin, w_goal
        self.w_commit, self.w_speed = w_commit, w_speed
        self.buffers = buffers_nm
        self.prev_offset = 0.0

    def reset(self):
        self.prev_offset = 0.0

    def _speed_ms(self, s):
        ac = self.action_cfg
        return ac.v_nominal_ms + s * ((ac.v_max_ms - ac.v_nominal_ms) if s >= 0 else (ac.v_nominal_ms - ac.v_min_ms))

    def act(self, env):
        env = getattr(env, "unwrapped", env)
        ctx = env._ctx
        hz = env._hazards()
        if ctx.intr_tracks.shape[1] >= self.fan.n_samples:
            tracks = ctx.intr_tracks[:, :self.fan.n_samples]
        else:   # longer horizon than the observation forecasts: walk the routes further
            tracks = predict_intruder_tracks(ctx.intr_x, ctx.intr_y, ctx.intr_hdg, ctx.intr_gs,
                                             ctx.intr_routes, self.fan.n_samples, self.obs_cfg.fan_dt_s)
        targets = (ctx.goal_bearing + self.offsets) % 360.0
        best = (np.inf, 0.0, 0.0)
        gx, gy = ctx.goal_x, ctx.goal_y
        reuse = (ctx.rich is not None and len(self.offsets) == len(self.obs_cfg.rich_offsets_deg)
                 and np.allclose(self.offsets, self.obs_cfg.rich_offsets_deg)
                 and tuple(map(tuple, self.fan.windows)) == tuple(map(tuple, self.obs_cfg.rich_windows_s)))
        for s in self.speeds:
            tas = self._speed_ms(s)
            f = ctx.rich[s] if (reuse and s in ctx.rich) else self.fan(hz, ctx.x, ctx.y, ctx.hdg, tas, targets, tracks)
            cost = np.zeros(len(self.offsets))
            for ch, buf in zip(("obstacle", "sector", "traffic"), self.buffers):
                c = f[ch]                                              # (K, W) NM
                cost += self.w_violation * ((c < 0.0) * self.window_weight).sum(axis=1)
                cost += self.w_margin * (np.clip(1.0 - c / buf, 0.0, 1.0) * self.window_weight / self.window_weight.sum()).sum(axis=1)
            d_end = np.hypot(f["xs"][:, -1] - gx, f["ys"][:, -1] - gy)
            cost += self.w_goal * d_end / 10.0
            reversal = (np.sign(self.offsets) != np.sign(self.prev_offset)) & (np.abs(self.offsets) > 20) & (abs(self.prev_offset) > 20)
            cost += self.w_commit * reversal
            cost += self.w_speed * abs(s)
            k = int(np.argmin(cost))
            if cost[k] < best[0]:
                best = (float(cost[k]), float(self.offsets[k]), float(s))
        _, off, s = best
        self.prev_offset = off
        frac = np.clip(off / self.action_cfg.residual_deg, -1.0, 1.0)
        a_hdg = float(np.sign(frac) * abs(frac) ** (1.0 / self.action_cfg.residual_exponent))
        return np.array([a_hdg, s], dtype=np.float32), off


class MPCActionEnv(gym.Wrapper):
    """Replaces whatever action is passed to step() with the MPC's choice."""

    def __init__(self, env, controller: MPCController | None = None):
        super().__init__(env)
        self.controller = controller or MPCController(env.unwrapped.obs_cfg, env.unwrapped.action_cfg)

    def reset(self, **kwargs):
        self.controller.reset()
        return self.env.reset(**kwargs)

    def step(self, action):
        a, _ = self.controller.act(self.env)
        return self.env.step(a)


class MPCPolicyShim:
    """Looks like atc_agent.policy.Policy to the evaluation harness."""

    def __init__(self, obs_cfg=None, action_cfg=None, reward_cfg=None, params=None):
        self.obs_cfg = obs_cfg or ObsConfig()
        self.action_cfg = action_cfg or ActionConfig()
        self.reward_cfg = reward_cfg
        self.params = dict(params or {})

    def make_env(self, **kwargs):
        from .env import make_env
        kwargs.setdefault("obs_cfg", self.obs_cfg)
        kwargs.setdefault("action_cfg", self.action_cfg)
        env = make_env(**kwargs)
        return MPCActionEnv(env, MPCController(env.obs_cfg, env.action_cfg, **self.params))

    def act(self, obs):
        n = obs["own"].shape[0] if obs["own"].ndim == 2 else 1
        return np.zeros((n, 2), dtype=np.float32)
