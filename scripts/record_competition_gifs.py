"""
Record GIFs of the competition environments, flown by the atc_v2 student policy.

Runs headless (no window) and captures rgb_array frames, so it works over SSH
or in CI. By default it regenerates the two GIFs embedded in the docs:

    docs/media/sa_reel.gif   (single-agent, StudentPolicy models/sa_final.pt)
    docs/media/ma_reel.gif   (multi-agent, StudentPolicy models/ma_final.pt, one shared network)

It also doubles as the tool to produce a competition submission reel:

    python -m scripts.record_competition_gifs --env sa --seeds 1 2 3 4 5 \\
        --out docs/media/sa_reel.gif
    python -m scripts.record_competition_gifs --env ma --seeds 1 2 3 4 6 \\
        --out docs/media/ma_reel.gif

The single-agent env is AtcEnv (atc_agent.env) with replay and doomed-scenario
filtering disabled, so env.reset(seed) seeds np_random and then draws the
scenario exactly as the official generator would. The multi-agent env is
AtcZooEnv (atc_agent.ma_env), a thin observation/action wrapper over the
competition's CompetitionZooEnv; every aircraft is flown by the single-agent
network on its own observation.

After each scenario the final info dict is summarised (clean = waypoint
reached with 0 intrusion, restricted-area and sector-exit events).

Pass --neutral for a zero-action diagnostic reel instead of the trained
policy (never used automatically). Pass --model to record a different
student checkpoint.

Run as a module from the repo root (like the other scripts/ files):

    python -m scripts.record_competition_gifs
    python -m scripts.record_competition_gifs --env ma --seeds 7 --out my_ma.gif
"""

import argparse
import os

# Force pygame's headless "dummy" video backend so no window opens (works over
# SSH / in CI). setdefault => you can still override SDL_VIDEODRIVER yourself.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np                                  # noqa: E402
from PIL import Image                                # noqa: E402


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODELS = {"sa": os.path.join(REPO_ROOT, "models", "sa_final.pt"),   # the submitted network per track
                  "ma": os.path.join(REPO_ROOT, "models", "ma_final.pt")}
DEFAULT_SA_GIF = os.path.join(REPO_ROOT, "docs", "media", "sa_reel.gif")
DEFAULT_MA_GIF = os.path.join(REPO_ROOT, "docs", "media", "ma_reel.gif")

EVENT_KEYS = ("intrusion_events", "restricted_area_events", "sector_exit_events")


def load_policy(model_path=None, env_kind="sa"):
    """Load the StudentPolicy (CPU). Its obs/action configs define both envs."""
    from atc_agent.student import StudentPolicy

    model_path = model_path or DEFAULT_MODELS[env_kind]
    if not os.path.exists(model_path):
        raise SystemExit(f"\nmodel not found: {model_path}\n\nPass --model <path> to record a "
                         f"different checkpoint.")
    print(f"Recording student policy from {model_path}")
    return StudentPolicy(model_path, device="cpu")


def outcome(info):
    """'clean', or a short description of what went wrong, from a final info dict."""
    bad = [f"{k[:-len('_events')]}={int(info.get(k, 0))}" for k in EVENT_KEYS
           if info.get(k, 0) > 0]
    if not info.get("waypoint_reached", False):
        bad.insert(0, "waypoint NOT reached")
    return "clean" if not bad else ", ".join(bad)


def counts(infos):
    """Violation events so far, summed over the given per-aircraft info dicts."""
    return tuple(sum(int(i.get(k, 0) or 0) for i in infos) for k in EVENT_KEYS)


def tracker(c):
    """Bottom-left overlay text for event counts c = (intrusions, area, sector)."""
    head = "Violations so far: none" if not any(c) else "Violations so far:"
    return [head, f"Intrusions {c[0]}  |  Area {c[1]}  |  Sector exits {c[2]}"], any(c)


def rollout_single_agent(seed, pol, neutral=False, max_steps=400, title=""):
    """Collect rgb_array frames for one single-agent episode with the student's
    exact observation/action stack (AtcEnv, replay and doomed filtering off)."""
    from atc_agent.config import ReplayConfig

    env = pol.make_env(render_mode="rgb_array",
                       replay_cfg=ReplayConfig(enabled=False, skip_doomed=False))
    frames, labels = [], []
    obs, info = env.reset(seed=seed)
    frames.append(env.render()); labels.append((title, *tracker((0, 0, 0))))
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated) and steps < max_steps:
        action = np.zeros(2, dtype=np.float32) if neutral else pol.act(obs)
        obs, _, terminated, truncated, info = env.step(action)
        frames.append(env.render()); labels.append((title, *tracker(counts([info]))))
        steps += 1
    env.close()
    result = outcome(info)
    print(f"  sa seed {seed}: {steps} decisions, {result}")
    return frames, labels, {"seed": seed, "steps": steps, "outcome": result, "clean": result == "clean"}


def rollout_multi_agent(seed, pol, n_agents=10, neutral=False, max_steps=400, title=""):
    """Collect rgb_array frames for one multi-agent episode: AtcZooEnv, each
    aircraft flown by the shared network (default models/ma_final.pt) on its own observation."""
    from atc_agent.ma_env import AtcZooEnv

    env = AtcZooEnv(obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg,
                    n_agents=n_agents, render_mode="rgb_array")
    frames, labels = [], []
    observations, infos = env.reset(seed=seed)
    final = dict(infos)
    frames.append(env.render()); labels.append((title, *tracker((0, 0, 0))))
    steps = 0
    while env.agents and steps < max_steps:
        ids = list(env.agents)
        if neutral:
            actions = {a: np.zeros(2, dtype=np.float32) for a in ids}
        else:
            batch = {k: np.stack([observations[a][k] for a in ids]) for k in observations[ids[0]]}
            acts = pol.act(batch)
            actions = {a: acts[i] for i, a in enumerate(ids)}
        observations, _, _, _, infos = env.step(actions)
        final.update(infos)
        frames.append(env.render()); labels.append((title, *tracker(counts(final.values()))))
        steps += 1
    env.close()
    per_agent = {a: outcome(i) for a, i in final.items()}
    n_clean = sum(v == "clean" for v in per_agent.values())
    print(f"  ma seed {seed}: {steps} decisions, {n_clean}/{len(per_agent)} aircraft clean")
    for a, r in per_agent.items():
        if r != "clean":
            print(f"      {a}: {r}")
    return frames, labels, {"seed": seed, "steps": steps, "clean_agents": n_clean,
                    "n_agents": len(per_agent), "agents": per_agent}


def _font(px):
    from PIL import ImageFont
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            pass
    return ImageFont.load_default()


def annotate(img, label):
    """Top: track, seed and episode. Bottom left: running violation tracker (red once any event occurs)."""
    from PIL import ImageDraw
    title, lines, bad = label
    d = ImageDraw.Draw(img, "RGBA"); w, h = img.size; f = _font(max(11, w // 45)); pad = 6
    tw = d.textlength(title, font=f); th = f.size + 2 * pad
    d.rectangle([0, 0, w, th], fill=(15, 15, 15, 190))
    d.text(((w - tw) / 2, pad - 1), title, font=f, fill=(255, 255, 255, 255))
    bw = max(d.textlength(t, font=f) for t in lines) + 2 * pad; bh = len(lines) * (f.size + 3) + 2 * pad
    d.rectangle([4, h - bh - 4, 4 + bw, h - 4], fill=(15, 15, 15, 190),
                outline=(220, 60, 50, 255) if bad else (60, 170, 90, 255), width=2)
    for k, t in enumerate(lines):
        d.text((4 + pad, h - bh - 4 + pad + k * (f.size + 3)), t, font=f,
               fill=(255, 120, 110, 255) if bad else (150, 230, 170, 255))
    return img


def record_stream(env_kind, seed, episodes, pol, n_agents=10, track=""):
    """Frames of chosen episodes of the official stream: reset(seed) once, then reset() per episode, and every
    episode is flown, as in scripts/evaluate_official.py. Skipping the flights in between reproduces the scenario
    but not the flight, so each recorded episode is also checked against the submitted results file."""
    import csv
    from scripts.evaluate_official import scenario_hash
    from atc_agent.config import ReplayConfig
    ref = {}
    for r in csv.DictReader(open(os.path.join(REPO_ROOT, "results", f"official_{env_kind}_seed{seed}.csv"))):
        ref.setdefault(int(r["episode"]), {})[r["agent_id"]] = r
    if env_kind == "sa":
        env = pol.make_env(render_mode="rgb_array", replay_cfg=ReplayConfig(enabled=False, skip_doomed=False))
    else:
        from atc_agent.ma_env import AtcZooEnv
        env = AtcZooEnv(obs_cfg=pol.obs_cfg, action_cfg=pol.action_cfg, n_agents=n_agents, render_mode="rgb_array")
    want = set(episodes); got = {}
    for ep in range(max(episodes) + 1):
        obs, info = env.reset(seed=seed if ep == 0 else None)
        rec = ep in want
        title = f"{track}  |  seed {seed}, episode {ep}  |  {episodes.index(ep) + 1} of {len(episodes)}" if rec else ""
        frames, labels = ([env.render()], [(title, *tracker((0, 0, 0)))]) if rec else ([], [])
        if env_kind == "sa":
            assert scenario_hash(env) == ref[ep]["KL001"]["scenario_hash"]
            done = False
            while not done:
                obs, _, t, tr, info = env.step(pol.act(obs)); done = t or tr
                if rec:
                    frames.append(env.render()); labels.append((title, *tracker(counts([info]))))
            final = {"KL001": info}
        else:
            assert scenario_hash(env) == next(iter(ref[ep].values()))["scenario_hash"]
            final = dict(info)
            while env.agents:
                ids = list(env.agents)
                batch = {k: np.stack([obs[a][k] for a in ids]) for k in obs[ids[0]]}
                acts = pol.act(batch)
                obs, _, _, _, info = env.step({a: acts[i] for i, a in enumerate(ids)})
                final.update(info)
                if rec:
                    frames.append(env.render()); labels.append((title, *tracker(counts(final.values()))))
        if rec:
            for a, i in final.items():         # the recorded flight must be the submitted one
                r = ref[ep][a]
                assert float(i["flight_time"]) == float(r["flight_time"]) and all(
                    int(i.get(k, 0)) == int(float(r[k])) for k in EVENT_KEYS), f"episode {ep} {a} differs from results file"
            res = {a: outcome(i) for a, i in final.items()}
            n = sum(v == "clean" for v in res.values())
            print(f"  {env_kind} seed {seed} episode {ep}: {len(frames) - 1} decisions, {n}/{len(res)} clean, matches the results file")
            got[ep] = (frames, labels, res)
    env.close()
    return [got[e] for e in episodes]


def save_gif(frames, out_path, size=640, max_frames=200, duration=200, labels=None):
    """Downscale, subsample and encode frames as a looping GIF.

    Defaults are tuned for a reel a reviewer can actually read: 640 px so
    callsigns and restricted-area outlines survive, and 200 ms per frame (5 fps)
    because at the 10 s agent decision interval a faster reel turns a whole
    manoeuvre into two or three frames.
    """
    if not frames:
        raise ValueError("no frames to save")
    if len(frames) > max_frames:                    # keep the file manageable
        stride = int(np.ceil(len(frames) / max_frames))
        frames = frames[::stride]
        labels = labels[::stride] if labels else labels
    images = [Image.fromarray(f).resize((size, size), Image.LANCZOS) for f in frames]
    if labels:
        images = [annotate(im.convert("RGB"), lab) for im, lab in zip(images, labels)]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    images[0].save(out_path, save_all=True, append_images=images[1:],
                   loop=0, duration=duration, optimize=True)
    mb = os.path.getsize(out_path) / 1e6
    print(f"wrote {out_path}  ({len(images)} frames, {size}px, {duration}ms/frame, {mb:.1f} MB)")


def record(env_kind, seeds, out_path, n_agents=10, model_path=None, neutral=False, episodes=None, **gif_kwargs):
    """Record one or more scenarios (concatenated) into a single GIF."""
    import torch
    torch.set_num_threads(1)                        # stay light next to training jobs
    pol = load_policy(model_path, env_kind)
    frames, labels, results = [], [], []
    track = "Single agent" if env_kind == "sa" else f"Multi agent ({n_agents} aircraft)"
    if episodes:
        for f, lab, r in record_stream(env_kind, seeds[0], list(episodes), pol, n_agents=n_agents, track=track):
            frames += f; labels += lab; results.append(r)
        save_gif(frames, out_path, labels=labels, **gif_kwargs)
        return results
    for k, seed in enumerate(seeds, 1):
        title = f"{track}  |  seed {seed}  |  episode {k} of {len(seeds)}"
        if env_kind == "sa":
            f, lab, r = rollout_single_agent(seed, pol, neutral=neutral, title=title)
        else:
            f, lab, r = rollout_multi_agent(seed, pol, n_agents=n_agents, neutral=neutral, title=title)
        frames += f; labels += lab
        results.append(r)
    save_gif(frames, out_path, labels=labels, **gif_kwargs)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", choices=["sa", "ma", "both"], default="both",
                        help="single-agent, multi-agent, or both doc GIFs (default: both)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="scenario seed(s) to record (concatenated into one GIF)")
    parser.add_argument("--n-agents", type=int, default=10,
                        help="agents for the multi-agent env (competition config: 10)")
    parser.add_argument("--out", default=None, help="output GIF path (single --env only)")
    parser.add_argument("--episodes", type=int, nargs="+", default=None,
                        help="episodes of the official stream of --seeds (one seed, e.g. 42), checked against the "
                             "submitted results file")
    parser.add_argument("--model", default=None,
                        help="path to a student checkpoint (default: models/sa_final.pt for sa, models/ma_final.pt for ma)")
    parser.add_argument("--neutral", action="store_true",
                        help="diagnostic fly-straight reel instead of the trained policy")
    parser.add_argument("--size", type=int, default=640,
                        help="output GIF edge length in pixels (default: 640)")
    parser.add_argument("--duration", type=int, default=200,
                        help="milliseconds per frame; higher is slower (default: 200)")
    parser.add_argument("--max-frames", type=int, default=200,
                        help="frame cap before subsampling (default: 200)")
    args = parser.parse_args()
    gif_kw = dict(size=args.size, max_frames=args.max_frames, duration=args.duration)

    if args.env == "both":
        if args.out is not None:
            parser.error("--out requires a single --env (sa or ma)")
        record("sa", args.seeds or [1, 2, 3, 4, 5], DEFAULT_SA_GIF, model_path=args.model,
               neutral=args.neutral, **gif_kw)
        record("ma", args.seeds or [1, 2, 3, 4, 6], DEFAULT_MA_GIF,   # seed 5 has an intrusion: reels show clean episodes
               n_agents=args.n_agents, model_path=args.model, neutral=args.neutral,
               **gif_kw)
    else:
        default_out = DEFAULT_SA_GIF if args.env == "sa" else DEFAULT_MA_GIF
        if args.episodes and (not args.seeds or len(args.seeds) != 1):
            parser.error("--episodes needs exactly one --seeds value (the stream seed, e.g. 42)")
        record(args.env, args.seeds or [1], args.out or default_out,
               n_agents=args.n_agents, model_path=args.model, neutral=args.neutral,
               episodes=args.episodes, **gif_kw)


if __name__ == "__main__":
    main()
