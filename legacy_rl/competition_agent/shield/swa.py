"""Stochastic Weight Averaging over TQC checkpoints.

Rationale. Across 29 pinned seed-42 evaluations, 427 episodes are clean in
EVERY checkpoint, 239 in none, and 106 flicker -- solved by a minority of
checkpoints and missed by the rest. Median solve-rate among the recoverable
set is 0.00. That pattern says the remaining loss is behavioural variance
rather than missing capability, and weight averaging attacks variance directly.

Preconditions, both verified for the C4 run:
  * ``norm_obs=False`` on every VecNormalize, so observation normalisation is
    an identity transform and cannot mismatch an averaged actor.
  * Relative weight distance between C4@100k and its siblings is at most
    0.0027, i.e. all checkpoints sit in one basin. Averaging across basins
    (for example mixing C3 and C4.1 phases) is NOT expected to work and is not
    what this module is for.

This stays a single RL-produced policy -- no search, no hand-tuned controller
in the action path -- so it is inside the competition rules in a way the
inference shield is not.
"""

from __future__ import annotations

import argparse
import io
import shutil
import zipfile
from pathlib import Path

import torch


def _read_policy(path: Path):
    with zipfile.ZipFile(path) as z:
        with z.open("policy.pth") as f:
            return torch.load(io.BytesIO(f.read()), map_location="cpu", weights_only=False)


def average_policies(paths, weights=None):
    """Uniform (or weighted) mean of every float tensor in policy.pth.

    Non-float entries (counters, integer buffers) are taken from the first
    checkpoint unchanged -- averaging them is meaningless and can corrupt them.
    """
    states = [_read_policy(Path(p)) for p in paths]
    if weights is None:
        weights = [1.0 / len(states)] * len(states)
    total = sum(weights)
    weights = [w / total for w in weights]

    out = {}
    for key, value in states[0].items():
        if torch.is_tensor(value) and value.is_floating_point():
            acc = torch.zeros_like(value, dtype=torch.float64)
            for w, s in zip(weights, states):
                acc += w * s[key].to(torch.float64)
            out[key] = acc.to(value.dtype)
        else:
            out[key] = value
    return out


def write_averaged_checkpoint(source_zip: Path, state, dest_zip: Path):
    """Clone ``source_zip`` and swap in the averaged policy.pth.

    Everything else (hyperparameters, spaces, SB3 version metadata) is copied
    byte-for-byte from the source so the result loads through the normal
    ``TQC.load`` path with no special casing.
    """
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(state, buf)
    payload = buf.getvalue()

    with zipfile.ZipFile(source_zip) as zin, \
         zipfile.ZipFile(dest_zip, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = payload if item.filename == "policy.pth" else zin.read(item.filename)
            zout.writestr(item, data)
    return dest_zip


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--source", help="zip to clone metadata from (default: first checkpoint)")
    p.add_argument("--vecnorm", help="vecnorm .pkl to copy alongside the output")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    source = Path(args.source or args.checkpoints[0])
    state = average_policies(args.checkpoints)
    out = write_averaged_checkpoint(source, state, Path(args.out))
    print(f"averaged {len(args.checkpoints)} checkpoints -> {out}")
    for c in args.checkpoints:
        print(f"    {c}")
    if args.vecnorm:
        dest = Path(args.out).with_name(Path(args.out).stem + "_vecnorm.pkl")
        shutil.copyfile(args.vecnorm, dest)
        print(f"vecnorm -> {dest}")


if __name__ == "__main__":
    main()
