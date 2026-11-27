"""Merge BlueSky-recorded multi-agent demonstrations: per episode, every decision from the source chosen by
select_ma_demo_source.py. Writes one npz in finetune_demonstrations.py's format (obs_*, act, scenario = flight id).

    python scripts/merge_ma_demos.py --source runs/demos/ma_bs_source2.csv         --stems dft=runs/demos/ma_bs_dft student=runs/demos/ma_bs_student teacher=runs/demos/ma_bs_teacher --out runs/demos/ma_bs_best2.npz
"""
import argparse, glob
import numpy as np, pandas as pd

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--source", default="runs/demos/ma_bs_source.csv")
    p.add_argument("--stems", nargs="*", default=["teacher=runs/demos/ma_bs_teacher", "student=runs/demos/ma_bs_student"])
    p.add_argument("--out", default="runs/demos/ma_bs_best.npz")
    a = p.parse_args()
    src = pd.read_csv(a.source, index_col=0).iloc[:, 0]
    parts = {}
    for item in a.stems:
        name, stem = item.split("=", 1)
        want = list(src.index[src == name])
        for f in sorted(glob.glob(f"{stem}_w*.npz")):
            z = np.load(f); keep = np.isin(z["flight"] // 10, want)
            for k in z.files:
                if k.startswith("obs_") or k in ("act", "flight"):
                    parts.setdefault(k, []).append(z[k][keep])
    pack = {k: np.concatenate(v) for k, v in parts.items()}
    pack["scenario"] = pack.pop("flight")
    np.savez(a.out, **pack)
    print(f"saved {a.out}: {len(pack['act']):,} decisions from {len(np.unique(pack['scenario'] // 10))} episodes; per source {src.value_counts().to_dict()}")
