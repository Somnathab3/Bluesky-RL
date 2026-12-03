# Running the evaluation notebook

`notebooks/evaluate_seeds.ipynb` flies the submitted networks (`models/ma_final.pt`, `models/sa_final.pt`) in BlueSky
and reports the official metrics. As shipped, it runs the official multi-agent protocol: the first 1000 episodes of
seed 42.

## 1. Install (once)

Python 3.11 is recommended. From the repository folder:

```bash
python3.11 -m venv .venv
source .venv/bin/activate                    # Windows: .venv\Scripts\activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu   # first: CPU torch (about 200 MB)
pip install -r requirements-eval.txt
pip install jupyterlab
```

Install torch first: `requirements-eval.txt` includes stable-baselines3, which otherwise pulls the latest CUDA build
of torch and about 2 GB of NVIDIA libraries. The notebook's first code cell has the same commands as comments, for
installing from inside Jupyter.
`requirements-lock.txt` pins every package of the original setup (Python 3.11.15, torch 2.11.0).
Evaluation runs on the CPU; no GPU is needed.

## 2. Run

```bash
jupyter lab notebooks/evaluate_seeds.ipynb
```

Then *Run All*. The notebook:

1. imports the evaluation code from `scripts/evaluate_seeds.py`;
2. flies every episode of the chosen seeds in BlueSky, in parallel worker processes, and writes one CSV per track and
   seed in the official layout to `runs/notebook/`;
3. shows the official metrics per seed and what the non-clean flights did;
4. optionally records a GIF of chosen episodes, with a table of every flight in them.

Run time: about 15 minutes for the 1000 multi-agent episodes on 16 CPU threads, about an hour on 4.

## 3. What to change

Only the settings cell (section 1 of the notebook):

| Setting | Default | Change it to |
|---|---|---|
| `SEEDS` | `[42]` | other scenario seeds, e.g. `[7, 2024]`, or several at once |
| `EPISODES` | `1000` (official) | fewer for a quick run, e.g. `100` or `10` |
| `TRACKS` | `["ma"]` | `["sa"]` for the single-agent network, `["ma", "sa"]` for both |
| `WORKERS` | all CPU threads | fewer if the machine is shared |
| `REUSE` | `True` | `False` to fly again instead of reading CSVs already in `runs/notebook/` |
| `MAKE_GIFS`, `GIFS` | `True`, `[("ma", 42, 0)]` | `False` to skip, or other `(track, seed, episode)` entries |
| `OUT` | `runs/notebook` | another output folder |

## 4. Without the notebook

```bash
python -m scripts.evaluate_competition --env ma --seed 42 --episodes 1000      # official runner, sequential
python scripts/evaluate_seeds.py --env ma --seeds 42 --episodes 1000 --workers 16 --out runs/seeds   # parallel
```

`results/official_ma_seed42.csv` and `results/official_sa_seed42.csv` are the per-flight files we submitted.
CSVs written on another machine can differ from them in line endings and in the last digit of `total_reward`
(our training reward, not a competition metric); the official metrics are identical.
