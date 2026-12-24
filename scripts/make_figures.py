"""Learning-curve CSVs for the report figures (pgfplots reads them directly).

For every reward (agents/<writer>__<reward>__s<seed>, baselines/reference_s<seed>) the seeds are
combined step by step:
  <group>_eval.csv   step, mean, lo, hi, n_seeds   success (%) on the fixed evaluation episodes;
                     mean over seeds, band = min..max over seeds (no smoothing)
  <group>_train.csv  step, mean, lo, hi            success (%) of training episodes in windows of
                     `--window` steps (default 5k = 100 episodes), same seed aggregation

    python scripts/make_figures.py --run pilot_her --out ../deliverable-reports/term-report/latex/data/pilot
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--window", type=int, default=5000)
a = ap.parse_args()
run = Path(__file__).resolve().parents[1] / "runs" / a.run
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def group_of(d: Path):
    m = re.fullmatch(r"(?:.+__)?(.+?)(?:__|_)s(\d+)", d.name)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def combine(frames, col):
    df = pd.concat(frames, keys=range(len(frames)), names=["seed"]).reset_index(level=0)
    g = df.groupby("step")[col]
    res = pd.DataFrame({"mean": g.mean(), "lo": g.min(), "hi": g.max(), "n_seeds": g.count()}) * [100, 100, 100, 1]
    return res.round(1).reset_index()


groups = {}
for d in sorted(p for p in run.glob("*/*") if (p / "curve.csv").exists()):
    g, s = group_of(d)
    if g:
        groups.setdefault(g, []).append(d)

for g, dirs in groups.items():
    ev = [pd.read_csv(d / "curve.csv") for d in dirs]
    combine(ev, "success_rate").to_csv(out / f"{g}_eval.csv", index=False)
    tr = []
    for d in dirs:
        if (d / "train_episodes.csv").exists():
            t = pd.read_csv(d / "train_episodes.csv")
            t["step"] = (t.step - 1) // a.window * a.window + a.window   # window end
            tr.append(t.groupby("step", as_index=False).success.mean())
    if tr:
        combine(tr, "success").drop(columns="n_seeds").to_csv(out / f"{g}_train.csv", index=False)
    print(f"{g}: {len(dirs)} seeds")
print(f"written to {out}")
