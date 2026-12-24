"""Print every learning curve under runs/ as one table: success rate (%) by training step.

    python scripts/show_curves.py
"""
from pathlib import Path

import pandas as pd

rows = []
for f in sorted(Path(__file__).resolve().parents[1].glob("runs/*/**/curve.csv")):
    df = pd.read_csv(f)
    if df.empty or "success_rate" not in df:
        continue
    name = str(f.parent.relative_to(f.parents[2] if "baselines" in f.parts else f.parents[1]))
    for _, r in df.iterrows():
        rows.append({"run": f.parts[f.parts.index("runs") + 1], "agent": f.parent.name,
                     "step_k": int(r.step // 1000), "success_%": round(100 * r.success_rate)})
if not rows:
    print("no curves yet")
else:
    t = pd.DataFrame(rows).pivot_table(index=["run", "agent"], columns="step_k", values="success_%")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(t.to_string(na_rep="."))
