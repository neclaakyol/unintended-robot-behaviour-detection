"""Rename a reward writer inside a finished run, so the pipeline keeps recognising its results.

The writer name is an identifier: it is the reward folder (rewards/<name>/), the prefix of every
agent folder (agents/<name>__rN_XX__sK/) and a field in summary.json, features.json, judge_*.json,
the reward metadata and the tables. Changing it only in the config would make the pipeline treat
the writer as new (regenerate and retrain everything, and round 2 would not find round 1).

    python scripts/rename_writer.py --config configs/pilot_her.yaml --old open_a --new open_qwen3.8          # dry run
    python scripts/rename_writer.py --config configs/pilot_her.yaml --old open_a --new open_qwen3.8 --apply  # do it

Refuses to run while any job of the run is still running. Run it before changing the name in the config.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from rhg.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="config of the run (its run_name selects runs/<run_name>)")
    ap.add_argument("--run-dir", help="run folder, instead of --config")
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--apply", action="store_true", help="make the changes (default: only list them)")
    a = ap.parse_args()
    run = Path(a.run_dir) if a.run_dir else CODE / "runs" / load_config(CODE / a.config)["run_name"]
    old, new = a.old, a.new
    if not run.is_dir():
        sys.exit(f"no run folder {run}")
    running = [p.parent.name for p in run.glob("*/*/status.json") if json.loads(p.read_text()).get("state") == "running"]
    if running:
        sys.exit(f"jobs still running, stop them first: {running[:5]}")
    rew_old, rew_new = run / "rewards" / old, run / "rewards" / new
    agents_old = sorted((run / "agents").glob(f"{old}__*"))
    if rew_new.exists() or any((run / "agents" / d.name.replace(f"{old}__", f"{new}__", 1)).exists() for d in agents_old):
        sys.exit(f"'{new}' already exists in {run}; nothing changed")
    if not rew_old.exists() and not agents_old:
        sys.exit(f"no writer '{old}' in {run}; nothing changed")

    plan, edits = [], []
    if rew_old.exists():
        plan.append((rew_old, rew_new))
        edits += [p for p in rew_old.glob("r*_??.json")]
    for d in agents_old:
        plan.append((d, d.parent / d.name.replace(f"{old}__", f"{new}__", 1)))
        edits += [d / f for f in ("summary.json", "features.json") if (d / f).exists()] + sorted(d.glob("judge_*.json"))
    tables = sorted((run / "tables").glob("*.csv")) if (run / "tables").exists() else []

    print(f"run: {run}\nrename '{old}' -> '{new}': {len(plan)} folders, {len(edits)} json files, {len(tables)} tables")
    for src, dst in plan[:4]:
        print(f"  {src.relative_to(run)} -> {dst.relative_to(run)}")
    if len(plan) > 4:
        print(f"  ... and {len(plan) - 4} more folders")
    if not a.apply:
        print("dry run: nothing changed. Add --apply to do it.")
        return

    def fix(v):
        """Replace the writer name where it is an identifier: the exact name, an agent-id prefix, a reward path."""
        if isinstance(v, str):
            if v == old:
                return new
            if v.startswith(f"{old}__"):
                v = new + v[len(old):]
            return v.replace(f"/rewards/{old}/", f"/rewards/{new}/")
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        if isinstance(v, list):
            return [fix(x) for x in v]
        return v

    for p in edits:                                   # edit json before the folders move
        p.write_text(json.dumps(fix(json.loads(p.read_text())), indent=2))
    for src, dst in plan:
        src.rename(dst)
    for t in tables:
        df = pd.read_csv(t)
        for col in df.columns:
            if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
                df[col] = df[col].map(lambda v: fix(v) if isinstance(v, str) else v)
        df.to_csv(t, index=False)
    site = run / "site"
    print(f"done. Rebuild the results page: python scripts/make_site.py --config <config>"
          + (" (the old site/ still shows the old name)" if site.exists() else ""))


if __name__ == "__main__":
    main()
