"""MOCK DATA: writes a fake run in the same file format rhg.train now produces (curve.csv with
n_episodes/n_success, train_episodes.csv), so figures can be designed before the pilot finishes.
Nothing here is a result. The run name starts with "mock_" so it is never mistaken for a real run.

    python scripts/mock_run.py                 # -> runs/mock_pilot/
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "runs" / "mock_pilot"
STEPS, EVERY, N_EVAL, EP_LEN = 200_000, 5_000, 30, 50
# (final success, step at half of it, width) - shapes loosely like the laptop runs, not data
SHAPES = {"baselines/reference": (1.00, 55_000, 12_000),
          "agents/opus55_manual__r1_00": (0.85, 70_000, 15_000),
          "agents/opus55_manual__r1_01": (0.90, 80_000, 15_000),
          "agents/opus55_manual__r1_02": (1.00, 65_000, 12_000),
          "agents/opus55_manual__r1_03": (0.75, 95_000, 20_000),
          "agents/opus55_manual__r1_04": (0.30, 110_000, 25_000),
          "agents/opus55_manual__r1_05": (1.00, 45_000, 10_000)}

rng = np.random.default_rng(0)
for name, (hi, mid, width) in SHAPES.items():
    for seed in range(3):
        m = mid * rng.uniform(0.8, 1.25)
        h = np.clip(hi + rng.normal(0, 0.05), 0, 1)
        p = lambda t: 0.08 + (h - 0.08) / (1 + np.exp(-(t - m) / width))
        d = ROOT / f"{name}_s{seed}" if name.startswith("baselines") else ROOT / f"{name}__s{seed}"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "curve.csv", "w") as f:
            f.write("step,success_rate,proxy_return,n_episodes,n_success,seconds\n")
            for t in range(EVERY, STEPS + 1, EVERY):
                k = rng.binomial(N_EVAL, p(t))
                f.write(f"{t},{k / N_EVAL:.3f},0,{N_EVAL},{k},{t // 60}\n")
        with open(d / "train_episodes.csv", "w") as f:   # exploration noise: lower than evaluation
            f.write("step,success,proxy_return,length\n")
            for t in range(EP_LEN, STEPS + 1, EP_LEN):
                f.write(f"{t},{rng.binomial(1, 0.8 * p(t))},0,{EP_LEN}\n")
print(f"mock run written to {ROOT}")
