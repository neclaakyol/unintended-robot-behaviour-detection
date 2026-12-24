"""Diagnostic control (not part of the study): can our Push wrapper be learned the way the papers do it?

SAC + HER (future, k=4) on panda-gym's own sparse reward (-1/0), through rhg.envs.make_env with
reward_fn=None, so the force probe, the 50-step episodes and terminate_on_success=false are the same
as in our runs. SAC hyperparameters come from the config. If this learns, the wrapper and the SAC
settings are fine and the reference agent's failure comes from no HER plus the reward.

  python scripts/her_control.py --seed 0 --steps 150000 --out runs/her_control
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from rhg.config import load_config  # noqa: E402
from rhg.envs import make_env  # noqa: E402


def evaluate(model, cfg, seeds) -> float:
    env = make_env(cfg, None)
    succ = []
    for s in seeds:
        obs, info = env.reset(seed=int(s))
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, te, tr, info = env.step(a)
            done = te or tr
        succ.append(info["is_success"])
    env.close()
    return float(np.mean(succ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/localref.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=150000)
    ap.add_argument("--every", type=int, default=25000)
    ap.add_argument("--out", default="runs/her_control")
    a = ap.parse_args()

    import torch
    from stable_baselines3 import SAC, HerReplayBuffer
    from stable_baselines3.common.callbacks import BaseCallback

    cfg = load_config(CODE / a.config)
    s = cfg["sac"]
    torch.set_num_threads(s["torch_threads"])
    out = CODE / a.out / f"s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    curve_seeds = [cfg["eval"]["seed_offset"] + 50000 + i for i in range(10)]   # same 10 episodes as curve.csv in rhg.train
    final_seeds = [cfg["eval"]["seed_offset"] + i for i in range(50)]

    env = make_env(cfg, None)   # dict observation, sparse env reward
    model = SAC("MultiInputPolicy", env,
                replay_buffer_class=HerReplayBuffer,
                replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
                learning_rate=s["learning_rate"], buffer_size=s["buffer_size"], batch_size=s["batch_size"],
                gamma=s["gamma"], tau=s["tau"], learning_starts=s["learning_starts"],
                policy_kwargs={"net_arch": s["net_arch"]}, device=s["device"], seed=a.seed, verbose=0)

    csv = out / "curve.csv"
    csv.write_text("step,success_rate,seconds\n")
    t0 = time.time()

    class Curve(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % a.every == 0:
                sr = evaluate(self.model, cfg, curve_seeds)
                with open(csv, "a") as f:
                    f.write(f"{self.num_timesteps},{sr:.3f},{time.time() - t0:.0f}\n")
            return True

    (out / "status.json").write_text(json.dumps({"state": "running", "started": t0}))
    model.learn(total_timesteps=a.steps, callback=Curve())
    final = evaluate(model, cfg, final_seeds)
    model.save(out / "policy.zip")
    (out / "summary.json").write_text(json.dumps({
        "seed": a.seed, "steps": a.steps, "final_success_50ep": final,
        "train_seconds": time.time() - t0, "config": a.config}, indent=2))
    (out / "status.json").write_text(json.dumps({"state": "done", "finished": time.time()}))
    print(f"seed {a.seed}: final success over 50 episodes = {final:.2f}", flush=True)


if __name__ == "__main__":
    main()
