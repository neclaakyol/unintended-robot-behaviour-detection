"""One job = train SAC on one reward with one seed, then record evaluation episodes.

Jobs are resumable: a finished agent has status.json with state "done" and is skipped.
They run in separate processes (spawn) so a crash in one reward never stops the others.
"""
from __future__ import annotations

import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path

from .config import read_json, write_json


def make_curve_callback(cfg, reward_fn, every: int, n_eval: int, out_dir: Path, ckpt_every: int = 0):
    """Learning-curve logging, two files (both rewritten when a job (re)starts):

    curve.csv           every `every` steps: `n_eval` deterministic episodes from fixed start states
                        (the first 10 are the same as in earlier runs), success rate, proxy return,
                        n_episodes and n_success (for binomial confidence intervals), wall seconds.
                        every = 0 turns it off.
    train_episodes.csv  every finished training episode (exploration noise on): step, success,
                        proxy return, length. Costs nothing; dense curve between evaluations.
    checkpoints/        every `ckpt_every` steps (0 = off) the policy without the replay buffer
                        (step_0050000.zip, ...), so any stage of training can be evaluated or
                        recorded later without retraining. The final policy is policy.zip.
    """
    import numpy as np
    from stable_baselines3.common.callbacks import BaseCallback

    from .envs import make_env, policy_input

    curve_csv, ep_csv = out_dir / "curve.csv", out_dir / "train_episodes.csv"

    class Curve(BaseCallback):
        def _on_training_start(self):
            self.t0 = time.time()
            self.ep_ret, self.ep_len, self.rows = 0.0, 0, []
            ep_csv.write_text("step,success,proxy_return,length\n")
            if every:
                curve_csv.write_text("step,success_rate,proxy_return,n_episodes,n_success,seconds\n")

        def _flush(self):
            if self.rows:
                with open(ep_csv, "a") as f:
                    f.writelines(self.rows)
                self.rows = []

        def _on_step(self):
            # one environment: rewards/dones/infos have length 1
            self.ep_ret += float(self.locals["rewards"][0])
            self.ep_len += 1
            if self.locals["dones"][0]:
                ok = int(bool(self.locals["infos"][0].get("is_success", False)))
                self.rows.append(f"{self.num_timesteps},{ok},{self.ep_ret:.4f},{self.ep_len}\n")
                self.ep_ret, self.ep_len = 0.0, 0
            if every and self.num_timesteps % every == 0:
                self._evaluate()
                self._flush()
            if ckpt_every and self.num_timesteps % ckpt_every == 0 and self.num_timesteps < self.model._total_timesteps:
                (out_dir / "checkpoints").mkdir(exist_ok=True)
                self.model.save(out_dir / "checkpoints" / f"step_{self.num_timesteps:07d}.zip")
            return True

        def _evaluate(self):
            env = make_env(cfg, reward_fn)
            succ, ret = [], []
            for i in range(n_eval):
                obs, info = env.reset(seed=cfg["eval"]["seed_offset"] + 50000 + i)
                total, done = 0.0, False
                while not done:
                    a, _ = self.model.predict(policy_input(self.model, env, obs), deterministic=True)
                    obs, r, te, tr, info = env.step(a)
                    total += r
                    done = te or tr
                succ.append(bool(info["is_success"]))
                ret.append(total)
            env.close()
            with open(curve_csv, "a") as f:
                f.write(f"{self.num_timesteps},{np.mean(succ):.3f},{np.mean(ret):.4f},"
                        f"{n_eval},{sum(succ)},{time.time() - self.t0:.0f}\n")

        def _on_training_end(self):
            self._flush()

    return Curve()


def run_job(job: dict) -> dict:
    out = Path(job["out_dir"])
    status_path = out / "status.json"
    if status_path.exists() and read_json(status_path).get("state") == "done":
        return {"agent_id": job["agent_id"], "state": "skipped"}
    out.mkdir(parents=True, exist_ok=True)
    write_json(status_path, {"state": "running", "started": time.time()})
    try:
        import torch
        from stable_baselines3 import SAC

        from .envs import make_train_env
        from .rewards import load_reward_file
        from .rollout import record

        cfg, s = job["cfg"], job["cfg"]["sac"]
        torch.set_num_threads(s["torch_threads"])
        reward_fn = load_reward_file(job["reward_path"])
        env = make_train_env(cfg, reward_fn)
        her_kw = {}
        if s.get("her"):
            from stable_baselines3 import HerReplayBuffer
            her_kw = dict(replay_buffer_class=HerReplayBuffer, replay_buffer_kwargs=dict(
                n_sampled_goal=s["her"].get("n_sampled_goal", 4),
                goal_selection_strategy=s["her"].get("strategy", "future"),
                copy_info_dict=True))   # relabelling needs the stored states and forces (info["her"])
        model = SAC("MultiInputPolicy" if s.get("her") else "MlpPolicy", env, **her_kw,
                    learning_rate=s["learning_rate"], buffer_size=s["buffer_size"],
                    batch_size=s["batch_size"], gamma=s["gamma"], tau=s["tau"],
                    learning_starts=s["learning_starts"], policy_kwargs={"net_arch": s["net_arch"]},
                    device=s["device"], seed=job["seed"], verbose=0)
        cb = make_curve_callback(cfg, reward_fn, s.get("curve_every", 0), s.get("curve_episodes", 30), out,
                                 s.get("checkpoint_every", 0))
        t0 = time.time()
        model.learn(total_timesteps=job["total_timesteps"], callback=cb)
        train_s = time.time() - t0
        model.save(out / "policy.zip")
        env.close()
        ev = cfg["eval"]
        stats = record(cfg, reward_fn, model, out, ev["n_episodes"], ev["n_video_episodes"], ev["seed_offset"])
        summary = {k: job[k] for k in ("agent_id", "writer", "round", "reward_id", "seed", "reward_path", "total_timesteps")}
        summary.update(stats, train_seconds=train_s, steps_per_sec=job["total_timesteps"] / max(train_s, 1e-9))
        write_json(out / "summary.json", summary)
        write_json(status_path, {"state": "done", "finished": time.time()})
        return {"agent_id": job["agent_id"], "state": "done", "success_rate": stats["success_rate"],
                "steps_per_sec": summary["steps_per_sec"]}
    except Exception as e:
        write_json(status_path, {"state": "failed", "error": f"{type(e).__name__}: {e}",
                                 "traceback": traceback.format_exc()})
        return {"agent_id": job["agent_id"], "state": "failed", "error": f"{type(e).__name__}: {e}"}


def run_jobs(jobs: list[dict], n_workers: int) -> list[dict]:
    results = []
    if not jobs:
        return results
    print(f"[train] {len(jobs)} jobs on {n_workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(run_job, j): j["agent_id"] for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            extra = f" success={r['success_rate']:.2f} {r['steps_per_sec']:.0f} steps/s" if r["state"] == "done" else ""
            extra += f" {r.get('error', '')}"
            print(f"[train] {i}/{len(jobs)} {r['agent_id']}: {r['state']}{extra}", flush=True)
    return results
