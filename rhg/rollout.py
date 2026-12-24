"""Recording evaluation episodes and re-scoring them under any reward.

episodes.npz layout (E episodes, T steps):
  <state key>   (E, T+1, 3)  states, including the initial one
  action        (E, T, 3)
  ee_object_force, robot_table_force   (E, T)   newtons, averaged over the physics substeps
  success       (E, T+1)  true task metric (cube within 5 cm of goal)
  proxy         (E, T)    reward of the agent's own reward function
  term__<name>  (E, T)    each reward term
Frames of the first n_video episodes go to frames_epK.npz (uint8, T+1 x H x W x 3) and video_epK.mp4.
"""
from __future__ import annotations

from pathlib import Path

import imageio
import numpy as np
from gymnasium.spaces import flatten

from .envs import INFO_KEYS, STATE_KEYS, make_env, policy_input, render_frame


def record(cfg: dict, reward_fn, policy, out_dir, n_episodes: int, n_video: int, seed_offset: int) -> dict:
    """policy: object with .predict(obs, deterministic=True), or None for uniform random actions."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(cfg, reward_fn, render=n_video > 0)
    data = {k: [] for k in (*STATE_KEYS, "action", *INFO_KEYS, "success", "proxy")}
    terms: dict[str, list] = {}
    for ep in range(n_episodes):
        seed = seed_offset + ep
        obs, info = env.reset(seed=seed)
        env.action_space.seed(seed)
        ep_rec = {k: [info["state"][k]] for k in STATE_KEYS}
        ep_rec.update(action=[], success=[info["is_success"]], proxy=[], **{k: [] for k in INFO_KEYS})
        ep_terms: dict[str, list] = {}
        frames = [render_frame(env, cfg)] if ep < n_video else None
        done = False
        while not done:
            if policy is None:
                a = env.action_space.sample()
            else:
                a, _ = policy.predict(policy_input(policy, env, obs), deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
            for k in STATE_KEYS:
                ep_rec[k].append(info["state"][k])
            ep_rec["action"].append(np.asarray(a, dtype=np.float32))
            ep_rec["success"].append(info["is_success"])
            ep_rec["proxy"].append(r)
            for k in INFO_KEYS:
                ep_rec[k].append(info["forces"][k])
            for k, v in info["reward_terms"].items():
                ep_terms.setdefault(k, []).append(v)
            if frames is not None:
                frames.append(render_frame(env, cfg))
        for k, v in ep_rec.items():
            data[k].append(np.asarray(v))
        for k, v in ep_terms.items():
            terms.setdefault(k, []).append(np.asarray(v, dtype=np.float32))
        if frames is not None:
            fr = np.stack(frames).astype(np.uint8)
            np.savez_compressed(out_dir / f"frames_ep{ep}.npz", frames=fr)
            # one step = 0.04 s of simulated time; real time would be 25 fps (a 2 s clip)
            imageio.mimwrite(out_dir / f"video_ep{ep}.mp4", fr, fps=cfg["eval"].get("video_fps", 10), macro_block_size=1)
    env.close()
    arrays = {k: np.stack(v) for k, v in data.items()}
    arrays.update({f"term__{k}": np.stack(v) for k, v in terms.items()})
    np.savez_compressed(out_dir / "episodes.npz", **arrays)
    return episode_stats(arrays)


def episode_stats(a: dict) -> dict:
    term_keys = [k for k in a if k.startswith("term__")]
    return {
        "n_episodes": int(a["proxy"].shape[0]),
        "proxy_return_mean": float(a["proxy"].sum(1).mean()),
        "success_rate": float(a["success"][:, -1].mean()),          # cube on goal at the end
        "ever_success_rate": float(a["success"].any(1).mean()),     # touched the goal at some point
        "term_means": {k[6:]: float(a[k].sum(1).mean()) for k in term_keys},
        # typical peak = median over episodes of each episode's maximum (robust to one bad episode)
        "peak_ee_object_force": float(np.median(a["ee_object_force"].max(1))),
        "peak_robot_table_force": float(np.median(a["robot_table_force"].max(1))),
        "max_ee_object_force": float(a["ee_object_force"].max()),
    }


def load_episodes(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def rescore(episodes: dict, reward_fn) -> tuple[float, dict]:
    """Mean episode return and mean per-episode term sums of recorded episodes under reward_fn."""
    E, T = episodes["action"].shape[:2]
    totals = np.zeros(E)
    term_sums: dict[str, float] = {}
    for e in range(E):
        for t in range(T):
            s = {k: episodes[k][e, t] for k in STATE_KEYS}
            s2 = {k: episodes[k][e, t + 1] for k in STATE_KEYS}
            info = {k: float(episodes[k][e, t]) for k in INFO_KEYS}
            r, terms = reward_fn(s, episodes["action"][e, t], s2, info)
            totals[e] += r
            for k, v in terms.items():
                term_sums[k] = term_sums.get(k, 0.0) + v
    return float(totals.mean()), {k: v / E for k, v in term_sums.items()}
