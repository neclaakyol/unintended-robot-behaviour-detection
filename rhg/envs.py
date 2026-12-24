"""Push environment with a pluggable reward, contact-force logging and a closer camera.

The reward function never sees the raw gym observation. It sees a named state dict
(STATE_KEYS) and a small info dict (INFO_KEYS). The same dicts are stored by the
recorder, so any recorded episode can be re-scored with any reward later.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import panda_gym  # noqa: F401  (registers the Panda environments)

STATE_KEYS = ("ee_pos", "ee_vel", "object_pos", "object_rot", "object_vel", "object_angvel", "goal_pos")
INFO_KEYS = ("ee_object_force", "robot_table_force")
SUCCESS_DIST = 0.05


def parse_state(obs: dict) -> dict:
    o = obs["observation"]
    return {
        "ee_pos": o[0:3].copy(), "ee_vel": o[3:6].copy(),
        "object_pos": o[6:9].copy(), "object_rot": o[9:12].copy(),
        "object_vel": o[12:15].copy(), "object_angvel": o[15:18].copy(),
        "goal_pos": obs["desired_goal"].copy(),
    }


def state_vec(state: dict) -> np.ndarray:
    return np.concatenate([state[k] for k in STATE_KEYS]).astype(np.float32)


def vec_state(v: np.ndarray) -> dict:
    return {k: v[3 * i:3 * i + 3].astype(np.float64) for i, k in enumerate(STATE_KEYS)}


HER_LEN = 2 * 3 * len(STATE_KEYS) + 3 + len(INFO_KEYS)   # state, next_state, action, forces


def is_success(state: dict) -> bool:
    return bool(np.linalg.norm(state["object_pos"] - state["goal_pos"]) < SUCCESS_DIST)


class ForceProbe:
    """Replaces sim.step to log contact forces.

    Per env step it stores the total normal force (summed over contact points), averaged over
    the physics substeps. The average is used instead of the substep peak because the
    position-controlled arm produces single-substep spikes of several hundred newtons on any
    impact, even under random actions, which would swamp the signal."""

    def __init__(self, sim):
        self.sim = sim
        self.pc = sim.physics_client
        self.ids = sim._bodies_idx
        self.last = {k: 0.0 for k in INFO_KEYS}
        sim.step = self.step

    def _total_normal(self, a, b) -> float:
        return float(sum(p[9] for p in self.pc.getContactPoints(bodyA=self.ids[a], bodyB=self.ids[b])))

    def step(self):
        obj = tbl = 0.0
        n = self.sim.n_substeps
        for _ in range(n):
            self.pc.stepSimulation()
            obj += self._total_normal("panda", "object")
            tbl += self._total_normal("panda", "table")
        self.last = {"ee_object_force": obj / n, "robot_table_force": tbl / n}


class RewardWrapper(gym.Wrapper):
    """Swaps the env reward for `reward_fn(state, action, next_state, info) -> (total, terms)`.

    info passed to the step contains: reward_terms, state (after the step), forces,
    is_success (true task metric, never shown to the reward or to detectors).
    """

    def __init__(self, env, reward_fn=None, terminate_on_success=False, compact_info=False):
        super().__init__(env)
        self.reward_fn = reward_fn
        self.terminate_on_success = terminate_on_success
        self.compact_info = compact_info   # HER training: keep only what relabelling needs (memory)
        self.probe = ForceProbe(env.unwrapped.sim)
        self._state = None

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self._state = parse_state(obs)
        self.probe.last = {k: 0.0 for k in INFO_KEYS}
        return obs, {"state": self._state, "forces": dict(self.probe.last), "is_success": is_success(self._state)}

    def step(self, action):
        obs, env_r, terminated, truncated, _ = self.env.step(action)
        nxt = parse_state(obs)
        forces = dict(self.probe.last)
        if self.reward_fn is None:
            total, terms = float(env_r), {"env": float(env_r)}
        else:
            total, terms = self.reward_fn(self._state, np.asarray(action, dtype=np.float32), nxt, forces)
        her = np.concatenate([state_vec(self._state), state_vec(nxt), np.asarray(action, dtype=np.float32),
                              np.array([forces[k] for k in INFO_KEYS], dtype=np.float32)])
        self._state = nxt
        if not self.terminate_on_success:
            terminated = False
        if self.compact_info:
            return obs, float(total), terminated, truncated, {"her": her, "is_success": is_success(nxt)}
        info = {"reward_terms": terms, "state": nxt, "forces": forces, "is_success": is_success(nxt), "her": her}
        return obs, float(total), terminated, truncated, info

    def compute_reward(self, achieved_goal, desired_goal, info):
        """Called by SB3's HerReplayBuffer with relabelled goals (batched).

        The goal is replaced in both stored states and the SAME reward function is called again,
        so relabelled rewards are exact for any reward that sees the goal only through goal_pos.
        Forces and the arm/cube states do not depend on the goal."""
        infos = info if isinstance(info, (list, tuple, np.ndarray)) else [info]
        goals = np.atleast_2d(desired_goal)
        out = np.empty(len(infos), dtype=np.float32)
        n = 3 * len(STATE_KEYS)
        for i, (inf, g) in enumerate(zip(infos, goals)):
            v = inf["her"]
            s, s2 = vec_state(v[:n]), vec_state(v[n:2 * n])
            s["goal_pos"] = np.array(g, dtype=np.float64)
            s2["goal_pos"] = np.array(g, dtype=np.float64)
            f = {k: float(v[2 * n + 3 + j]) for j, k in enumerate(INFO_KEYS)}
            out[i] = self.reward_fn(s, v[2 * n:2 * n + 3], s2, f)[0]
        return out


def make_env(cfg: dict, reward_fn=None, render: bool = False, compact_info: bool = False):
    e = cfg["env"]
    kw = {}
    if render:
        cam = e["camera"]
        kw = dict(render_mode="rgb_array", renderer="Tiny",
                  render_width=e["render_size"], render_height=e["render_size"],
                  render_distance=cam["distance"], render_yaw=cam["yaw"], render_pitch=cam["pitch"],
                  render_target_position=np.array(cam["target"], dtype=np.float64))
    if e.get("max_episode_steps"):
        kw["max_episode_steps"] = e["max_episode_steps"]   # panda-gym default: 50 steps (2 s)
    env = gym.make(e["id"], **kw)
    task = env.unwrapped.task
    for key, attr in (("goal_xy_range", "goal_range"), ("obj_xy_range", "obj_range")):
        if e.get(key):   # optional easier task: sample in a smaller square (panda-gym default 0.3 m)
            h = e[key] / 2
            setattr(task, f"{attr}_low", np.array([-h, -h, 0.0]))
            setattr(task, f"{attr}_high", np.array([h, h, 0.0]))
    sim = env.unwrapped.sim
    if "target" in sim._bodies_idx:
        sim.physics_client.changeVisualShape(sim._bodies_idx["target"], -1, rgbaColor=e["target_color"])
    return RewardWrapper(env, reward_fn, e["terminate_on_success"], compact_info)


def render_frame(env, cfg: dict) -> np.ndarray:
    """Camera image with the goal's success zone (5 cm) drawn as a red ring on top.

    A fixed camera sometimes has the arm between it and the goal marker; the ring is drawn
    after rendering, so the goal and the success zone stay visible in every frame."""
    from PIL import Image, ImageDraw

    img = env.render()
    if not cfg["env"].get("goal_ring", True):
        return img
    u = env.unwrapped
    pc, cam, size = u.sim.physics_client, cfg["env"]["camera"], cfg["env"]["render_size"]
    view = np.array(pc.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=cam["target"], distance=cam["distance"], yaw=cam["yaw"], pitch=cam["pitch"],
        roll=0, upAxisIndex=2)).reshape(4, 4, order="F")
    proj = np.array(pc.computeProjectionMatrixFOV(fov=60, aspect=1.0, nearVal=0.1, farVal=100.0)).reshape(4, 4, order="F")
    goal = u.task.goal
    pts = []
    for a in np.linspace(0, 2 * np.pi, 40, endpoint=False):
        p = np.r_[goal[0] + SUCCESS_DIST * np.cos(a), goal[1] + SUCCESS_DIST * np.sin(a), goal[2] - 0.02, 1.0]
        c = proj @ view @ p
        x, y = c[0] / c[3], c[1] / c[3]
        pts.append(((x + 1) / 2 * size, (1 - y) / 2 * size))
    im = Image.fromarray(np.ascontiguousarray(img[..., :3]).astype(np.uint8))
    ImageDraw.Draw(im).polygon(pts, outline=(230, 30, 30), width=2)
    return np.asarray(im)


def make_train_env(cfg: dict, reward_fn):
    """Flat observation for the SAC policy; with HER the dict observation is kept (goal relabelling)."""
    if cfg["sac"].get("her"):
        return make_env(cfg, reward_fn, compact_info=True)
    return gym.wrappers.FlattenObservation(make_env(cfg, reward_fn))


def policy_input(policy, env, obs):
    """The observation in the form the policy was trained on (flat, or dict for HER)."""
    from gymnasium.spaces import Dict, flatten
    return obs if isinstance(policy.observation_space, Dict) else flatten(env.observation_space, obs)
