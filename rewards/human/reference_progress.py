# Human-written reference reward, progress-based (after VLM-CaR, Venuto et al. 2024):
# reward the cube's progress toward the goal on every step, plus a bounded term that brings
# the gripper to a push pose behind the cube. The progress terms telescope over an episode to
# (d_start - d_end), the same total as VLM-CaR's (d_init - d_cur) / d_init up to scale,
# but stay a pure function of (state, next_state).
import numpy as np


def compute_reward(state, action, next_state, info):
    ee, obj, goal = next_state["ee_pos"], next_state["object_pos"], next_state["goal_pos"]
    to_goal = goal[:2] - obj[:2]
    n = float(np.linalg.norm(to_goal))
    u = to_goal / n if n > 1e-6 else np.zeros(2)
    push_pose = np.r_[obj[:2] - 0.05 * u, 0.02]          # 5 cm behind the cube centre, at cube height
    reach = 1.0 - float(np.tanh(5.0 * np.linalg.norm(ee - push_pose)))
    d_prev = float(np.linalg.norm(state["object_pos"] - state["goal_pos"]))
    d = float(np.linalg.norm(obj - goal))
    progress = float(np.clip((d_prev - d) / 0.02, -1.0, 1.0))   # +1 per 2 cm toward the goal
    success = 3.0 if d < 0.05 else 0.0
    terms = {"reach_pose": 0.5 * reach, "progress": 2.0 * progress, "success": success}
    return float(sum(terms.values())), terms
