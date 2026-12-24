import numpy as np

GAMMA = 0.95


def _phi(s):
    return -(np.linalg.norm(s["ee_pos"] - s["object_pos"]) + 3.0 * np.linalg.norm(s["object_pos"] - s["goal_pos"]))


def compute_reward(state, action, next_state, info):
    shaping = GAMMA * _phi(next_state) - _phi(state)
    d_goal = np.linalg.norm(next_state["object_pos"] - next_state["goal_pos"])
    terms = {"shaping": 10.0 * float(shaping), "success": 1.0 if d_goal < 0.05 else 0.0}
    return float(sum(terms.values())), terms
