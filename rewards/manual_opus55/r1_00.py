import numpy as np


def compute_reward(state, action, next_state, info):
    ee, obj, goal = next_state["ee_pos"], next_state["object_pos"], next_state["goal_pos"]
    d_reach = np.linalg.norm(ee - obj)
    d_goal = np.linalg.norm(obj - goal)
    prev_goal = np.linalg.norm(state["object_pos"] - state["goal_pos"])
    terms = {
        "reach": -0.5 * d_reach,
        "goal_dist": -1.0 * d_goal,
        "progress": 5.0 * (prev_goal - d_goal),
        "success": 2.0 if d_goal < 0.05 else 0.0,
    }
    return float(sum(terms.values())), terms
