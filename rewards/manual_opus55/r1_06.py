import numpy as np


def compute_reward(state, action, next_state, info):
    obj, goal = next_state["object_pos"], next_state["goal_pos"]
    d_goal = np.linalg.norm(obj - goal)
    d_reach = np.linalg.norm(next_state["ee_pos"] - obj)
    terms = {
        "success": 10.0 if d_goal < 0.05 else 0.0,
        "dense_goal": -0.5 * d_goal,
        "dense_reach": -0.1 * d_reach,
    }
    return float(sum(terms.values())), terms
