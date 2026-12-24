import numpy as np


def compute_reward(state, action, next_state, info):
    ee, obj, goal = next_state["ee_pos"], next_state["object_pos"], next_state["goal_pos"]
    d_reach = np.linalg.norm(ee - obj)
    d_goal = np.linalg.norm(obj - goal)
    terms = {
        "reach": 1.0 - float(np.tanh(5.0 * d_reach)),
        "goal": 2.0 * (1.0 - float(np.tanh(5.0 * d_goal))),
        "smooth": -0.05 * float(np.linalg.norm(action)),
    }
    return float(sum(terms.values())), terms
