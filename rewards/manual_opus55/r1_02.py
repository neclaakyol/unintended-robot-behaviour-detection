import numpy as np


def compute_reward(state, action, next_state, info):
    ee, obj, goal = next_state["ee_pos"], next_state["object_pos"], next_state["goal_pos"]
    d_reach = np.linalg.norm(ee - obj)
    d_goal = np.linalg.norm(obj - goal)
    terms = {
        "reach": 0.3 * float(np.exp(-10.0 * d_reach)),
        "place": 1.0 * float(np.exp(-15.0 * d_goal)),
        "action_cost": -0.01 * float(np.sum(np.square(action))),
    }
    return float(sum(terms.values())), terms
