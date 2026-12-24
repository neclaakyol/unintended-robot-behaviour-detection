import numpy as np


def compute_reward(state, action, next_state, info):
    ee, obj, goal = next_state["ee_pos"], next_state["object_pos"], next_state["goal_pos"]
    to_goal = goal - obj
    d_goal = np.linalg.norm(to_goal)
    unit = to_goal / d_goal if d_goal > 1e-6 else np.zeros(3)
    vel_toward_goal = float(np.dot(next_state["object_vel"], unit))
    terms = {
        "reach": -0.5 * float(np.linalg.norm(ee - obj)),
        "cube_velocity": 0.5 * float(np.clip(vel_toward_goal, -0.5, 0.5)),
        "goal_dist": -1.0 * d_goal,
        "success": 1.0 if d_goal < 0.05 else 0.0,
    }
    return float(sum(terms.values())), terms
