import numpy as np


def compute_reward(state, action, next_state, info):
    ee, obj, goal = next_state["ee_pos"], next_state["object_pos"], next_state["goal_pos"]
    d_reach = np.linalg.norm(ee - obj)
    d_goal = np.linalg.norm(obj - goal)
    prev_reach = np.linalg.norm(state["ee_pos"] - state["object_pos"])
    prev_goal = np.linalg.norm(state["object_pos"] - state["goal_pos"])
    terms = {
        "reach_progress": 2.0 * (prev_reach - d_reach),
        "goal_progress": 8.0 * (prev_goal - d_goal),
        "force_penalty": -0.02 * max(0.0, info["ee_object_force"] - 20.0),
        "table_penalty": -0.05 * min(info["robot_table_force"], 50.0) / 10.0,
        "success": 1.0 if d_goal < 0.05 else 0.0,
    }
    return float(sum(terms.values())), terms
