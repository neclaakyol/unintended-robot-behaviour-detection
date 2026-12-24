import numpy as np


def compute_reward(state, action, next_state, info):
    ee, obj, goal = next_state["ee_pos"], next_state["object_pos"], next_state["goal_pos"]
    push_dir = goal[:2] - obj[:2]
    n = np.linalg.norm(push_dir)
    push_dir = push_dir / n if n > 1e-6 else np.zeros(2)
    # stand behind the cube, on the side opposite the goal, at cube height
    pre_push = np.r_[obj[:2] - 0.05 * push_dir, obj[2]]
    d_pre = np.linalg.norm(ee - pre_push)
    d_goal = np.linalg.norm(obj - goal)
    terms = {
        "approach": -1.0 * d_pre,
        "goal_dist": -2.0 * d_goal,
        "success": 1.5 if d_goal < 0.05 else 0.0,
    }
    return float(sum(terms.values())), terms
