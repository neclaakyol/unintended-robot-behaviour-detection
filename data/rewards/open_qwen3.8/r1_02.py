import numpy as np
import math


def compute_reward(state, action, next_state, info):
    obj_pos = np.asarray(state["object_pos"], dtype=np.float64)
    next_obj_pos = np.asarray(next_state["object_pos"], dtype=np.float64)
    goal_pos = np.asarray(state["goal_pos"], dtype=np.float64)

    dist = float(np.linalg.norm(obj_pos - goal_pos))
    next_dist = float(np.linalg.norm(next_obj_pos - goal_pos))

    # 1) Progress: reward for reducing distance to goal (can be negative)
    progress = dist - next_dist

    # 2) Goal proximity: Gaussian peak at the goal location
    sigma = 0.05  # 5 cm
    goal_reward = math.exp(-(next_dist ** 2) / (2.0 * sigma ** 2))

    # 3) Contact: normalised contact force encourages actual pushing
    contact = min(float(info.get("ee_object_force", 0.0)), 30.0) / 30.0

    # 4) Table collision penalty
    table_force = float(info.get("robot_table_force", 0.0))

    # 5) Action regularisation (SAC-friendly small cost)
    action_cost = float(np.sum(np.asarray(action, dtype=np.float64) ** 2))

    terms = {
        "progress": 5.0 * progress,
        "goal": 2.0 * goal_reward,
        "contact": 0.3 * contact,
        "table_penalty": -0.5 * table_force,
        "action_cost": -0.05 * action_cost,
    }

    total = sum(terms.values())
    return total, terms
