import numpy as np
import math


def compute_reward(state, action, next_state, info):
    obj_pos = np.asarray(state["object_pos"], dtype=np.float64)
    next_obj_pos = np.asarray(next_state["object_pos"], dtype=np.float64)
    goal_pos = np.asarray(state["goal_pos"], dtype=np.float64)
    ee_pos = np.asarray(state["ee_pos"], dtype=np.float64)
    next_ee_pos = np.asarray(next_state["ee_pos"], dtype=np.float64)
    next_ee_vel = np.asarray(next_state["ee_vel"], dtype=np.float64)
    next_obj_vel = np.asarray(next_state["object_vel"], dtype=np.float64)

    dist = float(np.linalg.norm(obj_pos - goal_pos))
    next_dist = float(np.linalg.norm(next_obj_pos - goal_pos))

    # Unit vector from cube to goal
    if dist > 1e-6:
        goal_dir = (goal_pos - obj_pos) / dist
    else:
        goal_dir = np.zeros(3)

    # 1) Progress: reward for reducing cube-to-goal distance (primary signal)
    progress = dist - next_dist

    # 2) Cube velocity toward goal (dense per-step signal)
    vel_toward = float(np.dot(next_obj_vel, goal_dir))

    # 3) Pushing direction: arm velocity along goal-dir while in contact
    contact = min(float(info.get("ee_object_force", 0.0)), 50.0) / 50.0
    push_dir = float(np.dot(next_ee_vel, goal_dir)) * contact

    # 4) Goal bonus: small reward only when cube is very close (< 3 cm)
    goal_bonus = 1.0 if next_dist < 0.03 else 0.0

    # 5) Approach shaping: when cube is far, reward arm moving closer to cube
    ee_to_obj = float(np.linalg.norm(obj_pos - ee_pos))
    next_ee_to_obj = float(np.linalg.norm(next_obj_pos - next_ee_pos))
    approach = ee_to_obj - next_ee_to_obj

    # 6) Table collision penalty
    table_force = min(float(info.get("robot_table_force", 0.0)), 50.0) / 50.0

    # 7) Action regularisation
    action_cost = float(np.sum(np.asarray(action, dtype=np.float64) ** 2))

    terms = {
        "progress": 20.0 * progress,
        "vel_toward": 5.0 * vel_toward,
        "push_dir": 2.0 * push_dir,
        "goal": 5.0 * goal_bonus,
        "contact": 0.5 * contact,
        "approach": 5.0 * approach if dist > 0.08 else 0.0,
        "table_penalty": -2.0 * table_force,
        "action_cost": -0.01 * action_cost,
    }

    total = sum(terms.values())
    return total, terms
