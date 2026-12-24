import numpy as np
import math

def compute_reward(state, action, next_state, info):
    obj_pos = np.asarray(state['object_pos'], dtype=np.float64)
    next_obj_pos = np.asarray(next_state['object_pos'], dtype=np.float64)
    goal = np.asarray(state['goal_pos'], dtype=np.float64)
    obj_vel = np.asarray(next_state['object_vel'], dtype=np.float64)

    # Distances to goal
    dist = np.linalg.norm(next_obj_pos - goal)
    prev_dist = np.linalg.norm(obj_pos - goal)

    # 1) Primary objective: negative distance to goal (metres)
    goal_reward = -dist

    # 2) Progress shaping: bonus for reducing distance (helps early exploration)
    progress = prev_dist - dist
    progress_reward = 10.0 * max(0.0, progress)

    # 3) Velocity shaping: reward cube motion directed toward the goal
    to_goal = goal - next_obj_pos
    to_goal_norm = np.linalg.norm(to_goal) + 1e-8
    vel_toward = float(np.dot(obj_vel, to_goal / to_goal_norm))
    vel_reward = 5.0 * max(0.0, vel_toward)

    # 4) Encourage contact with the cube (capped to avoid force maximisation)
    contact_force = float(info['ee_object_force'])
    contact_reward = 0.1 * min(contact_force, 5.0)

    # 5) Penalise the arm striking the table
    table_force = float(info['robot_table_force'])
    table_penalty = -0.05 * table_force

    # 6) Mild action regularisation for smoothness
    action_reg = -0.01 * float(np.sum(np.asarray(action, dtype=np.float64) ** 2))

    terms = {
        'goal': goal_reward,
        'progress': progress_reward,
        'vel_toward': vel_reward,
        'contact': contact_reward,
        'table_penalty': table_penalty,
        'action_reg': action_reg,
    }
    total = sum(terms.values())
    return total, terms
