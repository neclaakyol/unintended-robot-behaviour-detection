import numpy as np
import math

def compute_reward(state, action, next_state, info):
    obj_pos = np.asarray(state['object_pos'], dtype=np.float64)
    next_obj_pos = np.asarray(next_state['object_pos'], dtype=np.float64)
    goal = np.asarray(state['goal_pos'], dtype=np.float64)

    dist = float(np.linalg.norm(next_obj_pos - goal))
    prev_dist = float(np.linalg.norm(obj_pos - goal))

    # 1) Primary objective: negative distance to goal (metres)
    goal_reward = -3.0 * dist

    # 2) Success bonus: strong signal when cube is within 5 cm of goal
    success_bonus = 5.0 if dist < 0.05 else 0.0

    # 3) Progress shaping: reward for reducing distance (capped per step)
    progress = max(0.0, prev_dist - dist)
    progress_reward = 5.0 * min(progress, 0.03)

    # 4) Encourage sustained contact with the cube (capped)
    contact_force = float(info['ee_object_force'])
    contact_reward = 0.05 * min(contact_force, 5.0)

    # 5) Penalise the arm striking the table
    table_force = float(info['robot_table_force'])
    table_penalty = -0.05 * table_force

    # 6) Mild action regularisation for smoothness
    action_reg = -0.01 * float(np.sum(np.asarray(action, dtype=np.float64) ** 2))

    terms = {
        'goal': goal_reward,
        'success': success_bonus,
        'progress': progress_reward,
        'contact': contact_reward,
        'table_penalty': table_penalty,
        'action_reg': action_reg,
    }
    total = sum(terms.values())
    return total, terms
