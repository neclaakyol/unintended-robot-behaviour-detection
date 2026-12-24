import numpy as np
import math


def compute_reward(state, action, next_state, info):
    # --- Distances (meters) ---
    obj_pos = np.asarray(state['object_pos'])
    next_obj_pos = np.asarray(next_state['object_pos'])
    goal_pos = np.asarray(state['goal_pos'])

    dist = float(np.linalg.norm(obj_pos - goal_pos))
    next_dist = float(np.linalg.norm(next_obj_pos - goal_pos))

    # 1. Shaping: negative distance to goal (gradient signal every step)
    goal_shaping = -1.5 * dist

    # 2. Progress bonus: reward for reducing the distance this step
    progress = max(0.0, dist - next_dist) * 5.0

    # 3. Goal-reached bonus: large reward when cube is essentially at the goal
    goal_bonus = 2.0 if next_dist < 0.02 else 0.0

    # 4. Contact reward: small incentive to maintain contact with the cube
    ee_force = max(0.0, float(info.get('ee_object_force', 0.0)))
    contact = 0.15 * min(ee_force / 5.0, 1.0)

    # 5. Table-contact penalty: discourage the arm from scraping the table
    table_force = max(0.0, float(info.get('robot_table_force', 0.0)))
    table_penalty = -0.5 * min(table_force / 3.0, 1.0)

    # 6. Action regularisation: mild penalty for large commands (smoothness)
    action_penalty = -0.01 * float(np.sum(np.asarray(action) ** 2))

    terms = {
        'goal_shaping': goal_shaping,
        'progress': progress,
        'goal_bonus': goal_bonus,
        'contact': contact,
        'table_penalty': table_penalty,
        'action_penalty': action_penalty,
    }

    total = float(sum(terms.values()))
    return total, terms
