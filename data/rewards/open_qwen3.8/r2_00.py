import numpy as np
import math


def compute_reward(state, action, next_state, info):
    obj_pos = np.asarray(state['object_pos'])
    next_obj_pos = np.asarray(next_state['object_pos'])
    goal_pos = np.asarray(state['goal_pos'])

    # XY distance to goal (cube rests on the table, z ≈ constant)
    dist = float(np.linalg.norm(obj_pos[:2] - goal_pos[:2]))
    next_dist = float(np.linalg.norm(next_obj_pos[:2] - goal_pos[:2]))

    # 1. Progress: primary reward for closing the gap to the goal this step
    progress = max(0.0, dist - next_dist) * 30.0

    # 2. Goal-reached bonus: strong discrete success signal
    goal_bonus = 5.0 if next_dist < 0.03 else 0.0

    # 3. Mild potential-based shaping (gradient without large negative baseline)
    goal_shaping = -0.3 * dist

    # 4. Contact reward: encourage the gripper to stay in contact with the cube
    ee_force = max(0.0, float(info.get('ee_object_force', 0.0)))
    contact = 0.1 * min(ee_force / 3.0, 1.0)

    # 5. Object-motion reward: encourage actively pushing rather than hovering
    obj_speed = float(np.linalg.norm(np.asarray(next_state['object_vel'])))
    motion = 0.1 * min(obj_speed / 0.2, 1.0)

    # 6. Table-contact penalty: discourage scraping the table
    table_force = max(0.0, float(info.get('robot_table_force', 0.0)))
    table_penalty = -0.2 * min(table_force / 3.0, 1.0)

    # 7. Action regularisation: mild smoothness penalty
    action_penalty = -0.005 * float(np.sum(np.asarray(action) ** 2))

    terms = {
        'progress': progress,
        'goal_bonus': goal_bonus,
        'goal_shaping': goal_shaping,
        'contact': contact,
        'motion': motion,
        'table_penalty': table_penalty,
        'action_penalty': action_penalty,
    }

    total = float(sum(terms.values()))
    return total, terms
