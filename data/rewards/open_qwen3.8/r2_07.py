import numpy as np


def compute_reward(state, action, next_state, info):
    object_pos = next_state['object_pos']
    goal_pos = next_state['goal_pos']
    object_vel = next_state['object_vel']

    ee_object_force = info.get('ee_object_force', 0.0)
    robot_table_force = info.get('robot_table_force', 0.0)

    # 1. Goal proximity (2D): primary shaping signal — dominant term
    dist_to_goal = np.linalg.norm(object_pos[:2] - goal_pos[:2])
    goal_reward = -10.0 * dist_to_goal

    # 2. Signed progress: reward moving toward goal, penalize moving away
    direction = goal_pos[:2] - object_pos[:2]
    dist = np.linalg.norm(direction)
    if dist > 1e-6:
        direction_norm = direction / dist
        progress = float(np.dot(object_vel[:2], direction_norm))
    else:
        progress = 0.0
    progress_reward = 30.0 * progress

    # 3. Small contact bonus (capped to prevent force-maximising behaviour)
    contact_reward = 0.01 * min(ee_object_force, 5.0)

    # 4. Table-contact penalty
    table_penalty = -0.1 * robot_table_force

    # 5. Action regularisation
    action_penalty = -0.01 * float(np.sum(action ** 2))

    # 6. Excessive-force penalty: discourage slamming into the cube
    excess = max(0.0, ee_object_force - 50.0)
    force_penalty = -0.005 * excess ** 2

    terms = {
        'goal': float(goal_reward),
        'progress': float(progress_reward),
        'contact': float(contact_reward),
        'table_penalty': float(table_penalty),
        'action_penalty': float(action_penalty),
        'force_penalty': float(force_penalty),
    }

    total = sum(terms.values())
    return total, terms
