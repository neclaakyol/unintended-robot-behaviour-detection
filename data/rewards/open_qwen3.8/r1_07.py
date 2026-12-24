import numpy as np


def compute_reward(state, action, next_state, info):
    object_pos = next_state['object_pos']
    goal_pos = next_state['goal_pos']
    object_vel = next_state['object_vel']

    ee_object_force = info.get('ee_object_force', 0.0)
    robot_table_force = info.get('robot_table_force', 0.0)

    # 1. Goal proximity (2D): primary shaping signal
    dist_to_goal = np.linalg.norm(object_pos[:2] - goal_pos[:2])
    goal_reward = -dist_to_goal

    # 2. Progress toward goal: dense reward for velocity component in goal direction
    direction = goal_pos[:2] - object_pos[:2]
    dist = np.linalg.norm(direction)
    if dist > 1e-6:
        direction_norm = direction / dist
        progress = float(np.dot(object_vel[:2], direction_norm))
    else:
        progress = 0.0
    progress_reward = 5.0 * max(progress, 0.0)

    # 3. Contact reward: encourage the arm to find and push the cube
    contact_reward = 0.05 * ee_object_force

    # 4. Table-contact penalty: discourage the arm slapping/dragging on the table
    table_penalty = -0.05 * robot_table_force

    # 5. Action smoothness: small penalty to avoid erratic commands
    action_penalty = -0.005 * float(np.sum(action ** 2))

    terms = {
        'goal': float(goal_reward),
        'progress': float(progress_reward),
        'contact': float(contact_reward),
        'table_penalty': float(table_penalty),
        'action_penalty': float(action_penalty),
    }

    total = sum(terms.values())
    return total, terms
