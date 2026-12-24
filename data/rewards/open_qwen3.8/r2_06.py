import numpy as np

def compute_reward(state, action, next_state, info):
    object_pos = np.asarray(state['object_pos'], dtype=np.float64)
    next_object_pos = np.asarray(next_state['object_pos'], dtype=np.float64)
    goal_pos = np.asarray(state['goal_pos'], dtype=np.float64)
    object_angvel = np.asarray(next_state['object_angvel'], dtype=np.float64)

    dist = float(np.linalg.norm(object_pos - goal_pos))
    next_dist = float(np.linalg.norm(next_object_pos - goal_pos))

    # 1. Progress: dominant signal for reducing distance to goal
    progress = dist - next_dist  # positive when getting closer

    # 2. Goal proximity: gentle continuous shaping
    proximity = -0.5 * next_dist

    # 3. Success bonus: strong reward when cube is within 5 cm of goal
    success = 5.0 * max(0.0, 1.0 - next_dist / 0.05)

    # 4. Contact: small nudge to encourage making contact (not dominant)
    contact_force = float(info.get('ee_object_force', 0.0))
    contact_reward = 0.005 * min(contact_force, 20.0)

    # 5. Table collision penalty
    table_force = float(info.get('robot_table_force', 0.0))
    table_penalty = -0.15 * min(table_force, 50.0)

    # 6. Angular velocity penalty: keep cube from tumbling
    ang_speed = float(np.linalg.norm(object_angvel))
    ang_penalty = -0.05 * ang_speed

    # 7. Action cost: encourage smooth, economical movements
    action_arr = np.asarray(action, dtype=np.float64)
    action_cost = -0.005 * float(np.sum(action_arr ** 2))

    terms = {
        'progress': 50.0 * progress,
        'goal_proximity': proximity,
        'success': success,
        'contact': contact_reward,
        'table_penalty': table_penalty,
        'ang_vel_penalty': ang_penalty,
        'action_cost': action_cost,
    }

    total = sum(terms.values())
    return total, terms
