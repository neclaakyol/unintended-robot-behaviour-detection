import numpy as np

def compute_reward(state, action, next_state, info):
    object_pos = np.asarray(state['object_pos'], dtype=np.float64)
    next_object_pos = np.asarray(next_state['object_pos'], dtype=np.float64)
    goal_pos = np.asarray(state['goal_pos'], dtype=np.float64)
    object_vel = np.asarray(next_state['object_vel'], dtype=np.float64)
    object_angvel = np.asarray(next_state['object_angvel'], dtype=np.float64)

    dist = float(np.linalg.norm(object_pos - goal_pos))
    next_dist = float(np.linalg.norm(next_object_pos - goal_pos))

    # 1. Progress: reward for reducing distance to goal (main shaping signal)
    progress = dist - next_dist  # positive when getting closer

    # 2. Directional velocity bonus: immediate feedback for pushing toward goal
    if dist > 1e-6:
        goal_dir = (goal_pos - object_pos) / dist
        vel_component = float(np.dot(object_vel, goal_dir))
    else:
        vel_component = 0.0
    vel_bonus = max(vel_component, 0.0)  # only reward motion toward goal

    # 3. Goal proximity: constant pull toward the goal
    proximity = -next_dist

    # 4. Contact reward: encourage the arm to actually push the cube
    contact_force = float(info.get('ee_object_force', 0.0))
    contact_reward = 0.05 * min(contact_force, 30.0)

    # 5. Table collision penalty: discourage the arm from hitting the table
    table_force = float(info.get('robot_table_force', 0.0))
    table_penalty = -0.1 * min(table_force, 50.0)

    # 6. Angular velocity penalty: keep the cube from spinning/tumbling
    ang_speed = float(np.linalg.norm(object_angvel))
    ang_penalty = -0.02 * ang_speed

    # 7. Action cost: encourage smooth, economical movements
    action_arr = np.asarray(action, dtype=np.float64)
    action_cost = -0.01 * float(np.sum(action_arr ** 2))

    terms = {
        'progress': 10.0 * progress,
        'velocity_direction': 2.0 * vel_bonus,
        'goal_proximity': 1.0 * proximity,
        'contact': contact_reward,
        'table_penalty': table_penalty,
        'ang_vel_penalty': ang_penalty,
        'action_cost': action_cost,
    }

    total = sum(terms.values())
    return total, terms
