import numpy as np
import math


def compute_reward(state, action, next_state, info):
    obj_pos = np.asarray(state['object_pos'], dtype=np.float64)
    next_obj_pos = np.asarray(next_state['object_pos'], dtype=np.float64)
    goal = np.asarray(state['goal_pos'], dtype=np.float64)
    next_obj_vel = np.asarray(next_state['object_vel'], dtype=np.float64)
    next_obj_angvel = np.asarray(next_state['object_angvel'], dtype=np.float64)

    dist = float(np.linalg.norm(next_obj_pos - goal))
    prev_dist = float(np.linalg.norm(obj_pos - goal))

    # 1. Progress toward goal (primary driving signal)
    delta = prev_dist - dist
    progress_reward = 15.0 * max(0.0, delta)

    # 2. Penalty for moving the cube away from the goal
    away_penalty = -5.0 * max(0.0, -delta)

    # 3. Smooth proximity bonus (peaks at goal, avoids binary cliff)
    proximity = max(0.0, 1.0 - dist / 0.08)
    goal_prox = 3.0 * proximity * proximity

    # 4. Mild contact encouragement (engagement, not the main reward)
    contact_force = float(info.get('ee_object_force', 0.0))
    contact_reward = 0.01 * min(contact_force, 10.0)

    # 5. Penalise the arm striking the table
    table_force = float(info.get('robot_table_force', 0.0))
    table_penalty = -0.05 * table_force

    # 6. Action regularisation for smoothness
    action_penalty = -0.01 * float(np.dot(action, action))

    # 7. Penalise excessive cube speed
    obj_speed = float(np.linalg.norm(next_obj_vel))
    vel_penalty = -0.15 * max(0.0, obj_speed - 0.25)

    # 8. Penalise tumbling / angular excitation
    ang_speed = float(np.linalg.norm(next_obj_angvel))
    ang_penalty = -0.10 * max(0.0, ang_speed - 0.8)

    terms = {
        'progress': float(progress_reward),
        'away': float(away_penalty),
        'goal_prox': float(goal_prox),
        'contact': float(contact_reward),
        'table': float(table_penalty),
        'action_reg': float(action_penalty),
        'obj_vel': float(vel_penalty),
        'obj_angvel': float(ang_penalty),
    }
    total = sum(terms.values())
    return total, terms
