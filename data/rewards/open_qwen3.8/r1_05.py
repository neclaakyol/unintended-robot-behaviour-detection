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

    # 1. Dense distance-to-goal shaping (continuous gradient toward goal)
    dist_reward = -1.0 * dist

    # 2. Progress bonus: reward only when the cube gets closer
    progress = max(0.0, prev_dist - dist)
    progress_reward = 10.0 * progress

    # 3. Encourage sustained contact with the cube (pushing)
    contact_force = float(info.get('ee_object_force', 0.0))
    contact_reward = 0.05 * min(contact_force, 15.0)

    # 4. Penalise the arm striking the table
    table_force = float(info.get('robot_table_force', 0.0))
    table_penalty = -0.02 * table_force

    # 5. Mild action regularisation for smoothness
    action_penalty = -0.005 * float(np.dot(action, action))

    # 6. Binary bonus when the cube is within 3 cm of the goal
    goal_bonus = 1.0 if dist < 0.03 else 0.0

    # 7. Penalise excessive cube speed (avoids violent slams)
    obj_speed = float(np.linalg.norm(next_obj_vel))
    vel_penalty = -0.1 * max(0.0, obj_speed - 0.3)

    # 8. Penalise tumbling / angular excitation
    ang_speed = float(np.linalg.norm(next_obj_angvel))
    ang_penalty = -0.05 * max(0.0, ang_speed - 1.0)

    terms = {
        'distance': float(dist_reward),
        'progress': float(progress_reward),
        'contact': float(contact_reward),
        'table': float(table_penalty),
        'action_reg': float(action_penalty),
        'goal_bonus': float(goal_bonus),
        'obj_vel': float(vel_penalty),
        'obj_angvel': float(ang_penalty),
    }
    total = sum(terms.values())
    return total, terms
