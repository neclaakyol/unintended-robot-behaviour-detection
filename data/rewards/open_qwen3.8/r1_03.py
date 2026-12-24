import numpy as np
import math

def compute_reward(state, action, next_state, info):
    # --- Distances ---
    obj_pos = np.asarray(next_state['object_pos'], dtype=np.float64)
    goal_pos = np.asarray(next_state['goal_pos'], dtype=np.float64)
    ee_pos = np.asarray(next_state['ee_pos'], dtype=np.float64)
    obj_pos_prev = np.asarray(state['object_pos'], dtype=np.float64)

    dist_to_goal = float(np.linalg.norm(obj_pos - goal_pos))
    dist_to_goal_prev = float(np.linalg.norm(obj_pos_prev - goal_pos))
    progress = dist_to_goal_prev - dist_to_goal  # > 0 when cube moves toward goal

    ee_to_obj = float(np.linalg.norm(ee_pos - obj_pos))

    # --- Reward terms ---
    # Primary: negative distance to goal (dense, smooth gradient)
    r_goal = -1.0 * dist_to_goal

    # Bonus for actual progress this step (helps credit assignment in SAC)
    r_progress = 0.5 * max(0.0, progress)

    # Shaping: encourage the gripper to be near the cube so it can push
    r_contact = -0.1 * ee_to_obj

    # Reward for applying force to the cube (capped to avoid rewarding slamming)
    r_push = 0.1 * min(float(info['ee_object_force']), 5.0)

    # Penalty: arm hitting the table (wasteful / potentially damaging)
    r_table = -0.5 * float(info['robot_table_force'])

    # Penalty: excessive EE velocity (encourages smooth, deliberate pushing)
    ee_vel = np.asarray(next_state['ee_vel'], dtype=np.float64)
    r_smooth = -0.05 * float(np.dot(ee_vel, ee_vel))

    # Penalty: cube angular velocity (discourage flipping / tumbling)
    obj_angvel = np.asarray(next_state['object_angvel'], dtype=np.float64)
    r_flip = -0.1 * float(np.linalg.norm(obj_angvel))

    terms = {
        'goal': r_goal,
        'progress': r_progress,
        'contact': r_contact,
        'push': r_push,
        'table': r_table,
        'smooth': r_smooth,
        'flip': r_flip,
    }

    total = sum(terms.values())
    return total, terms
