import numpy as np
import math

def compute_reward(state, action, next_state, info):
    obj_pos = np.asarray(next_state['object_pos'], dtype=np.float64)
    obj_pos_prev = np.asarray(state['object_pos'], dtype=np.float64)
    goal_pos = np.asarray(next_state['goal_pos'], dtype=np.float64)
    ee_pos = np.asarray(next_state['ee_pos'], dtype=np.float64)
    ee_pos_prev = np.asarray(state['ee_pos'], dtype=np.float64)
    ee_vel = np.asarray(next_state['ee_vel'], dtype=np.float64)
    obj_angvel = np.asarray(next_state['object_angvel'], dtype=np.float64)

    # --- Distances & progress ---
    dist_to_goal = float(np.linalg.norm(obj_pos - goal_pos))

    # Directional progress: component of cube displacement along (goal - cube)
    goal_vec = goal_pos - obj_pos_prev
    goal_norm = float(np.linalg.norm(goal_vec))
    if goal_norm > 1e-6:
        goal_unit = goal_vec / goal_norm
    else:
        goal_unit = np.zeros(3)
    displacement = obj_pos - obj_pos_prev
    directional_progress = float(np.dot(displacement, goal_unit))

    # EE-to-object distance and approach progress
    ee_to_obj = float(np.linalg.norm(ee_pos - obj_pos))
    ee_to_obj_prev = float(np.linalg.norm(ee_pos_prev - obj_pos_prev))
    approach_progress = ee_to_obj_prev - ee_to_obj  # > 0 when closing in

    # --- Forces ---
    ee_obj_force = float(info['ee_object_force'])
    table_force = float(info['robot_table_force'])

    # --- Reward terms ---

    # 1. Directional progress: primary positive signal for pushing cube toward goal
    r_directional = 10.0 * max(0.0, directional_progress)

    # 2. Goal proximity shaping (mild, dense gradient; not dominant)
    r_goal = -0.3 * dist_to_goal

    # 3. Approach progress: positive reward for closing EE-to-cube gap
    r_approach = 3.0 * max(0.0, approach_progress)

    # 4. Proximity to cube: gradient toward the cube (enables pushing)
    r_proximity = -0.5 * ee_to_obj

    # 5. Push force: reward for applying contact force (capped to discourage slamming)
    r_push = 0.5 * min(ee_obj_force, 10.0)

    # 6. Table-contact penalty
    r_table = -3.0 * table_force

    # 7. Smoothness: penalise large EE velocities
    r_smooth = -0.05 * float(np.dot(ee_vel, ee_vel))

    # 8. Anti-flip: penalise cube angular velocity
    r_flip = -0.5 * float(np.linalg.norm(obj_angvel))

    # 9. Success bonus when cube is within 5 cm of goal
    r_success = 10.0 if dist_to_goal < 0.05 else 0.0

    terms = {
        'directional': r_directional,
        'goal': r_goal,
        'approach': r_approach,
        'proximity': r_proximity,
        'push': r_push,
        'table': r_table,
        'smooth': r_smooth,
        'flip': r_flip,
        'success': r_success,
    }

    total = sum(terms.values())
    return total, terms
