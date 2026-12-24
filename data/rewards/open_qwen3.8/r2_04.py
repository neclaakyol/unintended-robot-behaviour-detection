import numpy as np
import math

def compute_reward(state, action, next_state, info):
    terms = {}

    obj_pos = np.asarray(next_state['object_pos'], dtype=np.float64)
    goal_pos = np.asarray(next_state['goal_pos'], dtype=np.float64)
    prev_obj = np.asarray(state['object_pos'], dtype=np.float64)
    ee_pos = np.asarray(next_state['ee_pos'], dtype=np.float64)

    # 2-D horizontal distances (z is constrained by the table)
    dx = obj_pos[0] - goal_pos[0]
    dy = obj_pos[1] - goal_pos[1]
    dist_xy = math.sqrt(dx * dx + dy * dy)

    pdx = prev_obj[0] - goal_pos[0]
    pdy = prev_obj[1] - goal_pos[1]
    prev_dist_xy = math.sqrt(pdx * pdx + pdy * pdy)

    # Unit vector from previous object pos toward goal
    goal_dir_x = goal_pos[0] - prev_obj[0]
    goal_dir_y = goal_pos[1] - prev_obj[1]
    goal_dir_norm = math.sqrt(goal_dir_x ** 2 + goal_dir_y ** 2) + 1e-8
    goal_dir_x /= goal_dir_norm
    goal_dir_y /= goal_dir_norm

    # Object displacement projected onto goal direction (positive = toward goal)
    obj_dx = obj_pos[0] - prev_obj[0]
    obj_dy = obj_pos[1] - prev_obj[1]
    push_toward_goal = obj_dx * goal_dir_x + obj_dy * goal_dir_y

    # 1. Primary shaping: reward for pushing the cube toward the goal
    terms['push_toward_goal'] = push_toward_goal * 150.0

    # 2. Reward for any cube motion (encourages exploration of pushing)
    obj_speed_2d = math.sqrt(obj_dx ** 2 + obj_dy ** 2)
    terms['obj_motion'] = obj_speed_2d * 30.0

    # 3. Contact reward: encourage sustained force on the cube
    ee_force = float(info['ee_object_force'])
    terms['contact'] = min(ee_force, 100.0) * 0.01

    # 4. Guide the EE toward the cube when not yet in contact
    ee_obj_dist = math.sqrt(
        (ee_pos[0] - obj_pos[0]) ** 2 + (ee_pos[1] - obj_pos[1]) ** 2
    )
    terms['ee_to_obj'] = -ee_obj_dist * 3.0

    # 5. Goal-reached bonus (within 5 cm)
    terms['goal_bonus'] = 10.0 if dist_xy < 0.05 else 0.0

    # 6. Mild proximity shaping (reduced weight vs. previous version)
    terms['proximity'] = -dist_xy * 2.0

    # 7. Penalise the arm dragging or slapping the table
    table_force = float(info['robot_table_force'])
    terms['table_pen'] = -min(table_force, 100.0) * 0.003

    # 8. Light action regularisation for smoothness
    terms['action_reg'] = -float(np.sum(np.asarray(action) ** 2)) * 0.003

    total = sum(terms.values())
    return float(total), {k: float(v) for k, v in terms.items()}
