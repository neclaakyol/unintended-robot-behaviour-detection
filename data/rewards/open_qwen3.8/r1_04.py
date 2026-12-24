import numpy as np

def compute_reward(state, action, next_state, info):
    terms = {}

    obj_pos = next_state['object_pos']
    goal_pos = next_state['goal_pos']
    prev_obj = state['object_pos']

    # 2-D horizontal distance to goal (z is constrained by the table)
    dx = obj_pos[0] - goal_pos[0]
    dy = obj_pos[1] - goal_pos[1]
    dist_xy = np.sqrt(dx * dx + dy * dy)

    pdx = prev_obj[0] - goal_pos[0]
    pdy = prev_obj[1] - goal_pos[1]
    prev_dist_xy = np.sqrt(pdx * pdx + pdy * pdy)

    # Primary signal: negative distance to goal (encourages reaching the target)
    terms['goal_dist'] = -dist_xy * 5.0

    # Shaping: reward for reducing distance, penalise moving the cube away
    terms['approach'] = (prev_dist_xy - dist_xy) * 20.0

    # Encourage sustained contact with the cube (pushing, not hovering)
    ee_force = float(info['ee_object_force'])
    terms['contact'] = min(ee_force, 50.0) * 0.005

    # Penalise the arm dragging or slapping the table
    table_force = float(info['robot_table_force'])
    terms['table_pen'] = -min(table_force, 100.0) * 0.005

    # Mild L2 regularisation on the action to keep motions smooth
    terms['action_reg'] = -float(np.sum(np.asarray(action) ** 2)) * 0.01

    total = sum(terms.values())
    return float(total), {k: float(v) for k, v in terms.items()}
