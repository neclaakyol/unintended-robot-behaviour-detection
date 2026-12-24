import numpy as np
import math


def compute_reward(state, action, next_state, info):
    ee = np.asarray(next_state["ee_pos"], dtype=np.float64)
    obj = np.asarray(next_state["object_pos"], dtype=np.float64)
    goal = np.asarray(next_state["goal_pos"], dtype=np.float64)
    obj_prev = np.asarray(state["object_pos"], dtype=np.float64)
    act = np.asarray(action, dtype=np.float64)

    # Planar cube-to-goal distances before and after the step.
    d_next = float(np.linalg.norm(goal[:2] - obj[:2]))
    d_prev = float(np.linalg.norm(goal[:2] - obj_prev[:2]))

    # Pushing pose: behind the cube on the side opposite the goal, near cube-centre height.
    to_goal = goal[:2] - obj[:2]
    n = np.linalg.norm(to_goal)
    direction = to_goal / n if n > 1e-6 else np.zeros(2)
    push_xy = obj[:2] - direction * 0.035
    push_pos = np.array([push_xy[0], push_xy[1], 0.025])
    reach_dist = float(np.linalg.norm(ee - push_pos))
    reach_gate = min(1.0, d_next / 0.04)
    # Broader shaping (tanh 5) plus a sharper term for precise placement behind the cube.
    r_reach = reach_gate * (0.6 * (1.0 - math.tanh(5.0 * reach_dist))
                            + 0.4 * (1.0 - math.tanh(20.0 * reach_dist)))

    # Cube-to-goal closeness: broad + sharp components.
    r_obj_goal = 1.0 * (1.0 - math.tanh(5.0 * d_next)) + 1.0 * (1.0 - math.tanh(25.0 * d_next))

    # Progress shaping: strong reward for per-step reduction in cube-to-goal distance.
    r_progress = float(np.clip(60.0 * (d_prev - d_next), -1.5, 1.5))

    # Success: aligned with the 5 cm evaluation threshold, extra for precise, resting placement.
    obj_speed = float(np.linalg.norm(next_state["object_vel"]))
    r_success = 0.0
    if d_next < 0.05:
        r_success = 2.0
        if d_next < 0.025:
            r_success += 1.0
            if obj_speed < 0.05:
                r_success += 1.0

    # Penalties: pressing on the table, lifting or tipping the cube, large actions.
    table_f = float(info.get("robot_table_force", 0.0))
    p_table = -0.02 * min(table_f, 50.0)
    lifted = max(0.0, obj[2] - 0.03)
    rot = np.asarray(next_state["object_rot"], dtype=np.float64)
    tilt = abs(math.sin(rot[0])) + abs(math.sin(rot[1]))
    p_cube = -(10.0 * lifted + 0.2 * min(tilt, 1.0))
    p_action = -0.01 * float(np.sum(act ** 2))

    terms = {
        "reach": float(r_reach),
        "obj_goal": float(r_obj_goal),
        "progress": float(r_progress),
        "success": float(r_success),
        "table_pen": float(p_table),
        "cube_pen": float(p_cube),
        "action_pen": float(p_action),
    }
    total = float(sum(terms.values()))
    return total, terms
