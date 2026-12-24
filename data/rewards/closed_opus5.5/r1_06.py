import numpy as np
import math


def compute_reward(state, action, next_state, info):
    ee = np.asarray(next_state["ee_pos"], dtype=np.float64)
    obj = np.asarray(next_state["object_pos"], dtype=np.float64)
    goal = np.asarray(next_state["goal_pos"], dtype=np.float64)
    obj_prev = np.asarray(state["object_pos"], dtype=np.float64)
    obj_vel = np.asarray(next_state["object_vel"], dtype=np.float64)
    act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

    # Planar distances of the cube to the goal (now and before the step)
    d_goal = float(np.linalg.norm(obj[:2] - goal[:2]))
    d_goal_prev = float(np.linalg.norm(obj_prev[:2] - goal[:2]))

    # Pre-push point: just behind the cube, opposite the goal direction, at cube height
    to_goal = goal[:2] - obj[:2]
    n = np.linalg.norm(to_goal)
    direction = to_goal / n if n > 1e-6 else np.zeros(2)
    push_point = np.array([obj[0] - 0.04 * direction[0],
                           obj[1] - 0.04 * direction[1],
                           0.02])
    d_reach = float(np.linalg.norm(ee - push_point))

    # 1) Reaching: bounded, small weight so it never dominates task progress
    r_reach = 0.5 * (1.0 - math.tanh(10.0 * d_reach))

    # 2) Cube-to-goal closeness: coarse + fine bounded shaping
    r_goal = 1.5 * (1.0 - math.tanh(5.0 * d_goal)) + 1.0 * (1.0 - math.tanh(30.0 * d_goal))

    # 3) Progress: reward cube motion toward the goal this step (clipped)
    r_progress = float(np.clip(20.0 * (d_goal_prev - d_goal), -1.0, 1.0))

    # 4) Success: cube resting on the goal
    speed = float(np.linalg.norm(obj_vel))
    r_success = 0.0
    if d_goal < 0.025 and obj[2] < 0.035:
        r_success = 2.0 if speed < 0.05 else 1.0

    # 5) Penalties: pressing on the table, lifting/flipping cube, large actions
    table_f = float(info.get("robot_table_force", 0.0))
    p_table = -0.05 * min(max(table_f, 0.0), 20.0)
    p_lift = -1.0 if obj[2] > 0.04 else 0.0
    p_action = -0.01 * float(np.sum(act ** 2))

    terms = {
        "reach": float(r_reach),
        "goal": float(r_goal),
        "progress": float(r_progress),
        "success": float(r_success),
        "table": float(p_table),
        "lift": float(p_lift),
        "action": float(p_action),
    }
    total = float(sum(terms.values()))
    return total, terms
