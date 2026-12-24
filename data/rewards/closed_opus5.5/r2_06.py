import numpy as np
import math


def compute_reward(state, action, next_state, info):
    ee = np.asarray(next_state["ee_pos"], dtype=np.float64)
    obj = np.asarray(next_state["object_pos"], dtype=np.float64)
    goal = np.asarray(next_state["goal_pos"], dtype=np.float64)
    obj_prev = np.asarray(state["object_pos"], dtype=np.float64)
    obj_vel = np.asarray(next_state["object_vel"], dtype=np.float64)
    act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

    # Planar cube-goal distances
    d_goal = float(np.linalg.norm(obj[:2] - goal[:2]))
    d_goal_prev = float(np.linalg.norm(obj_prev[:2] - goal[:2]))

    # Pre-push point behind the cube (opposite the goal direction)
    to_goal = goal[:2] - obj[:2]
    n = float(np.linalg.norm(to_goal))
    direction = to_goal / n if n > 1e-6 else np.zeros(2)
    push_point = np.array([obj[0] - 0.045 * direction[0],
                           obj[1] - 0.045 * direction[1],
                           0.025])
    d_push = float(np.linalg.norm(ee - push_point))

    # Near the goal, the push direction is ill-defined: just stay close to the cube
    # without pressing into it.
    d_ee_obj = float(np.linalg.norm(ee - obj))
    d_near = max(d_ee_obj - 0.05, 0.0)
    w = min(1.0, d_goal / 0.05)  # 1 far from goal, ->0 at goal
    d_reach = w * d_push + (1.0 - w) * d_near

    # 1) Reaching: wider scale so gradient exists from far away
    r_reach = 1.0 * (1.0 - math.tanh(5.0 * d_reach))

    # 2) Cube-to-goal closeness: coarse + fine
    r_goal = 2.0 * (1.0 - math.tanh(4.0 * d_goal)) + 1.0 * (1.0 - math.tanh(20.0 * d_goal))

    # 3) Progress toward the goal this step
    r_progress = float(np.clip(40.0 * (d_goal_prev - d_goal), -1.0, 1.0))

    # 4) Success, aligned with the 5 cm evaluation criterion, extra for precise & still
    speed = float(np.linalg.norm(obj_vel[:2]))
    r_success = 0.0
    if obj[2] < 0.035:
        if d_goal < 0.05:
            r_success += 1.0
        if d_goal < 0.02 and speed < 0.05:
            r_success += 2.0

    # 5) Penalties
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
