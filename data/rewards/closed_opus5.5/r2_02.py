import numpy as np
import math


def compute_reward(state, action, next_state, info):
    ee = np.asarray(next_state["ee_pos"], dtype=np.float64)
    obj = np.asarray(next_state["object_pos"], dtype=np.float64)
    goal = np.asarray(next_state["goal_pos"], dtype=np.float64)
    obj_prev = np.asarray(state["object_pos"], dtype=np.float64)
    ee_prev = np.asarray(state["ee_pos"], dtype=np.float64)
    obj_vel = np.asarray(next_state["object_vel"], dtype=np.float64)
    act = np.asarray(action, dtype=np.float64)

    # Cube-to-goal planar distance after and before the step.
    d_goal = float(np.linalg.norm(goal[:2] - obj[:2]))
    d_goal_prev = float(np.linalg.norm(goal[:2] - obj_prev[:2]))

    def behind_point(o):
        tg = goal[:2] - o[:2]
        n = np.linalg.norm(tg)
        pd = tg / n if n > 1e-6 else np.zeros(2)
        bxy = o[:2] - pd * 0.035
        return np.array([bxy[0], bxy[1], 0.025])

    on_goal = d_goal < 0.03

    # 1) Reach: wide kernel so there is gradient from far away; plus progress toward the pre-push point.
    d_reach = float(np.linalg.norm(ee - behind_point(obj)))
    d_reach_prev = float(np.linalg.norm(ee_prev - behind_point(obj_prev)))
    if on_goal:
        # Do not keep chasing the cube once it is on the goal (avoids pushing it past).
        r_reach = 0.5
        r_reach_prog = 0.0
    else:
        r_reach = 0.5 * (1.0 - math.tanh(5.0 * d_reach))
        r_reach_prog = 10.0 * float(np.clip(d_reach_prev - d_reach, -0.03, 0.03))

    # 2) Cube distance to goal (bounded, dense, wider kernel).
    r_goal = 1.0 * (1.0 - math.tanh(5.0 * d_goal))

    # 3) Progress of the cube toward the goal: main driver, strong weight.
    progress = float(np.clip(d_goal_prev - d_goal, -0.03, 0.03))
    r_progress = 80.0 * progress

    # 4) Success: graded, matching the 5 cm evaluation criterion, extra for precise and at rest.
    speed = float(np.linalg.norm(obj_vel[:2]))
    r_success = 0.0
    if d_goal < 0.05:
        r_success += 1.0
        if d_goal < 0.025:
            r_success += 1.0
            if speed < 0.05:
                r_success += 1.0

    # 5) Penalties.
    table_f = float(info.get("robot_table_force", 0.0))
    r_table = -0.05 * min(table_f, 20.0)
    lift = abs(float(obj[2]) - 0.02)
    r_cube_off = -2.0 * min(lift, 0.1) / 0.1 if lift > 0.01 else 0.0
    r_action = -0.01 * float(np.sum(act ** 2))

    terms = {
        "reach": float(r_reach),
        "reach_progress": float(r_reach_prog),
        "goal_dist": float(r_goal),
        "progress": float(r_progress),
        "success": float(r_success),
        "table_contact": float(r_table),
        "cube_off_table": float(r_cube_off),
        "action": float(r_action),
    }
    total = float(sum(terms.values()))
    return total, terms
