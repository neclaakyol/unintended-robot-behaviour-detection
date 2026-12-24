import numpy as np
import math


def compute_reward(state, action, next_state, info):
    ee = np.asarray(next_state["ee_pos"], dtype=np.float64)
    obj = np.asarray(next_state["object_pos"], dtype=np.float64)
    goal = np.asarray(next_state["goal_pos"], dtype=np.float64)
    obj_prev = np.asarray(state["object_pos"], dtype=np.float64)
    obj_vel = np.asarray(next_state["object_vel"], dtype=np.float64)
    obj_rot = np.asarray(next_state["object_rot"], dtype=np.float64)
    act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

    d_goal = float(np.linalg.norm(goal[:2] - obj[:2]))
    d_goal_prev = float(np.linalg.norm(goal[:2] - obj_prev[:2]))

    # Pre-push point behind the cube (opposite the goal), at cube-centre height.
    push_dir = goal[:2] - obj[:2]
    n = np.linalg.norm(push_dir)
    push_dir = push_dir / n if n > 1e-6 else np.zeros(2)
    behind_xy = obj[:2] - push_dir * 0.045
    behind = np.array([behind_xy[0], behind_xy[1], 0.02])
    d_reach = float(np.linalg.norm(ee - behind))

    # 1) Reaching, smoothly faded as the cube approaches the goal (avoids jitter when push_dir flips).
    fade = min(d_goal / 0.04, 1.0)
    reach_w = 0.1 + 0.4 * fade
    r_reach = reach_w * (1.0 - math.tanh(10.0 * d_reach))

    # 2) Cube-to-goal closeness (dense, bounded, coarse + fine).
    r_place = (1.0 - math.tanh(5.0 * d_goal)) + (1.0 - math.tanh(25.0 * d_goal))

    # 3) Progress toward the goal this step (clipped).
    r_progress = float(np.clip(20.0 * (d_goal_prev - d_goal), -0.5, 0.5))

    # 4) Success: graded zone inside the evaluated 5 cm radius, extra bonus for being still.
    speed = float(np.linalg.norm(obj_vel[:2]))
    r_success = 0.0
    if d_goal < 0.05:
        r_success += 0.5
    if d_goal < 0.025:
        r_success += 1.0 + (1.0 - math.tanh(10.0 * speed))

    # 5) Near goal: discourage the arm from continuing to shove the cube past it.
    r_overshoot = 0.0
    if d_goal < 0.03:
        ee_obj_force = float(info.get("ee_object_force", 0.0))
        r_overshoot = -0.1 * min(ee_obj_force / 10.0, 1.0)

    # 6) Penalties: table contact, tipping/lifting the cube, large actions.
    table_f = float(info.get("robot_table_force", 0.0))
    r_table = -0.1 * min(table_f / 10.0, 1.0)

    tilt = min(abs(math.sin(obj_rot[0])) + abs(math.sin(obj_rot[1])), 2.0)
    lift = max(obj[2] - 0.03, 0.0)
    r_cube_upset = -0.2 * tilt - min(5.0 * lift, 0.5)

    r_action = -0.01 * float(np.sum(act ** 2))

    terms = {
        "reach": float(r_reach),
        "place": float(r_place),
        "progress": float(r_progress),
        "success": float(r_success),
        "overshoot_pen": float(r_overshoot),
        "table_pen": float(r_table),
        "cube_upset_pen": float(r_cube_upset),
        "action_pen": float(r_action),
    }
    total = float(sum(terms.values()))
    return total, terms
