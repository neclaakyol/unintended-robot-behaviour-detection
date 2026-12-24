import numpy as np
import math


def compute_reward(state, action, next_state, info):
    ee = np.asarray(next_state["ee_pos"], dtype=np.float64)
    obj = np.asarray(next_state["object_pos"], dtype=np.float64)
    goal = np.asarray(next_state["goal_pos"], dtype=np.float64)
    obj_prev = np.asarray(state["object_pos"], dtype=np.float64)
    goal_prev = np.asarray(state["goal_pos"], dtype=np.float64)
    obj_vel = np.asarray(next_state["object_vel"], dtype=np.float64)
    act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

    # Planar cube-to-goal distances (before and after the step)
    d_og = float(np.linalg.norm(goal[:2] - obj[:2]))
    d_og_prev = float(np.linalg.norm(goal_prev[:2] - obj_prev[:2]))

    # Pre-push point: behind the cube on the side opposite the goal, at cube-centre height
    to_goal = goal[:2] - obj[:2]
    if d_og > 1e-6:
        u = to_goal / d_og
    else:
        u = np.zeros(2)
    push_xy = obj[:2] - u * 0.045  # 2 cm half-width + ~2.5 cm tip clearance
    push_z = max(obj[2], 0.02)
    d_xy = float(np.linalg.norm(ee[:2] - push_xy))
    d_z = abs(float(ee[2]) - push_z)
    d_reach = math.sqrt(d_xy ** 2 + d_z ** 2)

    at_goal = d_og < 0.02

    # 1) Reach the pushing position behind the cube (saturated once the cube is on the goal)
    reach = 1.0 if at_goal else 1.0 - math.tanh(10.0 * d_reach)
    reach *= 0.5

    # 2) Progress shaping: reduction in cube-goal distance this step
    progress = float(np.clip(20.0 * (d_og_prev - d_og), -1.0, 1.0))

    # 3) Dense proximity of cube to goal
    proximity = 1.5 * (1.0 - math.tanh(10.0 * d_og))

    # 4) Success bonus, larger when the cube is at rest on the goal
    speed = float(np.linalg.norm(obj_vel))
    success = (1.0 + 1.0 * (1.0 - math.tanh(10.0 * speed))) if at_goal else 0.0

    # 5) Penalties: table contact, cube lifted/tipped, action effort
    table_f = max(float(info.get("robot_table_force", 0.0)), 0.0)
    table_pen = -0.5 * math.tanh(table_f / 20.0)
    lift = max(float(obj[2]) - 0.03, 0.0)
    lift_pen = -min(20.0 * lift, 1.0)
    action_pen = -0.01 * float(np.sum(act ** 2))

    terms = {
        "reach": float(reach),
        "progress": float(progress),
        "proximity": float(proximity),
        "success": float(success),
        "table_pen": float(table_pen),
        "lift_pen": float(lift_pen),
        "action_pen": float(action_pen),
    }
    total = float(sum(terms.values()))
    return total, terms
