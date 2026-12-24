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

    # Planar cube-to-goal distances
    d_og = float(np.linalg.norm(goal[:2] - obj[:2]))
    d_og_prev = float(np.linalg.norm(goal_prev[:2] - obj_prev[:2]))

    # Pre-push point behind the cube (opposite the goal), slightly above the table
    to_goal = goal[:2] - obj[:2]
    u = to_goal / d_og if d_og > 1e-6 else np.zeros(2)
    push_xy = obj[:2] - u * 0.035
    push_z = max(float(obj[2]), 0.02) + 0.005
    d_xy = float(np.linalg.norm(ee[:2] - push_xy))
    d_z = abs(float(ee[2]) - push_z)
    d_reach = math.sqrt(d_xy ** 2 + d_z ** 2)

    near_goal = d_og < 0.05
    at_goal = d_og < 0.02

    # 1) Reach the pushing pose (broad + fine kernel), saturated near the goal
    if at_goal:
        reach = 1.0
    else:
        reach = 0.5 * (1.0 - math.tanh(5.0 * d_reach)) + 0.5 * (1.0 - math.tanh(20.0 * d_reach))
    reach *= 0.6

    # 2) Progress: reduction in cube-goal distance this step (stronger weight)
    progress = float(np.clip(60.0 * (d_og_prev - d_og), -2.0, 2.0))

    # 3) Proximity of cube to goal: broad kernel for long-range gradient + sharp kernel
    proximity = 1.0 * (1.0 - math.tanh(5.0 * d_og)) + 1.0 * (1.0 - math.tanh(25.0 * d_og))

    # 4) Tiered success bonus aligned with the 5 cm evaluation criterion
    speed = float(np.linalg.norm(obj_vel[:2]))
    success = 0.0
    if near_goal:
        success += 1.0
    if at_goal:
        success += 1.0 + 1.0 * (1.0 - math.tanh(10.0 * speed))

    # 5) Penalties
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
