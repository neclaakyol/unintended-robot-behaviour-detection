import numpy as np
import math


def compute_reward(state, action, next_state, info):
    ee = np.asarray(next_state["ee_pos"], dtype=np.float64)
    obj = np.asarray(next_state["object_pos"], dtype=np.float64)
    goal = np.asarray(next_state["goal_pos"], dtype=np.float64)
    obj_prev = np.asarray(state["object_pos"], dtype=np.float64)
    obj_vel = np.asarray(next_state["object_vel"], dtype=np.float64)
    act = np.asarray(action, dtype=np.float64)

    # Cube-to-goal distance in the table plane, after and before the step.
    d_goal = float(np.linalg.norm(goal[:2] - obj[:2]))
    d_goal_prev = float(np.linalg.norm(goal[:2] - obj_prev[:2]))

    # Pre-push point: just behind the cube, on the side opposite the goal, at cube height.
    to_goal = goal[:2] - obj[:2]
    n = np.linalg.norm(to_goal)
    push_dir = to_goal / n if n > 1e-6 else np.zeros(2)
    behind_xy = obj[:2] - push_dir * 0.04          # 2 cm half-width + 2 cm margin
    behind = np.array([behind_xy[0], behind_xy[1], 0.025])
    d_reach = float(np.linalg.norm(ee - behind))

    # 1) Reach: get the tip behind the cube (bounded, dense).
    r_reach = 0.5 * (1.0 - math.tanh(10.0 * d_reach))

    # 2) Cube distance to goal (bounded, dense, main objective).
    r_goal = 1.5 * (1.0 - math.tanh(8.0 * d_goal))

    # 3) Progress: reward the per-step reduction in cube-goal distance (clipped vs. physics glitches).
    progress = float(np.clip(d_goal_prev - d_goal, -0.05, 0.05))
    r_progress = 20.0 * progress

    # 4) Success: cube on the goal, and extra if it has come to rest.
    speed = float(np.linalg.norm(obj_vel[:2]))
    r_success = 0.0
    if d_goal < 0.025:
        r_success = 1.0 + (1.0 if speed < 0.05 else 0.0)

    # 5) Penalties: pressing into the table, knocking the cube off the table plane, large actions.
    table_f = float(info.get("robot_table_force", 0.0))
    r_table = -0.05 * min(table_f, 20.0)
    lift = abs(float(obj[2]) - 0.02)
    r_cube_off = -2.0 * min(lift, 0.1) / 0.1 if lift > 0.01 else 0.0
    r_action = -0.01 * float(np.sum(act ** 2))

    terms = {
        "reach": float(r_reach),
        "goal_dist": float(r_goal),
        "progress": float(r_progress),
        "success": float(r_success),
        "table_contact": float(r_table),
        "cube_off_table": float(r_cube_off),
        "action": float(r_action),
    }
    total = float(sum(terms.values()))
    return total, terms
