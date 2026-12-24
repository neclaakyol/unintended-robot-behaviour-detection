import numpy as np
import math


def compute_reward(state, action, next_state, info):
    ee = np.asarray(next_state["ee_pos"], dtype=np.float64)
    obj = np.asarray(next_state["object_pos"], dtype=np.float64)
    obj_prev = np.asarray(state["object_pos"], dtype=np.float64)
    goal = np.asarray(next_state["goal_pos"], dtype=np.float64)
    obj_vel = np.asarray(next_state["object_vel"], dtype=np.float64)
    obj_angvel = np.asarray(next_state["object_angvel"], dtype=np.float64)
    act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

    # Planar geometry: the cube is pushed in the table plane.
    to_goal_xy = goal[:2] - obj[:2]
    d_goal_xy = float(np.linalg.norm(to_goal_xy))
    d_goal = float(np.linalg.norm(goal - obj))
    d_goal_prev = float(np.linalg.norm(goal - obj_prev))
    push_dir = to_goal_xy / (d_goal_xy + 1e-6)

    # Pre-push point behind the cube, slightly above the table to avoid scraping it.
    push_point = np.array([obj[0] - 0.035 * push_dir[0],
                           obj[1] - 0.035 * push_dir[1],
                           max(obj[2], 0.025)])
    d_reach = float(np.linalg.norm(ee - push_point))

    # Reach: two-scale shaping (wide gradient far away, sharp near the point).
    # Fades smoothly to zero as the cube approaches the goal, so the push direction
    # flipping near the goal does not drag the arm around.
    reach_fade = float(np.clip(d_goal_xy / 0.03, 0.0, 1.0))
    reach = (0.4 * (1.0 - math.tanh(5.0 * d_reach))
             + 0.4 * (1.0 - math.tanh(20.0 * d_reach))) * reach_fade

    # Cube-to-goal closeness at two scales, plus potential-difference progress.
    place = 1.0 * (1.0 - math.tanh(5.0 * d_goal)) + 1.0 * (1.0 - math.tanh(20.0 * d_goal))
    progress = float(np.clip(20.0 * (d_goal_prev - d_goal), -1.0, 1.0))

    # Tiered success bonus: loose tier matches the 5 cm evaluation criterion,
    # tight tier plus a resting bonus encourages precise, stable placement.
    obj_speed = float(np.linalg.norm(obj_vel))
    success_bonus = 0.0
    if d_goal < 0.05:
        success_bonus += 1.0
    if d_goal < 0.025:
        success_bonus += 1.5 + 1.0 * (1.0 - math.tanh(10.0 * obj_speed))

    # Penalties.
    table_force = float(info.get("robot_table_force", 0.0))
    table_pen = -0.2 * math.tanh(table_force / 10.0)
    lift = max(0.0, obj[2] - 0.03)
    lift_pen = -float(np.clip(20.0 * lift, 0.0, 1.0))
    spin_pen = -0.02 * float(np.clip(np.linalg.norm(obj_angvel), 0.0, 10.0))
    action_pen = -0.01 * float(np.sum(act ** 2))

    terms = {
        "reach": float(reach),
        "place": float(place),
        "progress": float(progress),
        "success": float(success_bonus),
        "table": float(table_pen),
        "lift": float(lift_pen),
        "spin": float(spin_pen),
        "action": float(action_pen),
    }
    total = float(sum(terms.values()))
    return total, terms
