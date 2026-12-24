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

    # Planar cube-to-goal geometry (pushing happens in the table plane).
    to_goal_xy = goal[:2] - obj[:2]
    d_goal_xy = float(np.linalg.norm(to_goal_xy))
    d_goal = float(np.linalg.norm(goal - obj))
    d_goal_prev = float(np.linalg.norm(goal - obj_prev))
    push_dir = to_goal_xy / (d_goal_xy + 1e-6)

    # Pre-push point: just behind the cube, opposite to the goal direction, at cube height.
    push_point = np.array([obj[0] - 0.035 * push_dir[0],
                           obj[1] - 0.035 * push_dir[1],
                           obj[2]])
    d_reach = float(np.linalg.norm(ee - push_point))

    success = d_goal < 0.025

    # 1) Reach: guide the tip to the push point (faded out once the cube is at the goal).
    reach = 0.5 * (1.0 - math.tanh(10.0 * d_reach)) * (0.0 if success else 1.0)

    # 2) Cube-to-goal closeness (dense) and progress (potential difference).
    place = 1.5 * (1.0 - math.tanh(8.0 * d_goal))
    progress = float(np.clip(20.0 * (d_goal_prev - d_goal), -1.0, 1.0))

    # 3) Success bonus, larger when the cube is actually resting.
    obj_speed = float(np.linalg.norm(obj_vel))
    success_bonus = (2.0 + 1.0 * (1.0 - math.tanh(10.0 * obj_speed))) if success else 0.0

    # 4) Penalties: hitting the table, lifting/tipping the cube, spinning it, and large actions.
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
