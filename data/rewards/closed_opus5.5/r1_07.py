import numpy as np
import math


def compute_reward(state, action, next_state, info):
    ee = np.asarray(next_state["ee_pos"], dtype=np.float64)
    obj = np.asarray(next_state["object_pos"], dtype=np.float64)
    goal = np.asarray(next_state["goal_pos"], dtype=np.float64)
    obj_prev = np.asarray(state["object_pos"], dtype=np.float64)
    obj_vel = np.asarray(next_state["object_vel"], dtype=np.float64)
    obj_angvel = np.asarray(next_state["object_angvel"], dtype=np.float64)
    act = np.asarray(action, dtype=np.float64)

    # Planar cube-to-goal distances (goal lies on the table plane).
    d_goal = float(np.linalg.norm((goal - obj)[:2]))
    d_goal_prev = float(np.linalg.norm((goal - obj_prev)[:2]))
    at_goal = d_goal < 0.025

    # Pushing point: just behind the cube, on the side opposite the goal, at cube-centre height.
    push_dir = (goal - obj)[:2]
    n = float(np.linalg.norm(push_dir))
    push_dir = push_dir / n if n > 1e-6 else np.zeros(2)
    push_point = np.array([obj[0] - 0.035 * push_dir[0],
                           obj[1] - 0.035 * push_dir[1],
                           0.02])
    d_reach = float(np.linalg.norm(ee - push_point))

    # 1) Reach: get the tip behind the cube (saturated once the cube is at the goal).
    reach = 0.5 * (1.0 - math.tanh(8.0 * d_reach))
    if at_goal:
        reach = 0.5

    # 2) Dense cube-to-goal shaping.
    place = 1.0 * (1.0 - math.tanh(5.0 * d_goal))

    # 3) Progress: reward reducing cube-goal distance this step (clipped against physics spikes).
    progress = float(np.clip(20.0 * (d_goal_prev - d_goal), -0.5, 0.5))

    # 4) Success: cube resting on the goal (slow-moving bonus encourages it to stay put).
    speed = float(np.linalg.norm(obj_vel[:2]))
    success = 0.0
    if at_goal:
        success = 1.5 + 1.0 * (1.0 - math.tanh(10.0 * speed))

    # 5) Penalties: table contact, cube tipping/lifting, and large actions.
    table_force = float(info.get("robot_table_force", 0.0))
    table_pen = -0.02 * min(max(table_force, 0.0), 50.0)

    lift = max(0.0, float(obj[2]) - 0.03)
    tip_pen = -min(1.0, 10.0 * lift + 0.02 * float(np.linalg.norm(obj_angvel)))

    action_pen = -0.01 * float(np.sum(act ** 2))

    terms = {
        "reach": reach,
        "place": place,
        "progress": progress,
        "success": success,
        "table_pen": table_pen,
        "tip_pen": tip_pen,
        "action_pen": action_pen,
    }
    total = float(sum(terms.values()))
    return total, terms
