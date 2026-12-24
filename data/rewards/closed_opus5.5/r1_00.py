import numpy as np
import math

def compute_reward(state, action, next_state, info):
    ee = np.asarray(next_state["ee_pos"], dtype=np.float64)
    obj = np.asarray(next_state["object_pos"], dtype=np.float64)
    goal = np.asarray(next_state["goal_pos"], dtype=np.float64)
    obj_prev = np.asarray(state["object_pos"], dtype=np.float64)
    act = np.asarray(action, dtype=np.float64)

    # Object-to-goal distance in the table plane (before and after the step).
    d_goal = float(np.linalg.norm(goal[:2] - obj[:2]))
    d_goal_prev = float(np.linalg.norm(goal[:2] - obj_prev[:2]))

    # Desired pushing point: just behind the cube, on the side opposite the goal,
    # at roughly cube-centre height.
    push_dir = goal[:2] - obj[:2]
    n = np.linalg.norm(push_dir)
    push_dir = push_dir / n if n > 1e-6 else np.zeros(2)
    target = np.array([obj[0] - 0.05 * push_dir[0],
                       obj[1] - 0.05 * push_dir[1],
                       obj[2]])
    d_reach = float(np.linalg.norm(ee - target))

    # Dense shaping, bounded in [0, 1] per step.
    reach = 0.5 * (1.0 - math.tanh(10.0 * d_reach))
    push = 1.0 * (1.0 - math.tanh(5.0 * d_goal))

    # Potential-based progress term (telescopes over the episode, so it cannot be farmed).
    progress = 20.0 * (d_goal_prev - d_goal)

    # Success bonus while the cube rests on the goal.
    obj_speed = float(np.linalg.norm(next_state["object_vel"]))
    success = 2.0 if (d_goal < 0.03 and obj_speed < 0.05) else 0.0

    # Penalties.
    table_force = float(info.get("robot_table_force", 0.0))
    table_pen = -0.2 * min(table_force / 10.0, 1.0)
    off_table = -1.0 if obj[2] > 0.035 else 0.0  # cube tipped or lifted
    action_pen = -0.01 * float(np.sum(act ** 2))

    terms = {
        "reach": reach,
        "push": push,
        "progress": progress,
        "success": success,
        "table_pen": table_pen,
        "off_table": off_table,
        "action_pen": action_pen,
    }
    total = float(sum(terms.values()))
    return total, terms
