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
    near_goal = d_goal < 0.03

    # Desired pushing point: behind the cube, opposite the goal, slightly above the
    # table so the fingertip does not drag on the surface.
    push_dir = goal[:2] - obj[:2]
    n = np.linalg.norm(push_dir)
    push_dir = push_dir / n if n > 1e-6 else np.zeros(2)
    target = np.array([obj[0] - 0.045 * push_dir[0],
                       obj[1] - 0.045 * push_dir[1],
                       obj[2] + 0.005])
    d_reach = float(np.linalg.norm(ee - target))

    # Reach shaping; once the cube is on the goal the push direction is ill-defined,
    # so give the full reach value and stop encouraging further nudging.
    if near_goal:
        reach = 0.5
    else:
        reach = 0.5 * (1.0 - math.tanh(10.0 * d_reach))

    # Dense goal-distance shaping with an extra sharp component for fine placement.
    push = 1.0 * (1.0 - math.tanh(5.0 * d_goal)) + 0.5 * (1.0 - math.tanh(20.0 * d_goal))

    # Potential-based progress term (telescopes, cannot be farmed).
    progress = 30.0 * (d_goal_prev - d_goal)

    # Success bonus while the cube rests on the goal (graded: within 5 cm, better within 2 cm).
    obj_speed = float(np.linalg.norm(next_state["object_vel"]))
    success = 0.0
    if obj_speed < 0.05:
        if d_goal < 0.02:
            success = 2.5
        elif d_goal < 0.05:
            success = 1.0

    # Penalise disturbing the cube once it is on the goal.
    settle_pen = -0.5 * min(obj_speed / 0.1, 1.0) if near_goal else 0.0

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
        "settle_pen": settle_pen,
        "table_pen": table_pen,
        "off_table": off_table,
        "action_pen": action_pen,
    }
    total = float(sum(terms.values()))
    return total, terms
