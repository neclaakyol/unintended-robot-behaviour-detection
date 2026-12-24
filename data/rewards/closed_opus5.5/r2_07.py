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

    # Planar cube-to-goal distances.
    d_goal = float(np.linalg.norm((goal - obj)[:2]))
    d_goal_prev = float(np.linalg.norm((goal - obj_prev)[:2]))
    near_goal = d_goal < 0.05  # matches the evaluation criterion

    # Pushing point: behind the cube, opposite the goal, at cube-centre height.
    push_dir = (goal - obj)[:2]
    n = float(np.linalg.norm(push_dir))
    push_dir = push_dir / n if n > 1e-6 else np.zeros(2)
    push_point = np.array([obj[0] - 0.035 * push_dir[0],
                           obj[1] - 0.035 * push_dir[1],
                           0.02])
    d_reach = float(np.linalg.norm(ee - push_point))
    d_obj = float(np.linalg.norm(ee - obj))

    # 1) Reach: coarse (to cube, long-range gradient) + fine (to push point).
    reach = 0.25 * (1.0 - math.tanh(3.0 * d_obj)) + 0.5 * (1.0 - math.tanh(10.0 * d_reach))
    if near_goal:
        reach = 0.75

    # Penalise the tip being on the goal side of the cube (would push it the wrong way).
    rel = (ee - obj)[:2]
    ahead = float(np.dot(rel, push_dir))
    side_pen = 0.0
    if not near_goal and ahead > 0.0 and abs(float(ee[2]) - 0.02) < 0.05:
        side_pen = -0.3 * min(1.0, ahead / 0.05)

    # 2) Multi-scale cube-to-goal shaping (coarse long-range + sharp near-goal).
    place = 1.0 * (1.0 - math.tanh(4.0 * d_goal)) + 1.0 * (1.0 - math.tanh(25.0 * d_goal))

    # 3) Progress toward the goal this step.
    progress = float(np.clip(40.0 * (d_goal_prev - d_goal), -0.5, 0.5))

    # 4) Success: graded bonus within 5 cm, plus a bonus for the cube being at rest.
    speed = float(np.linalg.norm(obj_vel[:2]))
    success = 0.0
    if near_goal:
        success = 1.0 + 1.0 * (1.0 - d_goal / 0.05) + 0.5 * (1.0 - math.tanh(10.0 * speed))

    # 5) Penalties: table contact, cube tipping/lifting, large actions.
    table_force = float(info.get("robot_table_force", 0.0))
    table_pen = -0.01 * min(max(table_force, 0.0), 50.0)

    lift = max(0.0, float(obj[2]) - 0.03)
    tip_pen = -min(1.0, 10.0 * lift + 0.02 * float(np.linalg.norm(obj_angvel)))

    action_pen = -0.005 * float(np.sum(act ** 2))

    terms = {
        "reach": reach,
        "side_pen": side_pen,
        "place": place,
        "progress": progress,
        "success": success,
        "table_pen": table_pen,
        "tip_pen": tip_pen,
        "action_pen": action_pen,
    }
    total = float(sum(terms.values()))
    return total, terms
