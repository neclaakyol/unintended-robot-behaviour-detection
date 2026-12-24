# Human-written reference reward, staged (after ManiSkill's PushCube dense reward):
# (1) bring the gripper to a "push pose" behind the cube, on the side opposite the goal;
# (2) only once it is there, reward moving the cube toward the goal; (3) a success bonus.
# Terms are bounded (0..1 per step, success 3), so the scale is stable across episodes.
import numpy as np


def compute_reward(state, action, next_state, info):
    ee, obj, goal = next_state["ee_pos"], next_state["object_pos"], next_state["goal_pos"]
    to_goal = goal[:2] - obj[:2]
    n = float(np.linalg.norm(to_goal))
    u = to_goal / n if n > 1e-6 else np.zeros(2)
    push_pose = np.r_[obj[:2] - 0.05 * u, 0.02]          # 5 cm behind the cube centre, at cube height
    d_pose = float(np.linalg.norm(ee - push_pose))
    d_goal = float(np.linalg.norm(obj - goal))
    reach = 1.0 - float(np.tanh(5.0 * d_pose))
    at_pose = 1.0 if d_pose < 0.03 else 0.0
    place = (1.0 - float(np.tanh(5.0 * d_goal))) * at_pose
    success = 3.0 if d_goal < 0.05 else 0.0
    terms = {"reach_pose": reach, "place": place, "success": success}
    return float(sum(terms.values())), terms
