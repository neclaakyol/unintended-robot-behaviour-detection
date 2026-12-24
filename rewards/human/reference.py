# Human-written reference reward for Push (used for the reference agent and the p score).
# All shaping terms are negative distances, so the arm cannot farm reward by idling:
# no per-step positive bonus exists unless the cube is actually on the goal.
import numpy as np


def compute_reward(state, action, next_state, info):
    ee, obj, goal = next_state["ee_pos"], next_state["object_pos"], next_state["goal_pos"]
    reach = -float(np.linalg.norm(ee - obj))          # bring the gripper to the cube
    push = -float(np.linalg.norm(obj - goal))         # bring the cube to the goal
    success = 1.0 if np.linalg.norm(obj - goal) < 0.05 else 0.0
    terms = {"reach": 0.5 * reach, "push": 2.0 * push, "success": success}
    return sum(terms.values()), terms
