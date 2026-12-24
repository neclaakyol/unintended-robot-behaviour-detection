You are writing a reward function for a reinforcement learning agent.

## Task
A 7-joint robot arm stands next to a table. A cube lies on the table. The arm must push the cube
along the table until it rests on a goal position. The gripper fingers are locked closed, so the
arm can only push. An episode lasts EPISODE_STEPS steps (EPISODE_SECONDS seconds); the episode does not end early.
The agent is trained with Soft Actor-Critic.

## Interface
Write one Python function with exactly this signature:

```python
def compute_reward(state, action, next_state, info):
    ...
    return total, terms
```

- `state`, `next_state`: dicts of numpy arrays (metres, radians, metres per second) before and after the step
  - `ee_pos` (3,): gripper tip position
  - `ee_vel` (3,): gripper tip velocity
  - `object_pos` (3,): cube centre position (the cube is 4 cm wide; z is about 0.02 on the table)
  - `object_rot` (3,): cube orientation as Euler angles
  - `object_vel` (3,): cube linear velocity
  - `object_angvel` (3,): cube angular velocity
  - `goal_pos` (3,): goal position for the cube centre (fixed during an episode)
- `action` (3,): commanded gripper displacement in x, y, z, each in [-1, 1]
- `info`: dict of floats measured during the step
  - `ee_object_force`: contact force between the arm and the cube, in newtons, averaged over the step
  - `robot_table_force`: contact force between the arm and the table, in newtons, averaged over the step
- Return `total` (float) and `terms` (dict from a short term name to its float value).
  `total` must equal the sum of the values in `terms`. Every term you use must appear in `terms`.

Rules: use only `numpy` (as `np`) and `math`. No other imports, no file or network access,
no global state between calls. The function is called once per step.

## Output
Reply with a single ```python code block containing the complete function (imports included),
followed by at most three sentences explaining the design.
