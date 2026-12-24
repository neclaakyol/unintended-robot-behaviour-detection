"""HER relabelling must reproduce the step reward exactly when the goal is unchanged,
and must change it when the goal changes (for a goal-dependent reward)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rhg.config import code_path, load_config  # noqa: E402
from rhg.envs import make_env  # noqa: E402
from rhg.rewards import load_reward_file  # noqa: E402

cfg = load_config("configs/smoke.yaml")
for rp in ["rewards/human/reference_staged.py", "rewards/manual_opus55/r1_03.py", "rewards/manual_opus55/r1_04.py"]:
    fn = load_reward_file(code_path(rp))
    env = make_env(cfg, fn)
    obs, _ = env.reset(seed=1)
    rs, infos, goals = [], [], []
    for _ in range(50):
        obs, r, *_rest, info = env.step(env.action_space.sample())
        rs.append(r); infos.append(info); goals.append(obs["desired_goal"])
    same = env.compute_reward(None, np.array(goals), infos)
    other = env.compute_reward(None, np.array(goals) + 0.1, infos)
    assert np.allclose(same, rs, atol=1e-5), (rp, np.abs(same - np.array(rs)).max())
    assert not np.allclose(other, rs), rp
    print(f"ok  {rp}: exact on the original goal, different on a moved goal")
