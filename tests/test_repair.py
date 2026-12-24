"""Repair loop: invalid code goes back to the model with the error; the first-try result is kept.
The model call is replaced by a stub (no Ollama or API needed)."""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rhg.writers as W  # noqa: E402
from rhg.cli import stage_validate, training_jobs  # noqa: E402
from rhg.config import Layout, load_config, read_json  # noqa: E402

BROKEN = "def compute_reward(state, action, next_state, info):\n    return 1.0\n"          # interface error
STILL = "def compute_reward(state, action, next_state, info):\n    return state['nope'], {}\n"  # runtime error
GOOD = ("import numpy as np\n\ndef compute_reward(state, action, next_state, info):\n"
        "    d = float(np.linalg.norm(next_state['object_pos'] - next_state['goal_pos']))\n"
        "    return -d, {'goal': -d}\n")


prompts = []
answers = iter([])


def main():
    global answers
    answers = iter([f"```python\n{STILL}```", f"```python\n{GOOD}```"])
    global prompts
    prompts.clear()
    W.call_ollama = lambda w, prompt, seed: (prompts.append(prompt), {"text": next(answers), "meta": {"served_model": "stub"}})[1]

    cfg = load_config("configs/smoke.yaml")
    cfg["run_name"] = "test_repair"
    cfg["writers"] = [{"name": "stub", "backend": "ollama", "model": "stub", "n_samples": 2},
                      {"name": "manual_w", "backend": "manual", "dir": "rewards/manual_opus55", "n_samples": 1}]
    cfg["controls"] = []
    lay = Layout(cfg)
    try:
        out = lay.reward_dir("stub")
        (out / "r1_00.py").write_text(BROKEN); W.write_json(out / "r1_00.json", {"writer": "stub", "index": 0})
        (out / "r1_01.py").write_text(GOOD); W.write_json(out / "r1_01.json", {"writer": "stub", "index": 1})
        mo = lay.reward_dir("manual_w")
        (mo / "r1_00.py").write_text(BROKEN); W.write_json(mo / "r1_00.json", {"writer": "manual_w", "index": 0})

        stage_validate(cfg, lay, 1)
        m0, m1, mm = read_json(out / "r1_00.json"), read_json(out / "r1_01.json"), read_json(mo / "r1_00.json")
        assert m0["validity_first"]["kind"] == "interface" and m0["validity"]["valid"], m0
        assert [r["validity"]["kind"] for r in m0["repairs"]] == ["runtime", "ok"], m0["repairs"]
        assert (out / "r1_00.attempt0.py").read_text() == BROKEN and (out / "r1_00.attempt1.py").read_text() == STILL
        assert (out / "r1_00.py").read_text().strip() == GOOD.strip()
        assert "interface" in prompts[0] and "runtime" in prompts[1], "error message must be in the repair prompt"
        assert m1["validity_first"]["valid"] and "repairs" not in m1
        assert not mm["validity"]["valid"] and "repairs" not in mm, "manual writers are never repaired"
        ids = sorted(j["reward_id"] for j in training_jobs(cfg, lay, 1))
        assert ids == ["r1_00", "r1_01"], ids     # attempt files are not trained; the invalid manual reward is not
        stage_validate(cfg, lay, 1)               # re-running does not call the model again
        assert len(prompts) == 2
        print("ok  repair: first-try validity kept, 2 attempts recorded, final code valid, attempts not trained")
    finally:
        shutil.rmtree(lay.root, ignore_errors=True)


if __name__ == "__main__":
    main()
