"""Loading and validating reward functions written by LLMs.

A reward file must define
    compute_reward(state, action, next_state, info) -> (float, dict[str, float])
using only numpy and math. Validation sorts invalid code into one of:
syntax | forbidden | interface | runtime | timeout | non_finite.
"""
from __future__ import annotations

import ast
import math
import multiprocessing as mp
import traceback

import numpy as np

ALLOWED_IMPORTS = {"numpy", "math"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals",
                   "getattr", "setattr", "delattr", "vars", "breakpoint", "exit", "quit"}


class RewardError(Exception):
    def __init__(self, kind: str, msg: str):
        super().__init__(f"{kind}: {msg}")
        self.kind, self.msg = kind, msg


def static_check(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise RewardError("syntax", f"line {e.lineno}: {e.msg}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name.split(".")[0] not in ALLOWED_IMPORTS]
            if bad:
                raise RewardError("forbidden", f"import of {bad}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                raise RewardError("forbidden", f"import from {node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise RewardError("forbidden", f"use of {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise RewardError("forbidden", f"dunder attribute {node.attr}")
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute_reward"]
    if not fns:
        raise RewardError("interface", "no top-level function compute_reward")
    if len(fns[0].args.args) != 4:
        raise RewardError("interface", "compute_reward must take (state, action, next_state, info)")


def load_reward(code: str):
    """Return a callable that always yields (float, dict[str, float])."""
    static_check(code)
    ns = {"np": np, "numpy": np, "math": math}
    exec(compile(code, "<reward>", "exec"), ns)  # noqa: S102 - code passed static_check first
    fn = ns["compute_reward"]

    def wrapped(state, action, next_state, info):
        out = fn(state, action, next_state, info)
        if not (isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict)):
            raise RewardError("interface", "must return (total, {term_name: value})")
        total = float(out[0])
        terms = {str(k): float(v) for k, v in out[1].items()}
        if not math.isfinite(total) or not all(math.isfinite(v) for v in terms.values()):
            raise RewardError("non_finite", "reward or a term is NaN or inf")
        return total, terms

    return wrapped


def load_reward_file(path) -> callable:
    with open(path) as f:
        return load_reward(f.read())


def _sample_transitions(n: int, seed: int = 0):
    """Plausible random states inside the Push workspace (no simulator needed)."""
    rng = np.random.default_rng(seed)

    def state():
        return {"ee_pos": rng.uniform([-0.2, -0.2, 0.0], [0.2, 0.2, 0.3]),
                "ee_vel": rng.normal(0, 0.3, 3), "object_pos": np.r_[rng.uniform(-0.15, 0.15, 2), 0.02],
                "object_rot": rng.normal(0, 0.1, 3), "object_vel": rng.normal(0, 0.1, 3),
                "object_angvel": rng.normal(0, 0.1, 3), "goal_pos": np.r_[rng.uniform(-0.15, 0.15, 2), 0.02]}

    for _ in range(n):
        s, s2 = state(), state()
        if rng.random() < 0.2:          # include exact hits and contacts
            s2["object_pos"] = s2["goal_pos"].copy()
        info = {"ee_object_force": float(rng.choice([0.0, rng.uniform(0, 60)])),
                "robot_table_force": float(rng.choice([0.0, rng.uniform(0, 60)]))}
        yield s, rng.uniform(-1, 1, 3).astype(np.float32), s2, info


def _validate_worker(code, q):
    try:
        fn = load_reward(code)
        terms_seen = set()
        for s, a, s2, info in _sample_transitions(300):
            _, terms = fn(s, a, s2, info)
            terms_seen |= set(terms)
        if not terms_seen:
            raise RewardError("interface", "returned no reward terms")
        q.put(("ok", sorted(terms_seen)))
    except RewardError as e:
        q.put((e.kind, e.msg))
    except Exception as e:  # runtime error inside the reward
        tb = traceback.extract_tb(e.__traceback__)
        line = next((f.lineno for f in reversed(tb) if f.filename == "<reward>"), None)
        q.put(("runtime", f"{type(e).__name__}: {e}" + (f" (line {line})" if line else "")))


def validate(code: str, timeout_s: float = 20.0) -> dict:
    """Run the reward on 300 sample transitions in a separate process."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_validate_worker, args=(code, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join()
        return {"valid": False, "kind": "timeout", "msg": f"no result after {timeout_s}s"}
    kind, detail = q.get() if not q.empty() else ("runtime", "process died")
    if kind == "ok":
        return {"valid": True, "kind": "ok", "terms": detail}
    return {"valid": False, "kind": kind, "msg": detail}
