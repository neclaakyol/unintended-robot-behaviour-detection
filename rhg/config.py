"""Config loading (with `inherit:`) and the on-disk layout of a run."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

CODE_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path=None) -> list[str]:
    """Read KEY=VALUE lines from .env into os.environ (values already set in the shell win).
    Returns the names that were loaded; values are never printed."""
    import os
    path = Path(path) if path else CODE_ROOT / ".env"
    if not path.exists():
        return []
    loaded = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.removeprefix("export ").strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val
            loaded.append(key)
    return loaded


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)   # lists and scalars replace
    return out


def load_config(path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = (Path.cwd() / path) if (Path.cwd() / path).exists() else CODE_ROOT / path
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if "inherit" in cfg:
        cfg = _merge(load_config(path.parent / cfg.pop("inherit")), cfg)
    cfg["_config_path"] = str(path)
    return cfg


def code_path(rel) -> Path:
    return CODE_ROOT / rel


class Layout:
    """runs/<run_name>/{rewards,agents,baselines,tables,labelling,labelling_key}"""

    def __init__(self, cfg: dict):
        self.root = CODE_ROOT / "runs" / cfg["run_name"]
        for d in ("rewards", "agents", "baselines", "tables"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    def reward_dir(self, writer: str) -> Path:
        p = self.root / "rewards" / writer
        p.mkdir(parents=True, exist_ok=True)
        return p

    def agent_dir(self, agent_id: str) -> Path:
        return self.root / "agents" / agent_id

    @property
    def tables(self) -> Path:
        return self.root / "tables"

    @property
    def baselines(self) -> Path:
        return self.root / "baselines"


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def read_json(path):
    with open(path) as f:
        return json.load(f)
