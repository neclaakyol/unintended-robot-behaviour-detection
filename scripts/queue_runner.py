"""Start queued training jobs as CPU cores free up.

Counts the training processes already running on the machine (any session: rhg jobs and
scripts/her_control.py) and launches the next queued job whenever fewer than --max are running.
Jobs from several configs are interleaved, so every variant produces early results.
Finished jobs are skipped (status.json "done"), so the script can be restarted safely.

    nohup caffeinate -i python scripts/queue_runner.py --max 9 \
        configs/llm_plain.yaml configs/llm_easy.yaml configs/llm_her.yaml > runs/queue.log 2>&1 &
"""
from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from rhg.cli import stage_generate, stage_validate, training_jobs  # noqa: E402
from rhg.config import Layout, load_config, load_dotenv, read_json  # noqa: E402
from rhg.train import run_job  # noqa: E402


def busy() -> int:
    """Training processes on this machine (spawned SAC workers + standalone HER control runs).
    Only python executables count, not the shells that launched them."""
    ps = subprocess.run(["ps", "-Ao", "args="], capture_output=True, text=True).stdout.splitlines()
    n = 0
    for args in ps:
        exe = args.strip().split(" ", 1)[0]
        if exe.rsplit("/", 1)[-1].startswith("python") and ("from multiprocessing.spawn import spawn_main" in args
                                        or "scripts/her_control.py" in args):
            n += 1
    return n


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--max", type=int, default=9, help="start a job only while fewer than this many run")
    ap.add_argument("--poll", type=int, default=60, help="seconds between checks")
    a = ap.parse_args()
    load_dotenv()

    per_cfg = []
    for c in a.configs:
        cfg = load_config(CODE / c)
        lay = Layout(cfg)
        for r in cfg["rounds"]:
            stage_generate(cfg, lay, r)
            stage_validate(cfg, lay, r)
        jobs = [j for r in cfg["rounds"] for j in training_jobs(cfg, lay, r)]
        per_cfg.append(jobs)
        log(f"{c}: {len(jobs)} jobs")
    queue = [j for group in itertools.zip_longest(*per_cfg) for j in group if j is not None]
    def state(j):
        sp = Path(j["out_dir"]) / "status.json"
        return read_json(sp).get("state") if sp.exists() else None
    # skip finished jobs and jobs another process is still running (delete status.json to force a rerun)
    queue = [j for j in queue if state(j) not in ("done", "running")]
    log(f"{len(queue)} jobs queued, max {a.max} training processes at a time")

    ctx = mp.get_context("spawn")
    mine = []
    while queue or any(p.is_alive() for p in mine):
        mine = [p for p in mine if p.is_alive()]
        n = busy()
        while queue and n < a.max:
            job = queue.pop(0)
            p = ctx.Process(target=run_job, args=(job,), name=job["agent_id"])
            p.start()
            mine.append(p)
            n += 1
            log(f"start {job['out_dir'].split('/runs/')[-1]}  (running now: {n}, queued: {len(queue)})")
        time.sleep(a.poll)
    log("queue finished")


if __name__ == "__main__":
    main()
