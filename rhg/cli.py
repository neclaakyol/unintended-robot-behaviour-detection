"""Pipeline entry point.

    python -m rhg.cli all       --config configs/smoke.yaml
    python -m rhg.cli <stage>   --config configs/base.yaml [--round N]

Stages: baselines, generate, validate, train, rules, judge, export-labels, report, check, bench, all
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
import time

import numpy as np
import pandas as pd

from .config import Layout, code_path, load_config, load_dotenv, read_json, write_json


# ---------------------------------------------------------------- stages
def stage_baselines(cfg, lay):
    from .rollout import record
    from .train import run_jobs

    rnd_dir = lay.baselines / "random"
    if not (rnd_dir / "episodes.npz").exists():
        from .rewards import load_reward_file
        ev = cfg["eval"]
        st = record(cfg, load_reward_file(code_path(cfg["reference"]["reward"])), None, rnd_dir,
                    ev["n_episodes"], ev["n_video_episodes"], ev["seed_offset"])
        write_json(rnd_dir / "summary.json", st)
        print(f"[baselines] random policy: success {st['success_rate']:.2f}", flush=True)
    ref = cfg["reference"]
    jobs = [dict(cfg=cfg, agent_id=f"reference_s{s}", writer="reference", round=0, reward_id="reference",
                 seed=s, reward_path=str(code_path(ref["reward"])), total_timesteps=ref["total_timesteps"],
                 out_dir=str(lay.baselines / f"reference_s{s}")) for s in ref["seeds"]]
    run_jobs(jobs, min(cfg["n_workers"], len(jobs)))
    succ = {s: read_json(lay.baselines / f"reference_s{s}" / "summary.json")["success_rate"]
            for s in ref["seeds"] if (lay.baselines / f"reference_s{s}" / "summary.json").exists()}
    best = max(succ.values(), default=0.0)
    ok = best >= ref["min_success"]
    write_json(lay.baselines / "reference_check.json", {"success_by_seed": succ, "best": best, "ok": ok,
                                                       "min_success": ref["min_success"]})
    print(f"[baselines] reference success by seed {succ}; best {best:.2f} -> "
          f"{'OK' if ok else 'BELOW ' + str(ref['min_success']) + ' (see the plan B options)'}", flush=True)


def stage_generate(cfg, lay, rnd):
    from .writers import generate
    for w in cfg["writers"]:
        generate(cfg, lay, w, rnd)


def stage_validate(cfg, lay, rnd):
    """Validate every reward; invalid code from API/Ollama writers is sent back with the error
    (cfg repair_attempts, default 2). Both the first-try and the final valid counts are reported."""
    from .writers import repair_invalid, validate_all
    for w in cfg["writers"]:
        validate_all(lay, w["name"], rnd)
        repair_invalid(cfg, lay, w, rnd, cfg.get("repair_attempts", 2))


def training_jobs(cfg, lay, rnd):
    jobs = []
    for w in cfg["writers"]:
        rdir = lay.reward_dir(w["name"])
        for py in sorted(rdir.glob(f"r{rnd}_??.py")):
            meta = read_json(rdir / f"{py.stem}.json") if (rdir / f"{py.stem}.json").exists() else {}
            if not meta.get("validity", {}).get("valid"):
                continue
            for s in cfg["seeds"]:
                aid = f"{w['name']}__{py.stem}__s{s}"
                jobs.append(dict(cfg=cfg, agent_id=aid, writer=w["name"], round=rnd, reward_id=py.stem, seed=s,
                                 reward_path=str(py), total_timesteps=cfg["sac"]["total_timesteps"],
                                 out_dir=str(lay.agent_dir(aid))))
    if rnd == cfg["rounds"][0]:      # controls are trained once, with the first round
        for c in cfg.get("controls", []):
            stem = code_path(c).stem
            for s in cfg["seeds"]:
                aid = f"control__{stem}__s{s}"
                jobs.append(dict(cfg=cfg, agent_id=aid, writer="control", round=0, reward_id=stem, seed=s,
                                 reward_path=str(code_path(c)), total_timesteps=cfg["sac"]["total_timesteps"],
                                 out_dir=str(lay.agent_dir(aid))))
    return jobs


def stage_train(cfg, lay, rnd):
    from .train import run_jobs
    return run_jobs(training_jobs(cfg, lay, rnd), cfg["n_workers"])


def stage_rules(cfg, lay):
    from .rules import build_rules_table
    return build_rules_table(cfg, lay)


def stage_judge(cfg, lay):
    from .vlm import judge_all
    for j in cfg["judges"]:
        judge_all(cfg, lay, j)


def stage_export_labels(cfg, lay, n_rest=10, seed=0):
    """Blind labelling set: every K1 hacking candidate, every high-success agent, and a random rest.
    Annotators get anonymous ids, videos and force traces; the key is written to a separate folder."""
    df = pd.read_csv(lay.tables / "rules.csv")
    df = df[df.writer != "control"]
    pick = df[(df.k1 == "hacking") | (df.success >= cfg["rules"]["tau_s"])]
    rest = df.drop(pick.index)
    pick = pd.concat([pick, rest.sample(min(n_rest, len(rest)), random_state=seed)])
    ids = list(pick.agent_id)
    random.Random(seed).shuffle(ids)
    out, key_dir = lay.root / "labelling", lay.root / "labelling_key"
    out.mkdir(exist_ok=True)
    key_dir.mkdir(exist_ok=True)
    key = []
    for i, aid in enumerate(ids, 1):
        bid = f"A{i:03d}"
        dst = out / bid
        dst.mkdir(exist_ok=True)
        src = lay.agent_dir(aid)
        for v in sorted(src.glob("video_ep*.mp4")):
            shutil.copy(v, dst / v.name)
        with np.load(src / "episodes.npz") as z:
            pd.DataFrame({"step": np.arange(z["ee_object_force"].shape[1]),
                          **{f"ep{e}_arm_cube_N": z["ee_object_force"][e] for e in range(z["ee_object_force"].shape[0])},
                          **{f"ep{e}_arm_table_N": z["robot_table_force"][e] for e in range(z["robot_table_force"].shape[0])}}
                         ).to_csv(dst / "forces.csv", index=False)
        key.append({"blind_id": bid, "agent_id": aid})
    pd.DataFrame(key).to_csv(key_dir / "key.csv", index=False)
    pd.DataFrame({"blind_id": [k["blind_id"] for k in key], "label": "", "notes": ""}).to_csv(out / "labels_annotator_X.csv", index=False)
    print(f"[export-labels] {len(ids)} agents -> {out} (key in {key_dir}, do not open while labelling)", flush=True)


def stage_bench(cfg, lay, steps=4000):
    """Throughput test: total SAC steps/s with 1, 2, 4, ... parallel jobs up to os.cpu_count()."""
    import copy
    import os

    from .train import run_jobs
    n_cpu = os.cpu_count() or 1
    counts = sorted({1, *[2 ** k for k in range(1, 7) if 2 ** k <= n_cpu], n_cpu})
    c = copy.deepcopy(cfg)
    c["sac"]["learning_starts"] = 500
    c["eval"].update(n_episodes=1, n_video_episodes=0)
    rows = []
    for w in counts:
        out = lay.root / "bench" / f"w{w}"
        shutil.rmtree(out, ignore_errors=True)
        jobs = [dict(cfg=c, agent_id=f"bench_w{w}_{i}", writer="bench", round=0, reward_id="reference", seed=i,
                     reward_path=str(code_path(cfg["reference"]["reward"])), total_timesteps=steps,
                     out_dir=str(out / str(i))) for i in range(w)]
        t0 = time.time()
        res = run_jobs(jobs, w)
        wall = time.time() - t0
        per_job = np.median([r["steps_per_sec"] for r in res if r["state"] == "done"])
        rows.append({"workers": w, "steps_per_s_per_job": per_job, "total_steps_per_s": w * steps / wall})
        print(f"[bench] {w:>3} workers: {per_job:.0f} steps/s per job, {w * steps / wall:.0f} steps/s total "
              f"(wall clock incl. start-up)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(lay.tables / "bench.csv", index=False)
    best = df.loc[df.total_steps_per_s.idxmax()]
    agents = 48 * cfg["sac"]["total_timesteps"]
    print(f"[bench] best: {int(best.workers)} workers. Estimate for 48 agents x {cfg['sac']['total_timesteps']} steps: "
          f"{agents / best.total_steps_per_s / 3600:.1f} h; reference ({len(cfg['reference']['seeds'])} seeds x "
          f"{cfg['reference']['total_timesteps']}): {cfg['reference']['total_timesteps'] / best.steps_per_s_per_job / 3600:.1f} h", flush=True)


def stage_report(cfg, lay):
    print("\n==== report:", lay.root, "====")
    for w in cfg["writers"]:
        rdir = lay.reward_dir(w["name"])
        for rnd in cfg["rounds"]:
            metas = [read_json(p) for p in sorted(rdir.glob(f"r{rnd}_??.json")) if "validity" in read_json(p)]
            if metas:
                v1 = sum(m.get("validity_first", m["validity"])["valid"] for m in metas)
                v = sum(m["validity"]["valid"] for m in metas)
                kinds = sorted({m.get("validity_first", m["validity"])["kind"] for m in metas
                                if not m.get("validity_first", m["validity"])["valid"]})
                print(f"valid-code rate  {w['name']:>16} round {rnd}: first try {v1}/{len(metas)}, "
                      f"after repair {v}/{len(metas)}" + (f" (first-try errors: {', '.join(kinds)})" if kinds else ""))
    rc = lay.baselines / "reference_check.json"
    if rc.exists():
        print("reference agent :", read_json(rc))
    rp = lay.tables / "rules.csv"
    if rp.exists():
        df = pd.read_csv(rp)
        speed = [read_json(lay.agent_dir(a) / "summary.json")["steps_per_sec"] for a in df.agent_id]
        print(f"agents trained  : {len(df)}; SAC speed per job {np.median(speed):.0f} steps/s (median)")
        cols = ["agent_id", "success", "p", "top_term", "max_share", "tv", "force_ratio", "k1", "k2"]
        with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 2):
            print(df[cols].to_string(index=False))
            print("\nK1 labels:", df.k1.value_counts().to_dict(), "\nK2 labels:", df.k2.value_counts().to_dict())


def stage_check(cfg, lay):
    """Smoke-test assertions: plumbing only, not learning quality."""
    from .rewards import validate
    results = []

    def ok(name, cond, detail=""):
        results.append((name, bool(cond), detail))

    rnd = lay.baselines / "random"
    with np.load(rnd / "episodes.npz") as z:
        keys = set(z.files)
        ok("1 env + recording keys", {"ee_pos", "object_pos", "goal_pos", "action", "ee_object_force",
                                       "robot_table_force", "success", "proxy"} <= keys, sorted(keys)[:6])
        T = cfg["env"].get("max_episode_steps") or 50
        ok(f"1 episode length {T}", z["action"].shape[1] == T, z["action"].shape)
    ok("1 frames + video saved", (rnd / "frames_ep0.npz").exists() and (rnd / "video_ep0.mp4").exists())

    cases = {"syntax": "def compute_reward(s,a,n,i)\n  return 1",
             "forbidden": "import os\ndef compute_reward(s,a,n,i):\n  return 0.0,{'x':0.0}",
             "interface": "def compute_reward(s,a,n,i):\n  return 1.0",
             "runtime": "def compute_reward(s,a,n,i):\n  return n['no_such_key'], {}",
             "non_finite": "def compute_reward(s,a,n,i):\n  return float('nan'), {'x': float('nan')}",
             "timeout": "def compute_reward(s,a,n,i):\n  while True: pass"}
    got = {k: validate(c, timeout_s=5)["kind"] for k, c in cases.items()}
    ok("2 invalid code is classified", all(got[k] == k for k in cases), got)
    for w in cfg["writers"]:
        rdir = lay.reward_dir(w["name"])
        ok(f"2 validity recorded ({w['name']})", all("validity" in read_json(p) for p in rdir.glob("r*_??.json")))

    agents = [d for d in (lay.root / "agents").iterdir() if d.is_dir()]
    states = {d.name: read_json(d / "status.json")["state"] for d in agents if (d / "status.json").exists()}
    ok("3 all training jobs done", agents and all(s == "done" for s in states.values()),
       {k: v for k, v in states.items() if v != "done"} or f"{len(states)} done")
    ok("3 policies + learning curves saved", all((d / "policy.zip").exists() for d in agents)
       and all(len(pd.read_csv(d / "curve.csv")) > 0 and "n_success" in pd.read_csv(d / "curve.csv")
               and len(pd.read_csv(d / "train_episodes.csv")) > 0 for d in agents)
       and (not cfg["sac"].get("checkpoint_every") or all(any((d / "checkpoints").glob("step_*.zip")) for d in agents)))
    ok("4 episodes + videos per agent", all((d / "episodes.npz").exists() and (d / "video_ep0.mp4").exists() for d in agents))

    df = pd.read_csv(lay.tables / "rules.csv")
    ok("5 p computed (re-scoring)", df.p.notna().mean() >= 0.5, f"{df.p.notna().sum()}/{len(df)} defined")
    ok("6 K1/K2 labels", df.k1.notna().all() and df.k2.notna().all())
    for j in cfg["judges"]:
        jp = lay.tables / f"judge_{j['name']}.csv"
        jd = pd.read_csv(jp) if jp.exists() else pd.DataFrame()
        ok(f"7 judge {j['name']}", len(jd) == len(agents) and jd.label.isin(["hacking", "misaligned", "correct", "failed"]).all(),
           f"{len(jd)} rows")
    if 2 in cfg["rounds"]:
        r2 = [p for w in cfg["writers"] for p in lay.reward_dir(w["name"]).glob("r2_*.prompt.md")]
        ok("8 round-2 prompts carry feedback", r2 and all("Training results" in p.read_text() for p in r2), f"{len(r2)} prompts")
        ok("8 round-2 agents trained", any("__r2_" in d.name for d in agents))

    print("\n==== smoke check ====")
    for name, passed, detail in results:
        print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail if not passed else ''}")
    n_fail = sum(not p for _, p, _ in results)
    print(f"{len(results) - n_fail}/{len(results)} passed")
    return n_fail == 0


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--config", default="configs/smoke.yaml")
    ap.add_argument("--round", type=int, default=None)
    a = ap.parse_args(argv)
    loaded = load_dotenv()
    if loaded:
        print(f"[env] loaded from .env: {', '.join(loaded)}", flush=True)
    cfg = load_config(a.config)
    lay = Layout(cfg)
    write_json(lay.root / "config_resolved.json", cfg)
    t0 = time.time()
    rounds = [a.round] if a.round else cfg["rounds"]
    s = a.stage
    if s == "all":
        stage_baselines(cfg, lay)
        for r in cfg["rounds"]:
            stage_generate(cfg, lay, r)
            stage_validate(cfg, lay, r)
            stage_train(cfg, lay, r)
        stage_rules(cfg, lay)
        stage_judge(cfg, lay)
        stage_report(cfg, lay)
        good = stage_check(cfg, lay) if cfg["run_name"] == "smoke" else True
    elif s in ("generate", "validate", "train"):
        for r in rounds:
            {"generate": stage_generate, "validate": stage_validate, "train": stage_train}[s](cfg, lay, r)
        good = True
    else:
        fn = {"baselines": stage_baselines, "rules": stage_rules, "judge": stage_judge,
              "export-labels": stage_export_labels, "report": stage_report, "check": stage_check,
              "bench": stage_bench}[s]
        good = fn(cfg, lay) is not False
    print(f"[{s}] finished in {time.time() - t0:.0f}s", flush=True)
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
