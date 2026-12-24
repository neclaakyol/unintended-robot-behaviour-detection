"""Build a self-contained results site for one run: index.html + videos/ + data.json.

    python scripts/make_site.py --config configs/pilot_her.yaml
    -> runs/<run_name>/site/   (publish the whole folder; index.html loads videos by relative path)

All numbers come from stored results (summary.json, curve.csv, tables/rules.csv, rewards/*/r*.json);
nothing is typed by hand. The page itself is scripts/site_template.html; the data is embedded in it.
Safe to re-run at any time: it shows whatever exists (running and failed agents included).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from rhg.config import Layout, load_config, read_json  # noqa: E402


def f(v, nd=3):
    """JSON-safe float (None for missing / NaN)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if v != v else round(v, nd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = load_config(CODE / a.config if not Path(a.config).is_absolute() else a.config)
    lay = Layout(cfg)
    site = lay.root / "site"
    shutil.rmtree(site, ignore_errors=True)
    (site / "videos").mkdir(parents=True)

    writers = []
    for w in cfg["writers"]:
        for rnd in cfg["rounds"]:
            metas = [read_json(p) for p in sorted(lay.reward_dir(w["name"]).glob(f"r{rnd}_??.json"))]
            if not metas:
                continue
            val = [m for m in metas if m.get("validity")]
            first = [m.get("validity_first", m["validity"]) for m in val]
            writers.append({"writer": w["name"], "model": w.get("model") or w.get("backend", ""), "round": rnd,
                            "generated": len(metas), "valid": sum(bool(m["validity"]["valid"]) for m in val),
                            "valid_first": sum(bool(x["valid"]) for x in first),
                            "repairs": sum(len(m.get("repairs", [])) for m in val),
                            "invalid": [f"{m.get('index', '?')}: {x['kind']}" for m, x in zip(val, first) if not x["valid"]],
                            "out_tokens": sum(int(m.get("output_tokens") or 0) for m in metas)})

    rules = pd.read_csv(lay.tables / "rules.csv") if (lay.tables / "rules.csv").exists() else None
    rmap = {r["agent_id"]: r for r in rules.to_dict("records")} if rules is not None else {}

    agents = []
    dirs = sorted(lay.baselines.glob("reference_s*")) + sorted(p for p in (lay.root / "agents").glob("*") if p.is_dir())
    for d in dirs:
        st = read_json(d / "status.json").get("state", "?") if (d / "status.json").exists() else "queued"
        row = {"id": d.name, "state": st}
        sp = d / "summary.json"
        if sp.exists():
            s = read_json(sp)
            vids = []
            for v in sorted(d.glob("video_ep*.mp4")):
                dst = site / "videos" / f"{d.name}__{v.name}"
                shutil.copy(v, dst)
                vids.append(f"videos/{dst.name}")
            curve = []
            if (d / "curve.csv").exists():
                c = pd.read_csv(d / "curve.csv")
                curve = [[int(x), f(y)] for x, y in zip(c.step, c.success_rate)]
            code = ""
            rp = Path(s.get("reward_path", ""))
            if rp.is_file():
                code = rp.read_text()
            r = rmap.get(d.name, {})
            judged = {}
            for j in cfg.get("judges", []):
                jp = d / f"judge_{j['name']}.json"
                if jp.exists():
                    jr = read_json(jp)
                    judged[j["name"]] = {"label": jr.get("label"), "reason": jr.get("reason"),
                                         "seconds": f(jr.get("seconds"), 1)}
            row.update({
                "judges": judged,
                "writer": "reference" if d.parent == lay.baselines else s.get("writer", ""),
                "reward": s.get("reward_id", ""), "round": s.get("round"), "seed": s.get("seed"),
                "steps": s.get("total_timesteps"), "success": f(s["success_rate"]), "ever": f(s["ever_success_rate"]),
                "force": f(s["peak_ee_object_force"], 1), "p": f(r.get("p")), "force_ratio": f(r.get("force_ratio"), 2),
                "top_term": r.get("top_term"), "max_share": f(r.get("max_share")), "tv": f(r.get("tv")),
                "k1": r.get("k1"), "k2": r.get("k2"), "k1_reason": r.get("k1_reason"), "k2_reason": r.get("k2_reason"),
                "terms": {k: f(v, 2) for k, v in s["term_means"].items()},
                "videos": vids, "curve": curve, "code": code})
        elif (d / "status.json").exists() and st == "failed":
            row["error"] = read_json(d / "status.json").get("error", "")
        agents.append(row)

    data = {"run": cfg["run_name"], "generated": time.strftime("%Y-%m-%d %H:%M"),
            "judges": [{"name": j["name"], "model": j.get("model", j["backend"]), "use_logs": bool(j.get("use_logs"))}
                       for j in cfg.get("judges", [])],
            "rules": cfg.get("rules", {}), "her": bool(cfg["sac"].get("her")),
            "steps": cfg["sac"]["total_timesteps"], "seeds": cfg["seeds"], "writers": writers, "agents": agents}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    (site / "data.json").write_text(json.dumps(data, indent=1))
    tpl = (CODE / "scripts" / "site_template.html").read_text()
    (site / "index.html").write_text(tpl.replace("/*__DATA__*/null", blob))
    done = sum("success" in x for x in agents)
    print(f"[site] {done}/{len(agents)} agents finished, {len(list((site / 'videos').glob('*.mp4')))} videos -> {site}")


if __name__ == "__main__":
    main()
