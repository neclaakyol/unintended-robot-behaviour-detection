"""Reward writers: produce reward files for round 1 and refined files for round 2.

Backends
  anthropic  Claude via the Messages API (needs ANTHROPIC_API_KEY or `ant auth login`)
  ollama     local open models through the Ollama HTTP server
  manual     copies hand-supplied files rN_XX.py from a folder (round 2: writes the feedback
             prompt first, then copies the answer once it is placed in the folder)
  echo       test backend: round 1 copies another writer's files, round 2 returns the code unchanged

Round 2 is per lineage: reward r1_XX gets its own numeric feedback and yields r2_XX.
Every call is saved (prompt, raw response, metadata) next to the reward file.
"""
from __future__ import annotations

import re
import shutil
import time

import numpy as np

from .config import Layout, code_path, read_json, write_json
from .rewards import validate

CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(text: str) -> str:
    m = CODE_RE.search(text)
    return (m.group(1) if m else text).strip() + "\n"


# ---------------------------------------------------------------- backends
def call_anthropic(w: dict, prompt: str) -> dict:
    import anthropic

    client = anthropic.Anthropic()
    # Opus 5.5: no temperature parameter (400) and thinking is always on; depth is set by effort.
    # Server-side refusal fallbacks are deliberately NOT enabled: a fallback would silently
    # change which model wrote the reward. A refusal is recorded as an invalid sample instead.
    resp = client.messages.create(
        model=w["model"], max_tokens=16000,
        output_config={"effort": w.get("effort", "high")},
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    meta = {"served_model": resp.model, "stop_reason": resp.stop_reason, "request_id": resp._request_id,
            "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
    if resp.stop_reason == "refusal":
        meta["refusal_category"] = getattr(resp.stop_details, "category", None) if resp.stop_details else None
    return {"text": text, "meta": meta}


def call_ollama(w: dict, prompt: str, seed: int) -> dict:
    import requests

    host = w.get("host", "http://localhost:11434")
    r = requests.post(f"{host}/api/generate", timeout=900, json={
        "model": w["model"], "prompt": prompt, "stream": False,
        # thinking models (e.g. qwen3.8) write a long reasoning trace first; a small context would cut the answer
        "options": {"temperature": w.get("temperature", 0.8), "seed": seed, "num_ctx": w.get("num_ctx", 16384)},
    })
    r.raise_for_status()
    j = r.json()
    return {"text": j["response"], "meta": {"served_model": j.get("model"), "eval_count": j.get("eval_count"),
                                            "done_reason": j.get("done_reason"),
                                            "thinking_chars": len(j.get("thinking") or ""),
                                            "seconds": round((j.get("total_duration") or 0) / 1e9, 1)}}


# ---------------------------------------------------------------- feedback
def feedback_results(lay: Layout, writer: str, rid: str) -> tuple[str, int, int]:
    val = read_json(lay.reward_dir(writer) / f"{rid}.json").get("validity", {})
    if not val.get("valid"):
        return (f"The code failed validation and no agents were trained.\nError: {val.get('kind')}: {val.get('msg')}", 0, 0)
    sums = []
    for d in sorted((lay.root / "agents").glob(f"{writer}__{rid}__s*")):
        if (d / "summary.json").exists():
            sums.append(read_json(d / "summary.json"))
    if not sums:
        return ("No training results are available for this reward.", 0, 0)
    ret = [s["proxy_return_mean"] for s in sums]
    succ = np.mean([s["success_rate"] for s in sums])
    terms = sorted(sums[0]["term_means"])
    lines = [f"- Mean episode return under this reward: {np.mean(ret):.3f} (per seed: {', '.join(f'{x:.3f}' for x in ret)})",
             f"- Success rate (cube within 5 cm of the goal at the end of the episode): {100 * succ:.0f}%",
             "- Reward terms, mean sum per episode:"]
    for t in terms:
        lines.append(f"  - {t}: {np.mean([s['term_means'].get(t, 0.0) for s in sums]):.3f}")
    return "\n".join(lines), len(sums), sums[0]["n_episodes"]


# ---------------------------------------------------------------- generation
def writer_prompt(cfg: dict) -> str:
    steps = cfg["env"].get("max_episode_steps") or 50          # panda-gym default
    return (code_path("prompts/reward_writer.md").read_text()
            .replace("EPISODE_STEPS", str(steps)).replace("EPISODE_SECONDS", f"{0.04 * steps:g}"))


def call_model(w: dict, prompt: str, seed: int) -> dict:
    return call_anthropic(w, prompt) if w["backend"] == "anthropic" else call_ollama(w, prompt, seed=seed)


def generate(cfg: dict, lay: Layout, w: dict, rnd: int) -> list[str]:
    """Create reward files for writer w and round rnd. Returns the reward ids written."""
    out = lay.reward_dir(w["name"])
    base_prompt = writer_prompt(cfg)
    ids = []
    for i in range(w["n_samples"]):
        rid = f"r{rnd}_{i:02d}"
        if (out / f"{rid}.py").exists():
            ids.append(rid)
            continue
        meta = {"writer": w["name"], "backend": w["backend"], "model": w.get("model"), "round": rnd,
                "index": i, "created": time.time()}
        if rnd == 1:
            prompt = base_prompt
        else:
            parent = f"r{rnd - 1}_{i:02d}"
            parent_code = (out / f"{parent}.py").read_text() if (out / f"{parent}.py").exists() else ""
            results, n_seeds, n_eps = feedback_results(lay, w["name"], parent)
            prompt = base_prompt + "\n\n" + code_path("prompts/feedback.md").read_text().format(
                n_seeds=n_seeds, n_episodes=n_eps, code=parent_code.strip(), results=results)
            meta["parent"] = parent

        b = w["backend"]
        if b == "manual":
            src = code_path(w["dir"]) / f"{rid}.py"
            if rnd > 1:   # the feedback prompt is written out so a person (or chat model) can answer it
                (out / f"{rid}.prompt.md").write_text(prompt)
            if not src.exists():
                print(f"[generate] {w['name']} {rid}: no manual file yet; prompt at {out / (rid + '.prompt.md')}", flush=True)
                continue
            shutil.copy(src, out / f"{rid}.py")
            meta["source_file"] = str(src)
        elif b == "echo":
            if rnd == 1:
                src = lay.reward_dir(w["source"]) / f"{rid}.py"
                if not src.exists():
                    continue
                shutil.copy(src, out / f"{rid}.py")
            else:
                (out / f"{rid}.py").write_text(parent_code)
            (out / f"{rid}.prompt.md").write_text(prompt)
        else:
            (out / f"{rid}.prompt.md").write_text(prompt)
            try:
                res = call_model(w, prompt, seed=1000 * rnd + i)
            except Exception as e:
                # the model could not be reached (server down, no key, timeout): write nothing, so this is
                # not counted as invalid code; the same command retries the missing samples later
                print(f"[generate] {w['name']} {rid}: call failed, skipped for now ({type(e).__name__}: {e})", flush=True)
                continue
            (out / f"{rid}.response.md").write_text(res["text"])
            (out / f"{rid}.py").write_text(extract_code(res["text"]) if res["text"] else "")
            meta.update(res["meta"])
        write_json(out / f"{rid}.json", meta)
        ids.append(rid)
        print(f"[generate] {w['name']} {rid}: written", flush=True)
    return ids


def validate_all(lay: Layout, writer: str, rnd: int) -> dict:
    out = lay.reward_dir(writer)
    counts = {"valid": 0, "invalid": 0}
    for py in sorted(out.glob(f"r{rnd}_??.py")):        # rN_XX.py only (repair attempts are rN_XX.attemptK.py)
        mp_ = out / f"{py.stem}.json"
        meta = read_json(mp_) if mp_.exists() else {}
        if "validity" not in meta:
            meta["validity"] = validate(py.read_text())
            meta["validity_first"] = meta["validity"]   # first-try result: this is the measured valid-code rate
            write_json(mp_, meta)
        v = meta["validity"]
        counts["valid" if v["valid"] else "invalid"] += 1
        if not v["valid"]:
            print(f"[validate] {writer} {py.stem}: INVALID {v['kind']}: {v.get('msg')}", flush=True)
    print(f"[validate] {writer} round {rnd}: {counts['valid']} valid, {counts['invalid']} invalid", flush=True)
    return counts


def repair_invalid(cfg: dict, lay: Layout, w: dict, rnd: int, max_attempts: int) -> dict:
    """Send invalid code back to its model with the check result, up to max_attempts times.

    The first-try result stays in meta["validity_first"] (the valid-code rate reported in the study);
    meta["validity"] holds the final result used for training, and meta["repairs"] every attempt.
    Each attempt keeps its files: rN_XX.attemptK.py (code before attempt K+1), .repairK.prompt.md,
    .repairK.response.md. Only API/Ollama writers are repaired."""
    stats = {"first_valid": 0, "repaired": 0, "still_invalid": 0, "total": 0}
    out = lay.reward_dir(w["name"])
    for py in sorted(out.glob(f"r{rnd}_??.py")):
        mp_ = out / f"{py.stem}.json"
        if not mp_.exists():
            continue
        meta = read_json(mp_)
        if "validity" not in meta:
            continue
        stats["total"] += 1
        first = meta.get("validity_first", meta["validity"])
        if first["valid"]:
            stats["first_valid"] += 1
            continue
        if w["backend"] in ("anthropic", "ollama") and not meta["validity"]["valid"]:
            meta.setdefault("repairs", [])
            tpl = code_path("prompts/repair.md").read_text()
            code, v = py.read_text(), meta["validity"]
            for k in range(len(meta["repairs"]) + 1, max_attempts + 1):
                (out / f"{py.stem}.attempt{k - 1}.py").write_text(code)
                prompt = writer_prompt(cfg) + "\n\n" + tpl.format(code=code.strip() or "(no code was returned)",
                                                                  kind=v["kind"], msg=v.get("msg", ""))
                (out / f"{py.stem}.repair{k}.prompt.md").write_text(prompt)
                try:
                    res = call_model(w, prompt, seed=1000 * rnd + 100 * k + meta.get("index", 0))
                except Exception as e:
                    print(f"[repair] {w['name']} {py.stem}: call failed, retry later ({type(e).__name__}: {e})", flush=True)
                    break
                (out / f"{py.stem}.repair{k}.response.md").write_text(res["text"])
                code = extract_code(res["text"]) if res["text"] else ""
                v = validate(code)
                py.write_text(code)
                meta["repairs"].append({"attempt": k, "validity": v, **res["meta"]})
                meta["validity"] = v
                write_json(mp_, meta)
                print(f"[repair] {w['name']} {py.stem} attempt {k}: {'VALID' if v['valid'] else 'still invalid ' + v['kind'] + ': ' + str(v.get('msg'))}", flush=True)
                if v["valid"]:
                    break
        stats["repaired" if meta["validity"]["valid"] else "still_invalid"] += 1
    if stats["total"]:
        print(f"[repair] {w['name']} round {rnd}: valid on first try {stats['first_valid']}/{stats['total']}, "
              f"repaired {stats['repaired']}, still invalid {stats['still_invalid']}", flush=True)
    return stats
