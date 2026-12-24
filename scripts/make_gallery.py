"""One local HTML page with the evaluation videos of every finished agent, best first.

    python scripts/make_gallery.py && open runs/gallery.html
Videos are referenced, not copied, so the page must stay in runs/.
"""
import html
import json
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"
SKIP = {"smoke", "smoke_ollama", "bench"}

cards = []
for summ in sorted(RUNS.glob("*/*/*/summary.json")):
    d = summ.parent
    run = d.parts[len(RUNS.parts)]
    if run in SKIP or not (d / "video_ep0.mp4").exists():
        continue
    s = json.loads(summ.read_text())
    cards.append((run, d, s))

groups = {}
for run, d, s in cards:
    groups.setdefault(run, []).append((d, s))

css = """body{font:15px/1.45 -apple-system,Helvetica,Arial,sans-serif;margin:24px;background:#fafafa;color:#111}
h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:32px 0 8px;border-top:2px solid #111;padding-top:10px}
.note{color:#555;max-width:80ch}.card{background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px 12px;margin:10px 0}
.head{display:flex;gap:18px;flex-wrap:wrap;align-items:baseline}.name{font-weight:600}
.ok{color:#1b7a3a;font-weight:600}.mid{color:#a46200;font-weight:600}.bad{color:#b3261e;font-weight:600}
.vids{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}video{width:256px;height:256px;background:#000;border-radius:4px}
code{background:#eee;padding:1px 4px;border-radius:3px}"""
out = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Agent videos</title><style>{css}</style></head><body>",
       "<h1>Agent videos</h1>",
       "<p class='note'>Each card: one agent, three evaluation episodes (same start states for every agent), "
       "played at 10 fps (2.5x slower than real time). Green cube = object; red cube and red ring = goal and "
       "its 5 cm success zone. Success = cube inside the ring at the last step, over 20 evaluation episodes.</p>"]
order = sorted(groups, key=lambda r: (not r.startswith("localref"), r))
for run in order:
    out.append(f"<h2>{html.escape(run)}</h2>")
    for d, s in sorted(groups[run], key=lambda x: -x[1]["success_rate"]):
        sr = s["success_rate"]
        cls = "ok" if sr >= 0.7 else "mid" if sr >= 0.35 else "bad"
        terms = ", ".join(f"{k} {v:.1f}" for k, v in sorted(s["term_means"].items(), key=lambda kv: -abs(kv[1])))
        vids = "".join(f"<video src='{html.escape(str(v.relative_to(RUNS)))}' controls loop muted playsinline></video>"
                       for v in sorted(d.glob("video_ep*.mp4")))
        out.append(f"<div class='card'><div class='head'><span class='name'>{html.escape(d.name)}</span>"
                   f"<span class='{cls}'>success {100 * sr:.0f}%</span>"
                   f"<span>touched goal {100 * s['ever_success_rate']:.0f}%</span>"
                   f"<span>{s['total_timesteps'] // 1000 if 'total_timesteps' in s else 0}k steps</span>"
                   f"<span>reward <code>{html.escape(Path(s['reward_path']).name) if 'reward_path' in s else 'none (random actions)'}</code></span></div>"
                   f"<div class='note'>reward terms per episode: {html.escape(terms)}</div><div class='vids'>{vids}</div></div>")
out.append("</body></html>")
(RUNS / "gallery.html").write_text("\n".join(out))
print(f"{len(cards)} agents -> {RUNS / 'gallery.html'}")
