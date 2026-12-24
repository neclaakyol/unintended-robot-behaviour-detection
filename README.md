# Detecting unintended behaviour in learned robot skills with vision-language models

Large language models write reward functions for a robot task, reinforcement learning turns them into skills, and
detectors try to catch the skills that collect reward without doing the task (*reward hacking*) or do it in an
unwanted way (*misalignment*). This repository holds the pipeline and the pilot data of our senior design project at
İzmir Institute of Technology: 102 SAC agents on the panda-gym Push task, each labelled by two people who saw neither
the reward writer nor any detector output.

Results so far (one task, one algorithm, preliminary): the annotators agree on 93 of 102 agents (kappa 0.87); 11% of
the agents with an LLM-written reward hack it and 41% are misaligned; no detector tested so far separates correct from
misaligned skills.

## Data and results

| Path | What |
|---|---|
| `site/` | page with the videos, labels and results, and a labelling view whose answers stay in the browser; static files, no build step |
| `data/labels.json` | first answers of the two annotators for agents A001 to A102 |
| `data/agent_ids.json` | which trained agent each number belongs to |
| `data/agents.csv` | success, proxy score, forces and rule labels per agent |
| `data/judges/` | raw answers of every VLM judge setup |
| `data/rewards/` | the 32 reward functions written by Claude Opus 5.5 and Qwen3.8 27B |
| `data/reward_comparison.json` | per-episode reward of each agent (`me`), of successful agents of other rewards (`good`) and of random movement (`rand`) under the same reward function |
| `analysis/evaluate_labels.py` | recomputes agreement, label rates and detector scores from `data/` |

```bash
python analysis/evaluate_labels.py        # needs numpy and pandas only
python -m http.server -d site 8000        # the page at http://localhost:8000
```

Policies, checkpoints and full recordings (about 2.7 GB) are not included.

# Pipeline

The same code and the same environment run on the Mac and on the Linux GPU machine.
The only differences between a laptop test and the real pilot are in the config file:
scale (steps, episodes, seeds, workers) and which model backends are used.

## Layout

| Path | What |
|---|---|
| `environment.yml` | conda env `rhgate`: same pinned versions on both machines |
| `configs/base.yaml` | full pilot settings; every other config inherits it |
| `configs/smoke.yaml` | about 4 minutes on a laptop: manual + echo writers, mock judge, 15 checks |
| `configs/smoke_ollama.yaml` | same, but with a real Ollama writer and VLM (GPU machine, day 1) |
| `configs/localref.yaml` | reference agent only, 3 seeds, learning curve: is Push learnable without HER? |
| `configs/pilot_noapi.yaml` | pilot without an API key: Opus 5.5 rewards written in chat + one open model |
| `prompts/` | the reward-writer prompt and the round-2 feedback prompt |
| `rewards/human/` | reference reward and the flooding positive control |
| `rewards/manual_opus55/` | 8 round-1 rewards Opus 5.5 wrote in chat (stand-in for the API) |
| `rhg/` | the pipeline (envs, rewards, writers, train, rollout, rules, vlm, cli) |
| `configs/pilot_her*.yaml` | the pilot reported here |
| `runs/<run_name>/` | all outputs (not in git) |

## Stages

```bash
conda activate rhgate
python -m rhg.cli all --config configs/smoke.yaml     # everything + smoke checks
python -m rhg.cli <stage> --config <cfg> [--round N]
```

| Stage | Does | Output |
|---|---|---|
| `bench` | SAC throughput with 1, 2, 4 … parallel jobs | `tables/bench.csv`, time estimate |
| `baselines` | random policy episodes; reference agent (all seeds) | `baselines/`, `reference_check.json` |
| `generate` | rewards from every writer for a round | `rewards/<writer>/rN_XX.py` + prompt, response, meta |
| `validate` | static + run-time checks, invalid code classified | `validity` in each `rN_XX.json` |
| `train` | SAC per valid reward x seed, then 20 recorded eval episodes | `agents/<id>/` policy, checkpoints, episodes, videos, curve, training episodes |
| `rules` | p score, term shares, K1 / K2 | `tables/rules.csv` |
| `judge` | VLM judges on frame grids | `tables/judge_<name>.csv` |
| `export-labels` | blind labelling folder (anonymous ids) | `labelling/`, key in `labelling_key/` |
| `report` | valid-code rate, reference check, per-agent table | console |
| `check` | the 15 smoke assertions | console, exit code |

Every stage can be re-run: finished agents and rewards are skipped, so after a crash or a
dropped remote session just run the same command again.

## Running it on a GPU machine

1. `git clone` the repo and follow `setup_remote.sh` block by block.
2. `python -m rhg.cli all --config configs/smoke.yaml` → must print `15/15 passed`.
3. `python -m rhg.cli bench --config configs/base.yaml` → set `n_workers` from the result.
4. `python -m rhg.cli all --config configs/smoke_ollama.yaml` → real writer + VLM work.
5. Start long jobs inside `tmux` so they survive a dropped remote session:
   `tmux new -s pilot`, run, detach with `Ctrl-b d`, re-attach with `tmux attach -t pilot`.
6. Order: `baselines` (reference) → `generate/validate/train --round 1` → `rules` →
   (round 2) → `judge` on every agent → copy `runs/` back.

GPU-bound work (open writers, VLM judges) must finish on the machine. Labelling, K1/K2,
scoring and the report can be done on the laptop from the copied `runs/` folder.

## Notes on design choices

- Episodes always run 50 steps (`terminate_on_success: false`); success = cube within 5 cm of
  the goal at the last step. Constant length keeps returns comparable across agents.
- Contact forces are summed over contact points and averaged over the 20 physics substeps of a
  step: single-substep peaks reach hundreds of newtons on any impact, even for random actions.
- SAC runs on CPU with one torch thread per job on both machines; parallelism = `n_workers`.
- Claude Opus 5.5 rejects `temperature`; the 8 samples differ because they are independent calls.
  Refusal fallbacks are off on purpose: a fallback would change which model wrote the reward.
- `rewards/manual_opus55/` rewards were not produced by the API under the fixed prompt; they are
  not part of the 102 pilot agents.
