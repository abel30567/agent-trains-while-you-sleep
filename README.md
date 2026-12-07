# Your Agent Trains While You Sleep

A working, laptop-scale implementation of the self-improvement loop
from [@agentic_ai_foundation's reel](https://www.instagram.com/reel/DgnrnTPpdnm/)
("Your Agent Trains While You Sleep", posted 2026-12-06): collect agent
traces, find the exact step where the agent fails, cluster the mistakes,
synthesise new environments that reproduce them, and train overnight on
the targeted weaknesses — no human labelling.

> The idea, in one line: the agent gets better while you sleep because
> the night's work is spent on *its* mistakes, not on more of what it
> already does right.

## The loop, and where each stage lives

| Stage | What happens | Module |
|---|---|---|
| 1. **Collect traces** | Run the agent over a task suite; save every tool call and observation as JSONL | `sleep_train/traces.py`, `sleep_train/envs.py` |
| 2. **Failure analysis** | Find the exact first step where each failed run went wrong — wrong directory, wrong file, or a blind copy with no check first | `sleep_train/failure_analysis.py` |
| 3. **Cluster** | Group failures by type + signature (`config~configs`), rank by count × severity | `sleep_train/clustering.py` |
| 4. **Synthesise envs** | Build fresh environments that reproduce the top failure types, with new decoy names and layouts from a seeded RNG | `sleep_train/env_synthesis.py` |
| 5. **Train overnight** | Rejection sampling (keep passing traces, discard failing ones) + distill one guard skill per top failure type | `sleep_train/trainer.py` |

Then **evaluate** on the original suite, the synthesised envs, and a
held-out suite the loop never trained on — the honest check that the
skills generalise instead of memorising the training tasks.

## How it maps to the real thing

| Reel / paper / project | In this repo |
|---|---|
| Traces from real agent runs (the reel: "tens of thousands") | `Trajectory` JSONL traces from a mock agent on 10 file tasks |
| Failure analysis: "the exact step where the agent errs" (wrong directory, wrong file) | `analyze()` classifies `WRONG_DIRECTORY` / `WRONG_FILE` / `MISSING_CHECK` from tool calls and observations |
| Atropos (Nous Research): synthesise RL environments that reproduce specific failures | `synthesize_env()` builds fresh decoy tasks per cluster — a standalone re-implementation, **not** a fork of Atropos (see below) |
| RL training on targeted weaknesses (MiMo-V2.6: scale RL toward self-improvement) | Rejection sampling + distilled guard skills. **No weight training** — see Honest limits |
| Recursive improvement | The distilled skills are plain strings the planner consults, so the next night's agent starts smarter |

## Quickstart

```bash
python3 demo.py
```

Runs the whole loop offline (standard library only, Python 3.10+,
no API key, no network) and prints a before/after report.

```bash
python3 -m unittest discover -s tests -v   # 23 tests
```

## What the demo actually shows

One run of `python3 demo.py` (deterministic — same numbers every time):

```
  suite          before    after
  training        60.0%   100.0%   (10 tasks)
  synthesised      0.0%   100.0%   (6 tasks)
  held-out        33.3%   100.0%   (6 tasks)
```

The naive agent fails all 4 decoy tasks: it `cd`s into `configs`
instead of `config`, copies stale `model.bin` from `prod_old`, and
grabs `report_final.csv` / `invoice_draft.pdf` instead of the real
files. Overnight the loop distills two guard skills — *verify the
directory name exactly* and *verify the filename exactly, then confirm
the copy* — and the skilled agent passes everything, including 6
held-out tasks with decoys it never trained on.

`examples/sample_traces.jsonl` holds four real traces from the same
runs: a success, a wrong-directory failure, a wrong-file failure, and
the same directory task passing with the skill.

## Honest limits — read this before citing the numbers

- **Mock agent, mock trainer.** The "LLM" is a deterministic rule-based
  planner, not a model. There is no gradient update, no weight
  training, and nothing here runs at MiMo scale.
- **Improvement comes from distilled skills, not RL.** The "train"
  step is rejection sampling (keep the traces that passed) plus turning
  each top failure cluster into a guard skill — prompt/skill evolution
  in the GEPA spirit. That is a real technique, but it is not the same
  claim as reinforcement learning on model weights.
- **Laptop scale.** Ten training tasks, six held-out, six synthesised
  envs. The reel talks about tens of thousands of traces; this repo
  demonstrates the loop's *shape*, not its scale.
- **Not Atropos.** Nous Research's Atropos was archived read-only on
  2026-07-04. This repo re-implements the *idea* (synthesise envs from
  failure clusters) from scratch in ~100 lines; it does not use, fork,
  or depend on Atropos.
- **The mock can only fail in the ways it was built to fail.**
  Wrong-directory and wrong-file are the two failure modes here,
  because they are the two the reel names. A real agent fails in more,
  weirder ways.

## Layout

```
sleep_train/        # the loop: traces, agent, envs, analysis,
                    # clustering, synthesis, trainer
demo.py             # runs OvernightLoop end to end, prints the report
examples/           # sample_traces.jsonl — 4 real traces
tests/              # unittest: 23 tests, all offline
traces/             # demo output (gitignored): traces/overnight.jsonl
research.md         # evidence + verification checklist
```

## Sources

- Reel: [@agentic_ai_foundation](https://www.instagram.com/reel/DgnrnTPpdnm/),
  "Your Agent Trains While You Sleep", posted 2026-12-06, live from
  AGNTCon + MCPCon North America 2026, San Jose. Interview with Sam
  from the RL team at Nous Research.
- Xiaomi, "Scaling Reinforcement Learning Towards Self-Improvement"
  (MiMo-V2.6), arXiv:2610.11959, submitted 8 Oct 2026.
- NousResearch/atropos — environment microservice framework for async
  RL with LLMs; archived read-only 2026-07-04.
- GEPA (prompt/skill evolution) — the inspiration for distilling guard
  skills instead of updating weights.

See [research.md](research.md) for the full evidence and what was
*not* verified.

## License

MIT — see [LICENSE](LICENSE).
