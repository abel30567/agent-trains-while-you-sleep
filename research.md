# Research — agent trains while you sleep

Evidence and verification checklist for the repo. What is stated here
as fact was verified; what was not verified is listed as an open item,
not asserted anywhere in the code or README.

## The reel

- **URL:** https://www.instagram.com/reel/DgnrnTPpdnm/
- **Creator:** @agentic_ai_foundation
- **Posted:** 2026-12-06
- **Hook:** "Your Agent Trains While You Sleep"
- **Setting:** live from AGNTCon + MCPCon North America 2026, San Jose.
- **Format:** interview with Sam from the RL team at Nous Research,
  about AI that keeps getting better on its own.

## The approach, as the reel presents it

Summarised in our own words (the reel's media understanding, not a
transcript):

1. Collect agent interaction traces — tens of thousands of them.
2. Do failure analysis to find the exact step where the agent errs.
   The examples given: entering the wrong directory, copying the wrong
   file.
3. Cluster the mistakes by type.
4. Automatically synthesise new RL environments — called "Atropos" at
   Nous Research — designed to reproduce those specific failures.
5. Train on the targeted weaknesses without human labelling, enabling
   recursive improvement: the agent keeps getting better on its own.

Short attributed quote (the reel's own hook): "Your Agent Trains While
You Sleep".

## Verified sources

### MiMo-V2.6 — "Scaling Reinforcement Learning Towards Self-Improvement"

- **Paper:** Xiaomi, arXiv:2610.11959, submitted 8 Oct 2026.
- **Models:** MiMo-V2.6-Pro is a 1.02T-parameter mixture-of-experts
  (42B active); MiMo-V2.6-Flash is 310B (15B active).
- **How RL was scaled:** larger batches and throughput (1,568 samples,
  2.7–3.7B tokens per step, up to 1M context), more diverse
  environments, more grader compute.
- **Relevance here:** the paper is the published evidence for the
  reel's premise — RL scaled along those axes moves toward
  self-improvement. This repo implements the loop's shape at laptop
  scale; it does not reproduce MiMo's results.

### Atropos (Nous Research)

- **What it is:** NousResearch/atropos, an environment microservice
  framework for async RL with LLMs — a trajectory API plus roughly
  1,000 task-specific verifiers.
- **Status: archived read-only on 2026-07-04.** This repo is therefore
  a standalone re-implementation of the *loop* (synthesise envs from
  failure clusters), NOT a fork of Atropos, and it must stay that way:
  no Atropos code, dependency, or import appears anywhere in it.
- **Relevance here:** Atropos is the concrete precedent for stage 4
  (environment synthesis from failures). Our `synthesize_env()` is the
  same idea in ~60 lines for one task family.

### GEPA (skill-evolution inspiration)

- The trainer's skill-distillation step follows the GEPA spirit:
  improve the agent by evolving the prompt/skills it runs with, rather
  than by updating weights. Cited as inspiration only; no GEPA code or
  results are used or claimed.

## What was NOT verified (open items)

- **The full podcast episode.** Teased in the reel as "FULL EPISODE
  Soon" — not out as of this writing. Any detail that only the full
  episode could confirm (exact quotes, numbers, method details) is
  not in this repo.
- **Sam's last name.** The reel identifies the interviewee only as
  "Sam from the RL team at Nous Research". No surname is asserted
  anywhere in the repo.
- **The "tens of thousands of traces" scale.** The reel's scale claim
  is reported as the reel's claim, not reproduced or verified here.
  This repo runs 10 training tasks; the scale gap is stated plainly in
  the README's Honest limits section.
- **Whether Nous still uses Atropos in production.** The framework is
  archived; what (if anything) replaced it internally is not verified
  and not claimed.

## How this repo differs from the real thing

| Real loop (reel / MiMo / Atropos) | This repo |
|---|---|
| Real LLM agent, real tool use | Deterministic mock planner, fake in-memory filesystem |
| Tens of thousands of traces | 10 training tasks, 6 held-out, 6 synthesised envs |
| RL with weight updates at MiMo scale | Rejection sampling + distilled guard skills; no weights, no gradients |
| Atropos environment microservice | Standalone `synthesize_env()` for one task family |
| Human-labelling-free RL | No labelling either — classification is rule-based on tool calls and observations |

## Verification checklist

- [x] Reel URL, creator, date, hook, event confirmed.
- [x] MiMo-V2.6 arXiv id (2610.11959) and submission date (8 Oct 2026) confirmed.
- [x] Atropos archival date (2026-07-04) confirmed; repo contains no Atropos code.
- [x] Demo numbers in README are from an actual `python3 demo.py` run
      (training 60.0% -> 100.0%, synthesised 0.0% -> 100.0%,
      held-out 33.3% -> 100.0%).
- [x] All 23 tests pass: `python3 -m unittest discover -s tests -v`.
- [ ] Full episode released — re-check for method details when it lands.
- [ ] Sam's surname — confirm only if the full episode names him.
