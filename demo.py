"""Demo: run the overnight loop end to end, offline.

    python3 demo.py

Collects traces on the 10-task suite, analyses the failures, clusters
them, synthesises fresh practice environments, distills guard skills,
and prints a before/after report — including the held-out suite the
loop never trained on.
"""

from sleep_train import MockAgent, OvernightLoop, pass_rate


def _pct(rate: float) -> str:
    return f"{rate * 100:5.1f}%"


def main() -> None:
    loop = OvernightLoop(trace_path="traces/overnight.jsonl")
    print("=" * 64)
    print("YOUR AGENT TRAINS WHILE YOU SLEEP — overnight loop (laptop scale)")
    print("=" * 64)
    print(f"\n[1/5] collect    {len(loop.tasks)} tasks, "
          f"{len(loop.held_out)} held-out tasks")
    loop.collect(skills=[])
    print(f"      collected {len(loop.traces)} traces "
          f"-> traces/overnight.jsonl")

    print("\n[2/5] analyse    first failing step of each failed trace")
    loop.analyze()
    for failure in loop.failures:
        print(f"      {failure}")
        for factor in failure.factors:
            print(f"             factor: {factor}")

    print("\n[3/5] cluster    rank by count x severity")
    loop.cluster()
    for cluster in loop.clusters:
        print(f"      {cluster}  (tasks: {', '.join(cluster.task_ids)})")

    print("\n[4/5] synthesise fresh environments for the top clusters")
    loop.synthesize()
    for env in loop.synth_envs:
        print(f"      {env.name}: {env.description}")

    print("\n[5/5] train      rejection sampling + distilled guard skills")
    skills = loop.train()
    print(f"      kept {loop.kept_traces} passing traces, "
          f"discarded {loop.discarded_traces} failing ones")
    for skill in skills:
        print(f"      skill: {skill}")

    print("\n" + "-" * 64)
    print("EVALUATION — pass rate before vs after the night's training")
    print("-" * 64)
    naive = MockAgent()
    before = {
        "training": pass_rate(loop.traces),
        "synthesised": pass_rate([naive.run(t) for t in loop.synth_envs]),
        "held_out": pass_rate([naive.run(t) for t in loop.held_out]),
    }
    after = loop.evaluate(skills)
    rows = [
        ("training", len(loop.tasks), before["training"], after["suite"]),
        ("synthesised", len(loop.synth_envs), before["synthesised"],
         after["synthesised"]),
        ("held-out", len(loop.held_out), before["held_out"], after["held_out"]),
    ]
    print(f"  {'suite':<12} {'before':>8} {'after':>8}")
    for label, n, b, a in rows:
        print(f"  {label:<12} {_pct(b):>8} {_pct(a):>8}   ({n} tasks)")
    print()
    print("Honest limits: mock agent, mock trainer, no weight updates.")
    print("Improvement comes from distilled guard skills, not gradients.")
    print("See README.md for what this is — and is not.")


if __name__ == "__main__":
    main()
