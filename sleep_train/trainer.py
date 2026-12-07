"""The overnight loop: collect traces, find failures, train, evaluate.

:class:`OvernightLoop` is the five-stage loop from the reel, at laptop
scale:

1. **Collect** — run the agent over the task suite, save every trace.
2. **Analyse** — find the exact failing step in each failed trace.
3. **Cluster** — group failures by type and signature, rank by impact.
4. **Synthesise** — build fresh environments reproducing the top
   clusters (3 per cluster), so practice targets the real weaknesses.
5. **Train** — rejection sampling (keep the passing traces, discard the
   failing ones) plus skill distillation: one guard skill per top
   cluster, in the GEPA prompt/skill-evolution spirit.

Then **evaluate**: rerun with the new skills on the original suite, the
synthesised envs, and a held-out suite the loop never trained on.

Honest limits: there is no weight training here. The "training" is
rejection sampling plus distilled guard skills the planner consults.
Improvement comes from the skills, not gradient updates — the mock
agent, mock trainer, and laptop scale are the point, not a pretence of
MiMo-scale RL.

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .agent import MockAgent
from .clustering import Cluster, cluster_failures
from .env_synthesis import check_discriminates, guard_skill_for, synthesize_env
from .envs import TaskEnvironment, builtin_tasks, held_out_tasks
from .failure_analysis import Failure, analyze
from .traces import TraceStore, Trajectory

# How many of the top clusters get new environments and a guard skill.
TOP_CLUSTERS = 2
# Synthesised environments per top cluster.
ENVS_PER_CLUSTER = 3


def pass_rate(traces: list[Trajectory]) -> float:
    """Fraction of traces that succeeded (0.0 when there are none)."""
    if not traces:
        return 0.0
    return sum(1 for t in traces if t.success) / len(traces)


@dataclass
class OvernightReport:
    """Everything one overnight run learned, for the demo and the tests."""

    before: dict[str, float] = field(default_factory=dict)
    after: dict[str, float] = field(default_factory=dict)
    # pass rates per suite, before and after training.
    clusters: list[Cluster] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    kept_traces: int = 0
    discarded_traces: int = 0
    synth_envs: int = 0
    synth_discriminating: int = 0
    n_traces: int = 0
    n_failures: int = 0

    def to_dict(self) -> dict:
        return {
            "before": self.before,
            "after": self.after,
            "clusters": [str(c) for c in self.clusters],
            "skills": self.skills,
            "kept_traces": self.kept_traces,
            "discarded_traces": self.discarded_traces,
            "synth_envs": self.synth_envs,
            "synth_discriminating": self.synth_discriminating,
            "n_traces": self.n_traces,
            "n_failures": self.n_failures,
        }


class OvernightLoop:
    """The five-stage sleep-training loop. Each stage is a separate
    method so it can be tested on its own; :meth:`run` chains them."""

    def __init__(self, tasks: list[TaskEnvironment] | None = None,
                 held_out: list[TaskEnvironment] | None = None,
                 trace_path: str | None = None,
                 seed: int = 7):
        self.tasks = tasks if tasks is not None else builtin_tasks()
        self.held_out = held_out if held_out is not None else held_out_tasks()
        self.store = TraceStore(trace_path) if trace_path else None
        self.seed = seed
        self.skills: list[str] = []
        self.traces: list[Trajectory] = []
        self.failures: list[Failure] = []
        self.clusters: list[Cluster] = []
        self.synth_envs: list[TaskEnvironment] = []
        self.kept_traces: int = 0
        self.discarded_traces: int = 0

    # -- stage 1: collect ---------------------------------------------------

    def collect(self, skills: list[str] | None = None) -> list[Trajectory]:
        """Run the agent over the task suite and return the traces."""
        agent = MockAgent(skills=skills)
        self.traces = [agent.run(task) for task in self.tasks]
        if self.store is not None:
            self.store.clear()
            self.store.extend(self.traces)
        return self.traces

    # -- stage 2: analyse ---------------------------------------------------

    def analyze(self) -> list[Failure]:
        """Diagnose the first failing step of every failed trace."""
        env_by_id = {t.name: t for t in self.tasks}
        self.failures = [
            f for f in (
                analyze(trace, env_by_id[trace.task_id])
                for trace in self.traces if not trace.success
            ) if f is not None
        ]
        return self.failures

    # -- stage 3: cluster ---------------------------------------------------

    def cluster(self) -> list[Cluster]:
        """Rank the failure clusters by count x severity."""
        self.clusters = cluster_failures(self.failures)
        return self.clusters

    def top_clusters(self, n: int = TOP_CLUSTERS) -> list[Cluster]:
        """The top clusters, one per failure type: two clusters with the
        same signature family (``config~configs`` and ``prod~prod_old``)
        distill to the *same* guard skill, so training spends its slots
        on distinct weaknesses instead of distilling one skill twice."""
        seen: set[str] = set()
        top: list[Cluster] = []
        for cluster in self.clusters:
            if cluster.type in seen:
                continue
            seen.add(cluster.type)
            top.append(cluster)
            if len(top) >= n:
                break
        return top

    # -- stage 4: synthesise ------------------------------------------------

    def synthesize(self) -> list[TaskEnvironment]:
        """Build fresh environments reproducing the top clusters:
        3 per cluster, each checked to discriminate (naive fails,
        skilled passes). Only discriminating envs are kept."""
        self.synth_envs = []
        for rank, cluster in enumerate(self.top_clusters()):
            for i in range(ENVS_PER_CLUSTER):
                env = synthesize_env(cluster, seed=self.seed * 100 + rank * 10 + i)
                if check_discriminates(env, cluster):
                    self.synth_envs.append(env)
        return self.synth_envs

    # -- stage 5: train -----------------------------------------------------

    def train(self) -> list[str]:
        """Rejection sampling + skill distillation.

        Keep the passing traces, discard the failing ones, and distill
        one guard skill per top cluster. Returns the new skills."""
        kept = [t for t in self.traces if t.success]
        discarded = [t for t in self.traces if not t.success]
        self.skills = [guard_skill_for(c) for c in self.top_clusters()]
        self.kept_traces = len(kept)
        self.discarded_traces = len(discarded)
        return self.skills

    # -- evaluate -----------------------------------------------------------

    def evaluate(self, skills: list[str]) -> dict[str, float]:
        """Pass rates with ``skills`` on the original suite, the
        synthesised envs, and the held-out suite."""
        agent = MockAgent(skills=skills)
        rates = {
            "suite": pass_rate([agent.run(t) for t in self.tasks]),
            "synthesised": pass_rate([agent.run(t) for t in self.synth_envs]),
            "held_out": pass_rate([agent.run(t) for t in self.held_out]),
        }
        return rates

    # -- full run -----------------------------------------------------------

    def run(self) -> OvernightReport:
        """Run the whole loop end to end and return the report."""
        self.collect(skills=[])
        before = {
            "suite": pass_rate(self.traces),
            "held_out": pass_rate([MockAgent().run(t) for t in self.held_out]),
        }
        self.analyze()
        self.cluster()
        self.synthesize()
        self.train()
        after = self.evaluate(self.skills)
        # Synthesised envs did not exist "before" in a meaningful sense,
        # but report the naive rate on them too, for the demo's table.
        before["synthesised"] = pass_rate(
            [MockAgent().run(t) for t in self.synth_envs])
        return OvernightReport(
            before=before,
            after=after,
            clusters=self.clusters,
            skills=self.skills,
            kept_traces=self.kept_traces,
            discarded_traces=self.discarded_traces,
            synth_envs=len(self.synth_envs),
            synth_discriminating=len(self.synth_envs),
            n_traces=len(self.traces),
            n_failures=len(self.failures),
        )
