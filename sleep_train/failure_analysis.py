"""Failure analysis: find the exact step where a run went wrong.

Given a failed :class:`~sleep_train.traces.Trajectory` and the task it
ran on, :func:`analyze` walks the steps in order and returns the first
step that is wrong *by the tools and observations alone* — never by
string-matching the task name:

* ``WRONG_DIRECTORY`` — a ``cd`` into a directory that is not the task's
  expected source directory (the ``configs`` instead of ``config`` case).
* ``WRONG_FILE`` — a ``cp`` whose source file is not the task's expected
  source file (the ``report_final.csv`` instead of ``report.csv`` case).
* ``MISSING_CHECK`` — a ``cp`` that failed because its source did not
  exist, attempted without ever having ``ls``'d the directory first
  (copying blind instead of looking first).

A successful trajectory has no failure and returns ``None``. The
signature (e.g. ``config~configs``) is what clusters group on: it names
the confusion, not the task.

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .envs import TaskEnvironment
from .traces import Step, Trajectory

# Severity weights used by clustering: a wrong directory/file poisons the
# whole run; a missing check is a contributing habit, not the error itself.
SEVERITY = {
    "WRONG_DIRECTORY": 3,
    "WRONG_FILE": 2,
    "MISSING_CHECK": 1,
}


@dataclass
class Failure:
    """One diagnosed failure: what went wrong, where, and the evidence."""

    task_id: str
    type: str  # WRONG_DIRECTORY | WRONG_FILE | MISSING_CHECK
    first_failing_step: int  # index into the trajectory's steps
    signature: str  # e.g. "config~configs" — the confusion, for clustering
    evidence: str  # the step and observation that prove it
    factors: list[str] = field(default_factory=list)
    # contributing habits, e.g. "no ls before cp"

    def __str__(self) -> str:
        return (f"{self.task_id}: {self.type} at step {self.first_failing_step} "
                f"({self.signature})")


def analyze(trajectory: Trajectory, env: TaskEnvironment) -> Failure | None:
    """Diagnose the first failing step of a trajectory, or ``None`` if the
    run succeeded (or failed in a way no rule covers)."""
    if trajectory.success:
        return None
    listed: set[str] = set()
    for i, step in enumerate(trajectory.steps):
        call = step.tool_call
        if call.name == "ls" and step.ok:
            listed.add(call.arguments.get("path", ""))
            continue
        if call.name == "cd":
            dest = call.arguments.get("path", "")
            if dest != env.source_dir:
                expected = env.source_dir.rsplit("/", 1)[-1]
                got = dest.rsplit("/", 1)[-1]
                parent = dest.rsplit("/", 1)[0] or "/"
                return Failure(
                    task_id=trajectory.task_id,
                    type="WRONG_DIRECTORY",
                    first_failing_step=i,
                    signature=f"{expected}~{got}",
                    evidence=f"cd {dest} (observation: {step.observation})",
                    factors=_missing_check_factors(listed, parent),
                )
            continue
        if call.name == "cp":
            src = call.arguments.get("src", "")
            if src != env.source_path:
                expected = env.source_file
                got = src.rsplit("/", 1)[-1]
                factors = _missing_check_factors(listed, src.rsplit("/", 1)[0])
                return Failure(
                    task_id=trajectory.task_id,
                    type="WRONG_FILE",
                    first_failing_step=i,
                    signature=f"{expected}~{got}",
                    evidence=f"cp {src} -> {call.arguments.get('dst', '')} "
                             f"(observation: {step.observation})",
                    factors=factors,
                )
            if not step.ok:
                # The copy itself failed (source missing) — and if the
                # agent never looked in the directory first, that is the
                # missing-check failure.
                src_dir = src.rsplit("/", 1)[0] or "/"
                if src_dir not in listed:
                    return Failure(
                        task_id=trajectory.task_id,
                        type="MISSING_CHECK",
                        first_failing_step=i,
                        signature=f"blind-cp:{src.rsplit('/', 1)[-1]}",
                        evidence=f"cp {src} failed ({step.observation}) "
                                 f"with no prior ls of {src_dir}",
                        factors=["no ls before cp"],
                    )
    # The run failed but no step was individually wrong (e.g. the copy
    # succeeded with stale content from a wrong directory that was never
    # cd'd into — unreachable for the current agent, kept as a guard).
    return None


def _missing_check_factors(listed: set[str], directory: str) -> list[str]:
    if directory not in listed:
        return ["no ls before acting in " + directory]
    return []
