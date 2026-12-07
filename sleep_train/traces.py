"""Traces: the raw material of the sleep-training loop.

Every agent run is recorded as a :class:`Trajectory` — the task, each tool
call and its observation, and whether the run ended in success. Traces are
stored one per line as JSONL so they can be collected overnight, inspected
by hand, and replayed without the agent.

Standard library only.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ToolCall:
    """One tool invocation: a name and its arguments."""

    name: str
    arguments: dict

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ToolCall":
        return cls(name=data["name"], arguments=dict(data.get("arguments", {})))


@dataclass
class Step:
    """One step of a run: the tool call, what the environment returned,
    and whether the call itself succeeded (a failed call is still a step —
    it is often the most informative one)."""

    tool_call: ToolCall
    observation: str
    ok: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Step":
        return cls(
            tool_call=ToolCall.from_dict(data["tool_call"]),
            observation=data.get("observation", ""),
            ok=data.get("ok", True),
        )


@dataclass
class Trajectory:
    """One complete agent run on one task."""

    task_id: str
    task_description: str
    steps: list[Step] = field(default_factory=list)
    success: bool = False
    skills: list[str] = field(default_factory=list)
    # skill strings the agent was running with, so a trace can be tied to
    # the policy version that produced it.

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict) -> "Trajectory":
        return cls(
            task_id=data["task_id"],
            task_description=data.get("task_description", ""),
            steps=[Step.from_dict(s) for s in data.get("steps", [])],
            success=data.get("success", False),
            skills=list(data.get("skills", [])),
        )

    @classmethod
    def from_json(cls, line: str) -> "Trajectory":
        return cls.from_dict(json.loads(line))


class TraceStore:
    """Append-only JSONL store for trajectories.

    ``TraceStore(path)`` appends one JSON object per line; :meth:`load`
    reads them all back. Blank lines are skipped so hand-edited files
    stay loadable.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(self, trajectory: Trajectory) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(trajectory.to_json() + "\n")

    def extend(self, trajectories: list[Trajectory]) -> None:
        for trajectory in trajectories:
            self.append(trajectory)

    def load(self) -> list[Trajectory]:
        if not self.path.exists():
            return []
        trajectories = []
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    trajectories.append(Trajectory.from_json(line))
        return trajectories

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
