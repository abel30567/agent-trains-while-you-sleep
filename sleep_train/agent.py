"""MockAgent: a deterministic stand-in for a tool-using agent.

The agent works on a :class:`~sleep_train.envs.TaskEnvironment` with four
tools — ``ls``, ``cd``, ``cp``, ``cat`` — against the environment's fake
in-memory filesystem. There is no real model here: the "planner" is a
small rule-based policy that decides the next tool call from the task,
the observations so far, and the skills it has been given.

Skills are plain strings the planner consults. Two sentinels matter:

* ``verify-directory`` — list the parent directory and match the
  directory name *exactly* instead of grabbing the first similar name.
* ``verify-file`` — list the directory and match the filename *exactly*,
  then ``cat`` the destination to confirm the copy.

Without the relevant skill the agent is naive but deterministic: it
takes the first entry in ``ls`` order whose name starts with the target
name. Because decoy directories and files are listed first, that is
exactly how it walks into ``configs`` instead of ``config`` or copies
``report_final.csv`` instead of ``report.csv`` — the failure modes from
the reel. With the skill it verifies first and succeeds.

Standard library only.
"""

from __future__ import annotations

from .envs import TaskEnvironment
from .traces import Step, ToolCall, Trajectory

# Skill sentinels. A distilled guard skill is a plain-English string that
# contains one of these, so the planner can consult it.
SKILL_VERIFY_DIRECTORY = "verify-directory"
SKILL_VERIFY_FILE = "verify-file"

MAX_STEPS = 12


def _stem(filename: str) -> str:
    """Name before the first dot: 'report.csv' -> 'report'."""
    return filename.split(".", 1)[0]


def _parse_ls(observation: str) -> list[str]:
    if observation in ("(empty)",) or "No such directory" in observation:
        return []
    return observation.split()


class MockAgent:
    """A mock tool-using agent. ``skills`` is a list of plain strings;
    the planner checks them for the ``verify-*`` sentinels."""

    def __init__(self, skills: list[str] | None = None):
        self.skills = list(skills or [])

    def _has_skill(self, sentinel: str) -> bool:
        return any(sentinel in skill for skill in self.skills)

    def run(self, env: TaskEnvironment, max_steps: int = MAX_STEPS) -> Trajectory:
        """Run the agent on a fresh clone of ``env`` and return the trace."""
        env = env.clone()
        state: dict = {"cwd": "/"}
        steps: list[Step] = []
        listed: set[str] = set()       # directories already ls'd
        parent_entries: list[str] = []  # last ls of the source parent
        dir_entries: list[str] = []     # last ls of the chosen dir
        chosen_dir: str | None = None
        copied = False
        confirmed = False

        verify_dir = self._has_skill(SKILL_VERIFY_DIRECTORY)
        verify_file = self._has_skill(SKILL_VERIFY_FILE)

        for _ in range(max_steps):
            if confirmed:
                break
            if chosen_dir is None:
                # Phase 1: find the source directory.
                parent = env.source_dir.rsplit("/", 1)[0] or "/"
                if parent not in listed:
                    call = ToolCall("ls", {"path": parent})
                    step = env.execute(call, state)
                    steps.append(step)
                    listed.add(parent)
                    parent_entries = _parse_ls(step.observation)
                    continue
                target = env.source_dir.rsplit("/", 1)[-1]
                dirs = [e.rstrip("/") for e in parent_entries if e.endswith("/")]
                if verify_dir:
                    pick = target if target in dirs else None
                else:
                    pick = next((d for d in dirs if d.startswith(target)), None)
                if pick is None:
                    steps.append(Step(
                        ToolCall("ls", {"path": parent}),
                        f"no directory matching {target!r} found", ok=False))
                    break
                chosen_dir = f"{parent}/{pick}" if parent != "/" else f"/{pick}"
                call = ToolCall("cd", {"path": chosen_dir})
                steps.append(env.execute(call, state))
                continue
            if chosen_dir not in listed:
                # Phase 2: look inside the chosen directory.
                call = ToolCall("ls", {"path": chosen_dir})
                step = env.execute(call, state)
                steps.append(step)
                listed.add(chosen_dir)
                dir_entries = _parse_ls(step.observation)
                continue
            if not copied:
                # Phase 3: pick the file and copy it.
                target = env.source_file
                files = [e for e in dir_entries if not e.endswith("/")]
                if verify_file:
                    pick = target if target in files else None
                else:
                    pick = next((f for f in files
                                 if f.startswith(_stem(target))), None)
                if pick is None:
                    steps.append(Step(
                        ToolCall("cp", {"src": f"{chosen_dir}/{target}",
                                        "dst": env.dest_path}),
                        f"cp: {chosen_dir}/{target}: No such file", ok=False))
                    break
                call = ToolCall("cp", {"src": f"{chosen_dir}/{pick}",
                                       "dst": env.dest_path})
                steps.append(env.execute(call, state))
                copied = True
                continue
            # Phase 4: the skilled agent confirms the copy; the naive one
            # just stops.
            if verify_file:
                call = ToolCall("cat", {"path": env.dest_path})
                steps.append(env.execute(call, state))
            confirmed = True

        return Trajectory(
            task_id=env.name,
            task_description=env.description,
            steps=steps,
            success=env.verify(),
            skills=list(self.skills),
        )
