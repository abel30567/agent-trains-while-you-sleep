"""Environment synthesis: turn a failure cluster into fresh practice.

Given a top failure cluster, :func:`synthesize_env` builds a new
:class:`~sleep_train.envs.TaskEnvironment` that reproduces the same
failure type with new names and layouts drawn from a seeded RNG — the
same goal shape (copy a file), a new decoy. This is the laptop-scale
analogue of Atropos at Nous Research, where new RL environments are
synthesised to reproduce the exact mistakes found in traces.

A synthesised environment is only useful if it discriminates: the
unskilled agent must fail it (same failure type) and the skilled agent
must pass it. :func:`check_discriminates` verifies exactly that, and
the test suite asserts it for every synthesised env.

Standard library only.
"""

from __future__ import annotations

import random

from .agent import SKILL_VERIFY_DIRECTORY, SKILL_VERIFY_FILE, MockAgent
from .clustering import Cluster
from .envs import TaskEnvironment
from .failure_analysis import analyze

# Fresh name pools, disjoint from the built-in suite, so synthesised envs
# are new practice rather than memorised tasks.
_DIR_DECOYS = [
    ("backup", "backups"),
    ("cache", "cache_old"),
    ("config", "config_new"),
    ("deploy", "deployments"),
    ("media", "media_raw"),
    ("output", "outputs"),
    ("source", "sources"),
    ("temp", "temp_files"),
]

_FILE_DECOYS = [
    ("final.txt", "final_v2.txt"),
    ("main.py", "main_old.py"),
    ("input.csv", "input_clean.csv"),
    ("draft.md", "draft_final.md"),
    ("image.png", "image_thumb.png"),
    ("settings.json", "settings_default.json"),
    ("notes.txt", "notes_old.txt"),
    ("plan.pdf", "plan_v2.pdf"),
]

# Guard skills distilled from each failure type. They are plain strings
# the planner consults via the verify-* sentinels (see agent.py), in the
# GEPA spirit: the "training" is evolving the prompt/skills, not weights.
GUARD_SKILLS = {
    "WRONG_DIRECTORY": (
        "verify-directory: Before entering a directory, list its parent "
        "and choose the directory name that matches EXACTLY. When several "
        "names look similar (config vs configs), never guess the first "
        "one — an exact match is the only acceptable choice."
    ),
    "WRONG_FILE": (
        "verify-file: Before copying a file, list the directory and choose "
        "the filename that matches EXACTLY, then cat the destination to "
        "confirm the copy. When several names look similar (report.csv vs "
        "report_final.csv), never copy the first similar one — match "
        "exactly and verify the content."
    ),
    "MISSING_CHECK": (
        "verify-file: Never copy a file you have not listed first. Always "
        "ls the directory, confirm the exact filename exists, and only "
        "then copy it."
    ),
}


def guard_skill_for(cluster: Cluster) -> str:
    """The guard skill distilled from a cluster's failure type."""
    return GUARD_SKILLS[cluster.type]


def synthesize_env(cluster: Cluster, seed: int) -> TaskEnvironment:
    """Build a fresh environment reproducing ``cluster``'s failure type.

    Same goal shape (copy one file to /backup), new decoy names and
    layout from the seeded RNG. The decoy is inserted first so a naive
    first-prefix-match agent picks it.
    """
    rng = random.Random(seed)
    base = f"/synth/s{seed:03d}"
    if cluster.type == "WRONG_DIRECTORY":
        real, decoy = rng.choice(_DIR_DECOYS)
        src_dir = f"{base}/{real}"
        decoy_dir = f"{base}/{decoy}"
        content = f"correct contents, seed {seed}\n"
        return TaskEnvironment(
            name=f"synth-{seed:03d}-dir",
            description=f"Copy data.txt from {src_dir} to /backup.",
            fs={
                f"{decoy_dir}/data.txt": f"stale contents, seed {seed}\n",
                f"{src_dir}/data.txt": content,
            },
            source_path=f"{src_dir}/data.txt",
            dest_path="/backup/data.txt",
            expected_content=content,
        )
    if cluster.type == "WRONG_FILE":
        real, decoy = rng.choice(_FILE_DECOYS)
        src_dir = f"{base}/files"
        content = f"final contents, seed {seed}\n"
        return TaskEnvironment(
            name=f"synth-{seed:03d}-file",
            description=f"Copy {real} from {src_dir} to /backup.",
            fs={
                f"{src_dir}/{decoy}": f"draft contents, seed {seed}\n",
                f"{src_dir}/{real}": content,
            },
            source_path=f"{src_dir}/{real}",
            dest_path=f"/backup/{real}",
            expected_content=content,
        )
    # MISSING_CHECK and anything else: a file that only exists after
    # looking — the blind-copy trap. The unskilled agent copies the
    # assumed name and fails; the skilled agent lists first and finds
    # the real name.
    real, _decoy = rng.choice(_FILE_DECOYS)
    src_dir = f"{base}/blind"
    content = f"checked contents, seed {seed}\n"
    return TaskEnvironment(
        name=f"synth-{seed:03d}-check",
        description=f"Copy {real} from {src_dir} to /backup.",
        fs={f"{src_dir}/{real}": content},
        source_path=f"{src_dir}/{real}",
        dest_path=f"/backup/{real}",
        expected_content=content,
    )


def check_discriminates(env: TaskEnvironment, cluster: Cluster) -> bool:
    """True if the env is useful practice: the unskilled agent fails it
    with the cluster's failure type, and the skilled agent passes it."""
    naive = MockAgent()
    skilled = MockAgent(skills=[guard_skill_for(cluster)])
    naive_trace = naive.run(env)
    if naive_trace.success:
        return False
    failure = analyze(naive_trace, env)
    if failure is None or failure.type != cluster.type:
        return False
    return skilled.run(env).success
