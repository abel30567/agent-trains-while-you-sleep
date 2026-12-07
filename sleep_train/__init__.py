"""sleep_train — your agent trains while you sleep (laptop scale).

The five-stage loop from the reel: collect traces, analyse failures,
cluster them, synthesise environments that reproduce them, and train by
rejection sampling plus distilled guard skills. Mock agent, mock trainer,
no weights — improvement comes from the skills, not gradient updates.

Standard library only.
"""

from .agent import MockAgent, SKILL_VERIFY_DIRECTORY, SKILL_VERIFY_FILE
from .clustering import Cluster, cluster_failures
from .env_synthesis import check_discriminates, guard_skill_for, synthesize_env
from .envs import TaskEnvironment, builtin_tasks, generate_task_suite, held_out_tasks
from .failure_analysis import Failure, analyze
from .traces import Step, ToolCall, TraceStore, Trajectory
from .trainer import OvernightLoop, OvernightReport, pass_rate

__all__ = [
    "MockAgent",
    "SKILL_VERIFY_DIRECTORY",
    "SKILL_VERIFY_FILE",
    "Cluster",
    "cluster_failures",
    "check_discriminates",
    "guard_skill_for",
    "synthesize_env",
    "TaskEnvironment",
    "builtin_tasks",
    "generate_task_suite",
    "held_out_tasks",
    "Failure",
    "analyze",
    "Step",
    "ToolCall",
    "TraceStore",
    "Trajectory",
    "OvernightLoop",
    "OvernightReport",
    "pass_rate",
]
