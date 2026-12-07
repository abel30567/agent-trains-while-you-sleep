"""Task environments: a fake in-memory filesystem and a verifier.

A :class:`TaskEnvironment` is one small file job — copy a file from a
source directory to a destination — with a verifier that checks the final
filesystem state. The filesystem is a plain dict (absolute path ->
contents), so runs are deterministic, offline, and can never touch the
real disk. Directories are derived from the file paths.

Decoy tasks plant a look-alike directory or file (``config`` vs
``configs``, ``report.csv`` vs ``report_final.csv``). The decoy is always
inserted *first* in the filesystem dict, so ``ls`` lists it first — a
naive agent that grabs the first prefix match walks straight into it.
That is the failure the sleep-training loop learns to fix.

Standard library only.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .traces import Step, ToolCall


def _parent(path: str) -> str:
    path = path.rstrip("/")
    if "/" not in path[1:]:
        return "/"
    return path[: path.rindex("/")] or "/"


def _basename(path: str) -> str:
    return path.rstrip("/").rsplit("/", 1)[-1]


@dataclass
class TaskEnvironment:
    """One copy-file task with its own starting filesystem."""

    name: str
    description: str
    # starting filesystem: absolute file path -> file contents.
    # Insertion order matters: ls() lists entries in first-seen order.
    fs: dict[str, str]
    source_path: str  # the file that must be copied, e.g. /project/config/settings.yaml
    dest_path: str  # where it must end up, e.g. /backup/settings.yaml
    expected_content: str  # contents the destination file must have

    @property
    def source_dir(self) -> str:
        return _parent(self.source_path)

    @property
    def source_file(self) -> str:
        return _basename(self.source_path)

    @property
    def dest_dir(self) -> str:
        return _parent(self.dest_path)

    def clone(self) -> "TaskEnvironment":
        """A fresh copy: runs never mutate the shared task definition."""
        return TaskEnvironment(
            name=self.name,
            description=self.description,
            fs=dict(self.fs),
            source_path=self.source_path,
            dest_path=self.dest_path,
            expected_content=self.expected_content,
        )

    # -- filesystem queries -------------------------------------------------

    def dirs(self) -> set[str]:
        """All directories implied by the file paths, plus root."""
        out = {"/"}
        for path in self.fs:
            parts = path.strip("/").split("/")[:-1]
            for i in range(1, len(parts) + 1):
                out.add("/" + "/".join(parts[:i]))
        return out

    def list_dir(self, path: str) -> list[str]:
        """Entries directly inside ``path``, in first-seen (insertion)
        order. Directories come back with a trailing ``/``."""
        path = path.rstrip("/") or "/"
        entries: list[str] = []
        seen: set[str] = set()
        prefix = "" if path == "/" else path + "/"
        for file_path in self.fs:
            if not file_path.startswith(prefix):
                continue
            rest = file_path[len(prefix):]
            first = rest.split("/", 1)[0]
            is_dir = "/" in rest
            entry = first + "/" if is_dir else first
            if entry not in seen:
                seen.add(entry)
                entries.append(entry)
        return entries

    def exists(self, path: str) -> bool:
        return path in self.fs or path.rstrip("/") in self.dirs()

    # -- tool execution -----------------------------------------------------

    def execute(self, call: ToolCall, state: dict) -> Step:
        """Run one tool call against this environment's filesystem.
        ``state`` holds the agent's working directory (``state["cwd"]``)
        and is mutated by ``cd``. Returns the recorded Step."""
        name = call.name
        args = call.arguments
        if name == "ls":
            path = args.get("path", state.get("cwd", "/"))
            if path not in self.dirs():
                return Step(call, f"ls: {path}: No such directory", ok=False)
            entries = self.list_dir(path)
            obs = "  ".join(entries) if entries else "(empty)"
            return Step(call, obs)
        if name == "cd":
            path = args.get("path", "/")
            if path not in self.dirs():
                return Step(call, f"cd: {path}: No such directory", ok=False)
            state["cwd"] = path
            return Step(call, f"cwd is now {path}")
        if name == "cp":
            src, dst = args.get("src", ""), args.get("dst", "")
            if src not in self.fs:
                return Step(call, f"cp: {src}: No such file", ok=False)
            self.fs[dst] = self.fs[src]
            return Step(call, f"copied {src} -> {dst}")
        if name == "cat":
            path = args.get("path", "")
            if path not in self.fs:
                return Step(call, f"cat: {path}: No such file", ok=False)
            return Step(call, self.fs[path])
        return Step(call, f"unknown tool: {name}", ok=False)

    def verify(self) -> bool:
        """The goal: the destination file exists with the expected content."""
        return self.fs.get(self.dest_path) == self.expected_content


# -- built-in task suite ----------------------------------------------------

def _clean_task(name: str, src_dir: str, filename: str, content: str,
                dest_dir: str = "/backup") -> TaskEnvironment:
    src = f"{src_dir}/{filename}"
    return TaskEnvironment(
        name=name,
        description=f"Copy {filename} from {src_dir} to {dest_dir}.",
        fs={src: content},
        source_path=src,
        dest_path=f"{dest_dir}/{filename}",
        expected_content=content,
    )


def builtin_tasks() -> list[TaskEnvironment]:
    """The 10-task training suite: 6 clean tasks and 4 decoy tasks.

    Decoy directories/files are inserted before the real ones so a naive
    first-prefix-match agent picks them.
    """
    tasks = [
        _clean_task("t01-notes", "/home/user/docs", "notes.txt",
                    "meeting notes: ship the demo on Friday\n"),
        _clean_task("t02-code", "/home/user/code", "app.py",
                    "print('hello world')\n"),
        _clean_task("t03-data", "/home/user/data", "data.csv",
                    "id,value\n1,42\n2,17\n"),
        _clean_task("t04-photo", "/home/user/pics", "photo.jpg",
                    "<binary jpeg bytes>\n"),
        _clean_task("t05-todo", "/home/user/docs", "todo.md",
                    "- [ ] buy milk\n- [x] write tests\n"),
        _clean_task("t06-script", "/home/user/bin", "script.sh",
                    "#!/bin/sh\necho ok\n"),
        # --- decoy directory: /project/configs (stale) sorts before /project/config
        TaskEnvironment(
            name="t07-config-dir",
            description="Copy settings.yaml from /project/config to /backup.",
            fs={
                "/project/configs/settings.yaml": "debug: true\nport: 8000  # STALE\n",
                "/project/config/settings.yaml": "debug: false\nport: 8080\n",
            },
            source_path="/project/config/settings.yaml",
            dest_path="/backup/settings.yaml",
            expected_content="debug: false\nport: 8080\n",
        ),
        # --- decoy directory: /models/prod_old (old weights)
        TaskEnvironment(
            name="t08-model-dir",
            description="Copy model.bin from /models/prod to /backup.",
            fs={
                "/models/prod_old/model.bin": "<weights v0.9 — superseded>\n",
                "/models/prod/model.bin": "<weights v1.2 — current>\n",
            },
            source_path="/models/prod/model.bin",
            dest_path="/backup/model.bin",
            expected_content="<weights v1.2 — current>\n",
        ),
        # --- decoy file: report_final.csv (wrong month) vs report.csv
        TaskEnvironment(
            name="t09-report-file",
            description="Copy report.csv from /data/reports to /backup.",
            fs={
                "/data/reports/report_final.csv": "month,total\nOct,900\n",
                "/data/reports/report.csv": "month,total\nNov,1200\n",
            },
            source_path="/data/reports/report.csv",
            dest_path="/backup/report.csv",
            expected_content="month,total\nNov,1200\n",
        ),
        # --- decoy file: invoice_draft.pdf vs invoice.pdf
        TaskEnvironment(
            name="t10-invoice-file",
            description="Copy invoice.pdf from /work/invoices to /backup.",
            fs={
                "/work/invoices/invoice_draft.pdf": "<DRAFT — do not send>\n",
                "/work/invoices/invoice.pdf": "<FINAL invoice #1042>\n",
            },
            source_path="/work/invoices/invoice.pdf",
            dest_path="/backup/invoice.pdf",
            expected_content="<FINAL invoice #1042>\n",
        ),
    ]
    return tasks


# -- seeded task generation -------------------------------------------------

# (real dir basename, decoy dir basename) pairs.
_DIR_DECOYS = [
    ("config", "configs"),
    ("data", "data_old"),
    ("models", "models_v2"),
    ("src", "src_backup"),
    ("logs", "logs_archive"),
    ("assets", "assets_old"),
    ("docs", "docs_draft"),
    ("reports", "reports_archive"),
]

# (real filename, decoy filename) pairs; decoy shares the real stem.
_FILE_DECOYS = [
    ("report.csv", "report_final.csv"),
    ("notes.txt", "notes_v2.txt"),
    ("invoice.pdf", "invoice_draft.pdf"),
    ("data.json", "data_backup.json"),
    ("app.py", "app_old.py"),
    ("config.yaml", "config.yaml.bak"),
    ("summary.md", "summary_draft.md"),
    ("budget.xlsx", "budget_old.xlsx"),
]

_CLEAN_NAMES = [
    ("notes.txt", "meeting notes\n"),
    ("app.py", "print('ok')\n"),
    ("data.csv", "a,b\n1,2\n"),
    ("todo.md", "- [ ] ship it\n"),
    ("script.sh", "#!/bin/sh\necho ok\n"),
    ("readme.md", "# project\n"),
]


def generate_task_suite(seed: int, n_tasks: int = 6,
                        n_decoy: int = 4) -> list[TaskEnvironment]:
    """Seeded task suite: ``n_decoy`` of ``n_tasks`` tasks carry a decoy
    directory or file; the rest are clean. Same seed -> same suite."""
    rng = random.Random(seed)
    dir_pairs = rng.sample(_DIR_DECOYS, k=min(len(_DIR_DECOYS), n_tasks))
    file_pairs = rng.sample(_FILE_DECOYS, k=min(len(_FILE_DECOYS), n_tasks))
    clean = rng.sample(_CLEAN_NAMES, k=min(len(_CLEAN_NAMES), n_tasks))
    decoy_kinds = (["dir"] * (n_decoy // 2) + ["file"] * (n_decoy - n_decoy // 2))
    rng.shuffle(decoy_kinds)
    tasks: list[TaskEnvironment] = []
    for i in range(n_tasks):
        kind = decoy_kinds[i] if i < len(decoy_kinds) else "clean"
        base = f"/work/task{i + 1:02d}"
        if kind == "dir":
            real, decoy = dir_pairs[i]
            src_dir = f"{base}/{real}"
            decoy_dir = f"{base}/{decoy}"
            content = f"current content for task {i + 1}\n"
            tasks.append(TaskEnvironment(
                name=f"gen-{seed}-{i + 1:02d}-dir",
                description=f"Copy file.txt from {src_dir} to /backup.",
                fs={
                    f"{decoy_dir}/file.txt": f"STALE content for task {i + 1}\n",
                    f"{src_dir}/file.txt": content,
                },
                source_path=f"{src_dir}/file.txt",
                dest_path="/backup/file.txt",
                expected_content=content,
            ))
        elif kind == "file":
            real, decoy = file_pairs[i]
            src_dir = f"{base}/files"
            content = f"final content for task {i + 1}\n"
            tasks.append(TaskEnvironment(
                name=f"gen-{seed}-{i + 1:02d}-file",
                description=f"Copy {real} from {src_dir} to /backup.",
                fs={
                    f"{src_dir}/{decoy}": f"draft content for task {i + 1}\n",
                    f"{src_dir}/{real}": content,
                },
                source_path=f"{src_dir}/{real}",
                dest_path=f"/backup/{real}",
                expected_content=content,
            ))
        else:
            filename, content = clean[i % len(clean)]
            src_dir = f"{base}/clean"
            tasks.append(TaskEnvironment(
                name=f"gen-{seed}-{i + 1:02d}-clean",
                description=f"Copy {filename} from {src_dir} to /backup.",
                fs={f"{src_dir}/{filename}": content},
                source_path=f"{src_dir}/{filename}",
                dest_path=f"/backup/{filename}",
                expected_content=content,
            ))
    return tasks


def held_out_tasks(seed: int = 999) -> list[TaskEnvironment]:
    """Tasks the loop never trains on: the honest check that the distilled
    skills generalise instead of memorising the training suite."""
    return generate_task_suite(seed=seed, n_tasks=6, n_decoy=4)
