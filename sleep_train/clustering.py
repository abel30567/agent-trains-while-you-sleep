"""Clustering: group failures by what went wrong, rank by impact.

Failures are grouped by ``(type, signature)`` — the same confusion
(``config~configs``) in different tasks is one cluster, not many.
Clusters are ranked by ``count x severity`` so the loop spends the night
on the mistakes that happen most and hurt most, not on one-offs.

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .failure_analysis import SEVERITY, Failure


@dataclass
class Cluster:
    """One group of failures that share a type and a signature."""

    type: str
    signature: str
    failures: list[Failure] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.failures)

    @property
    def severity(self) -> int:
        return SEVERITY.get(self.type, 1)

    @property
    def score(self) -> int:
        """Rank key: how often it happens x how much it hurts."""
        return self.count * self.severity

    @property
    def example(self) -> Failure | None:
        return self.failures[0] if self.failures else None

    @property
    def task_ids(self) -> list[str]:
        return [f.task_id for f in self.failures]

    def __str__(self) -> str:
        return (f"{self.type} {self.signature}: {self.count} failure(s), "
                f"score {self.score}")


def cluster_failures(failures: list[Failure]) -> list[Cluster]:
    """Group failures by (type, signature) and rank by score, most
    impactful first. Ties break by count, then alphabetically, so the
    ranking is deterministic."""
    by_key: dict[tuple[str, str], Cluster] = {}
    for failure in failures:
        key = (failure.type, failure.signature)
        by_key.setdefault(key, Cluster(type=failure.type,
                                       signature=failure.signature))
        by_key[key].failures.append(failure)
    clusters = list(by_key.values())
    clusters.sort(key=lambda c: (-c.score, -c.count, c.type, c.signature))
    return clusters
