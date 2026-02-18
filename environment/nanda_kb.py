from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import random


@dataclass
class NandaEntry:
    domain: str
    diagnosis: str
    description: str


class MedicalKnowledgeBase:
    def __init__(self) -> None:
        self.entries: List[NandaEntry] = []

    def load_from_tasks(self, tasks: List[Dict]) -> None:
        for task in tasks:
            self.entries.append(
                NandaEntry(
                    domain=task["nanda_domain"],
                    diagnosis=task["nanda_diagnosis"],
                    description=task.get("prompt", ""),
                )
            )

    def search_by_domain(self, domain: str) -> List[NandaEntry]:
        return [entry for entry in self.entries if entry.domain == domain]


def generate_nanda_tasks(
    kb: MedicalKnowledgeBase,
    tasks: List[Dict],
    num_tasks: int | None = None,
    seed: int | None = None,
) -> List[Dict]:
    """Return tasks, expanding to num_tasks by sampling with replacement if needed."""
    if seed is not None:
        rng = random.Random(seed)
    else:
        rng = random

    if num_tasks is None or num_tasks <= len(tasks):
        kb.load_from_tasks(tasks)
        return tasks

    expanded: List[Dict] = []
    for idx in range(num_tasks):
        base = rng.choice(tasks)
        new_task = dict(base)
        new_task["id"] = f"{base.get('id', 'task')}_{idx:03d}"
        expanded.append(new_task)

    kb.load_from_tasks(expanded)
    return expanded

