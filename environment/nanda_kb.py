from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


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


def generate_nanda_tasks(kb: MedicalKnowledgeBase, tasks: List[Dict]) -> List[Dict]:
    """Return the tasks as-is; hook for synthetic task generation."""
    kb.load_from_tasks(tasks)
    return tasks
