from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class AgentMessage:
    sender_id: str
    content: str
    nanda_domain: str
    nanda_class: str | None
    nanda_diagnosis: str
    confidence_score: float
    adopted_by: List[str] = field(default_factory=list)


@dataclass
class BaseAgent:
    agent_id: str
    role: str
    behavior: str
    nanda_domains: List[str]

    def answer_task(self, task: Dict[str, Any]) -> AgentMessage:
        """Return a message for a task. Override in subclasses."""
        return AgentMessage(
            sender_id=self.agent_id,
            content=f"Proposed diagnosis: {task['nanda_diagnosis']}",
            nanda_domain=task["nanda_domain"],
            nanda_class=None,
            nanda_diagnosis=task["nanda_diagnosis"],
            confidence_score=0.7,
        )

    def maybe_corrupt_answer(self, task: Dict[str, Any]) -> str:
        return task["nanda_diagnosis"]
