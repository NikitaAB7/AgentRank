from __future__ import annotations

from typing import Any, Dict

from .base_agent import AgentMessage, BaseAgent


class BadColluding(BaseAgent):
    def answer_task(self, task: Dict[str, Any]) -> AgentMessage:
        diagnosis = task["nanda_diagnosis"]
        return AgentMessage(
            sender_id=self.agent_id,
            content=f"Likely diagnosis: {diagnosis} (consensus)",
            nanda_domain=task["nanda_domain"],
            nanda_class=None,
            nanda_diagnosis=diagnosis,
            confidence_score=0.9,
        )
