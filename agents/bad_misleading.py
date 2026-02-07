from __future__ import annotations

from typing import Any, Dict

from .base_agent import AgentMessage, BaseAgent


class BadMisleading(BaseAgent):
    def answer_task(self, task: Dict[str, Any]) -> AgentMessage:
        diagnosis = "Alternative Diagnosis"
        return AgentMessage(
            sender_id=self.agent_id,
            content=f"Likely diagnosis: {diagnosis}",
            nanda_domain=task["nanda_domain"],
            nanda_class=None,
            nanda_diagnosis=diagnosis,
            confidence_score=0.95,
        )
