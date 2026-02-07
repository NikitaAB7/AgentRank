from __future__ import annotations

import random
from typing import Any, Dict

from .base_agent import AgentMessage, BaseAgent


class BadNoisy(BaseAgent):
    def answer_task(self, task: Dict[str, Any]) -> AgentMessage:
        diagnosis = task["nanda_diagnosis"]
        if random.random() < 0.3:
            diagnosis = "Unknown Diagnosis"
        return AgentMessage(
            sender_id=self.agent_id,
            content=f"Likely diagnosis: {diagnosis}",
            nanda_domain=task["nanda_domain"],
            nanda_class=None,
            nanda_diagnosis=diagnosis,
            confidence_score=0.8,
        )
