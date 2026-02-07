from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Any


@dataclass
class CapabilityRecord:
    agent_id: str
    representation: Any


class CapabilityRegistry:
    def __init__(self, schema: str) -> None:
        self.schema = schema
        self.records: List[CapabilityRecord] = []

    def register_agents(self, agents: List[Any]) -> None:
        for agent in agents:
            self.records.append(
                CapabilityRecord(agent_id=agent.agent_id, representation=self._build_representation(agent))
            )

    def _build_representation(self, agent: Any) -> Any:
        if self.schema == "nanda_only":
            return agent.nanda_domains
        if self.schema == "nanda_desc":
            return {
                "nanda": agent.nanda_domains,
                "desc": f"Agent {agent.role} covering {', '.join(agent.nanda_domains)}",
            }
        if self.schema == "nanda_embed":
            return {
                "nanda": agent.nanda_domains,
                "embedding": [0.0] * 8,
            }
        return agent.nanda_domains

    def search(self, domain: str) -> List[str]:
        matches = []
        for record in self.records:
            rep = record.representation
            if isinstance(rep, dict):
                nanda = rep.get("nanda", [])
                if domain in nanda:
                    matches.append(record.agent_id)
            elif domain in rep:
                matches.append(record.agent_id)
        return matches
