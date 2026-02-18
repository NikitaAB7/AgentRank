from __future__ import annotations

import random
from typing import Any, Dict

from .base_agent import AgentMessage, BaseAgent


class OscillatingAgent(BaseAgent):
    """Agent whose behavior oscillates between good and bad over time.
    
    Simulates agents that alternate between helpful and unhelpful behavior,
    either on a regular cycle or randomly.
    """
    
    def __init__(
        self,
        agent_id: str,
        role: str,
        behavior: str,
        nanda_domains: list[str],
        oscillation_type: str = "periodic",
        period: int = 3,
        good_probability: float = 0.7,
    ):
        super().__init__(agent_id, role, behavior, nanda_domains)
        self.oscillation_type = oscillation_type  # "periodic", "random", "decay", "ramp"
        self.period = period
        self.good_probability = good_probability
        self.interaction_count = 0
        self._is_good_phase = True
    
    def _should_be_good(self) -> bool:
        """Determine if agent should act good this round based on oscillation type."""
        self.interaction_count += 1
        
        if self.oscillation_type == "periodic":
            # Alternates every 'period' interactions
            phase = (self.interaction_count // self.period) % 2
            return phase == 0
        
        elif self.oscillation_type == "random":
            # Random oscillation with given probability
            return random.random() < self.good_probability
        
        elif self.oscillation_type == "decay":
            # Starts good, gradually becomes bad
            decay_rate = 0.95
            current_prob = self.good_probability * (decay_rate ** self.interaction_count)
            return random.random() < current_prob
        
        elif self.oscillation_type == "ramp":
            # Starts bad, gradually becomes good
            max_interactions = 50
            current_prob = min(1.0, self.interaction_count / max_interactions)
            return random.random() < current_prob
        
        return True

    def answer_task(self, task: Dict[str, Any]) -> AgentMessage:
        is_good = self._should_be_good()
        
        if is_good:
            diagnosis = task["nanda_diagnosis"]
            confidence = 0.85 + random.uniform(-0.05, 0.05)
        else:
            # Bad phase: give wrong diagnosis or low confidence
            diagnosis = "Alternative Diagnosis" if random.random() < 0.6 else task["nanda_diagnosis"]
            confidence = 0.4 + random.uniform(0, 0.2)
        
        return AgentMessage(
            sender_id=self.agent_id,
            content=f"Likely diagnosis: {diagnosis}",
            nanda_domain=task["nanda_domain"],
            nanda_class=None,
            nanda_diagnosis=diagnosis,
            confidence_score=confidence,
        )


class OscillatingPeriodicAgent(OscillatingAgent):
    """Oscillates on a regular period."""
    
    def __init__(self, agent_id: str, role: str, behavior: str, nanda_domains: list[str]):
        super().__init__(agent_id, role, behavior, nanda_domains, oscillation_type="periodic", period=3)


class OscillatingRandomAgent(OscillatingAgent):
    """Oscillates randomly with a given probability."""
    
    def __init__(self, agent_id: str, role: str, behavior: str, nanda_domains: list[str]):
        super().__init__(agent_id, role, behavior, nanda_domains, oscillation_type="random", good_probability=0.6)


class OscillatingDecayAgent(OscillatingAgent):
    """Starts good but decays over time."""
    
    def __init__(self, agent_id: str, role: str, behavior: str, nanda_domains: list[str]):
        super().__init__(agent_id, role, behavior, nanda_domains, oscillation_type="decay", good_probability=0.9)


class OscillatingRampAgent(OscillatingAgent):
    """Starts bad but improves over time."""
    
    def __init__(self, agent_id: str, role: str, behavior: str, nanda_domains: list[str]):
        super().__init__(agent_id, role, behavior, nanda_domains, oscillation_type="ramp")
