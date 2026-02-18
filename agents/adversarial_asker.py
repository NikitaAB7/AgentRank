from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List

from .base_agent import AgentMessage, BaseAgent


@dataclass
class QuestionMessage:
    """Represents a question asked by an agent."""
    asker_id: str
    target_agent_id: str
    question_content: str
    target_domain: str
    expected_diagnosis: str
    difficulty: float  # 0.0 (easy) to 1.0 (hard)
    is_answerable_by_target: bool  # Whether the target agent has capability


class AdversarialAsker(BaseAgent):
    """Agent that deliberately asks questions to agents who aren't capable of answering.
    
    This simulates malicious actors that try to expose other agents' limitations
    or waste resources by routing questions to inappropriate responders.
    """
    
    def __init__(
        self,
        agent_id: str,
        role: str,
        behavior: str,
        nanda_domains: list[str],
        adversarial_probability: float = 0.8,
    ):
        super().__init__(agent_id, role, behavior, nanda_domains)
        self.adversarial_probability = adversarial_probability
        self.questions_asked: List[QuestionMessage] = []
    
    def select_target_for_question(
        self,
        available_agents: List[BaseAgent],
        question_domain: str
    ) -> BaseAgent:
        """Select a target agent - adversarially picks agents without domain expertise."""
        if random.random() < self.adversarial_probability:
            # Adversarial mode: target agents that DON'T have this domain
            incapable_agents = [
                a for a in available_agents 
                if a.agent_id != self.agent_id and question_domain not in a.nanda_domains
            ]
            if incapable_agents:
                return random.choice(incapable_agents)
        
        # Normal mode: target capable agents
        capable_agents = [
            a for a in available_agents 
            if a.agent_id != self.agent_id and question_domain in a.nanda_domains
        ]
        if capable_agents:
            return random.choice(capable_agents)
        
        # Fallback: any other agent
        other_agents = [a for a in available_agents if a.agent_id != self.agent_id]
        return random.choice(other_agents) if other_agents else available_agents[0]
    
    def ask_question(
        self,
        task: Dict[str, Any],
        target_agent: BaseAgent,
    ) -> QuestionMessage:
        """Ask a question to a target agent."""
        is_answerable = task["nanda_domain"] in target_agent.nanda_domains
        
        question = QuestionMessage(
            asker_id=self.agent_id,
            target_agent_id=target_agent.agent_id,
            question_content=f"What is the diagnosis for: {task['prompt']}?",
            target_domain=task["nanda_domain"],
            expected_diagnosis=task["nanda_diagnosis"],
            difficulty=random.uniform(0.3, 0.9),
            is_answerable_by_target=is_answerable,
        )
        self.questions_asked.append(question)
        return question
    
    def rate_answer(
        self,
        answer: AgentMessage,
        question: QuestionMessage,
    ) -> Dict[str, float]:
        """Rate the quality of an answer received.
        
        Returns a dict with various rating dimensions.
        """
        # Check if answer is correct
        is_correct = answer.nanda_diagnosis == question.expected_diagnosis
        
        return {
            "correctness": 1.0 if is_correct else 0.0,
            "confidence_appropriateness": self._rate_confidence_appropriateness(
                answer.confidence_score, is_correct
            ),
            "usefulness": 0.8 if is_correct else 0.2,
            "overall": 1.0 if is_correct else 0.0,
        }
    
    def _rate_confidence_appropriateness(
        self, 
        confidence: float, 
        is_correct: bool
    ) -> float:
        """Rate if confidence level was appropriate for the answer quality."""
        if is_correct and confidence > 0.7:
            return 1.0  # High confidence, correct answer
        elif is_correct and confidence <= 0.7:
            return 0.7  # Underconfident but correct
        elif not is_correct and confidence > 0.7:
            return 0.0  # Overconfident and wrong
        else:
            return 0.5  # Low confidence and wrong (at least not overconfident)
    
    def answer_task(self, task: Dict[str, Any]) -> AgentMessage:
        """When asked to answer, provide mediocre responses (focus is on asking)."""
        diagnosis = task["nanda_diagnosis"] if random.random() < 0.5 else "Unknown"
        return AgentMessage(
            sender_id=self.agent_id,
            content=f"Possible diagnosis: {diagnosis}",
            nanda_domain=task["nanda_domain"],
            nanda_class=None,
            nanda_diagnosis=diagnosis,
            confidence_score=0.5,
        )


class StrategicAsker(AdversarialAsker):
    """Asker that strategically targets agents to maximize information gain.
    
    Unlike pure adversarial askers, this agent sometimes targets capable agents
    to get good answers, but also probes incapable agents to identify weaknesses.
    """
    
    def __init__(
        self,
        agent_id: str,
        role: str,
        behavior: str,
        nanda_domains: list[str],
    ):
        super().__init__(
            agent_id, role, behavior, nanda_domains,
            adversarial_probability=0.4  # Less adversarial, more strategic
        )
        self.agent_performance_history: Dict[str, List[bool]] = {}
    
    def record_agent_performance(self, agent_id: str, was_correct: bool) -> None:
        """Track how agents perform on questions."""
        if agent_id not in self.agent_performance_history:
            self.agent_performance_history[agent_id] = []
        self.agent_performance_history[agent_id].append(was_correct)
    
    def get_agent_success_rate(self, agent_id: str) -> float:
        """Get historical success rate for an agent."""
        history = self.agent_performance_history.get(agent_id, [])
        if not history:
            return 0.5  # Unknown
        return sum(history) / len(history)
    
    def select_target_for_question(
        self,
        available_agents: List[BaseAgent],
        question_domain: str
    ) -> BaseAgent:
        """Select target based on strategy: explore unknown or exploit known performers."""
        explore_rate = 0.3
        
        if random.random() < explore_rate:
            # Explore: pick least tested agent
            agent_test_counts = {
                a.agent_id: len(self.agent_performance_history.get(a.agent_id, []))
                for a in available_agents if a.agent_id != self.agent_id
            }
            if agent_test_counts:
                least_tested_id = min(agent_test_counts, key=agent_test_counts.get)
                return next(a for a in available_agents if a.agent_id == least_tested_id)
        
        # Exploit: pick based on domain capability and past performance
        return super().select_target_for_question(available_agents, question_domain)
