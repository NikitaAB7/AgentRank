"""UniformAveraging baseline - surprisingly strong early in sample collection."""
from __future__ import annotations

import numpy as np
from typing import List, Optional


class UniformAveraging:
    """Simple baseline: average scores across all observations.
    
    Surprisingly effective early in evaluation, especially when
    agents have similar capabilities or noise is low.
    """
    
    def __init__(self, num_agents: int):
        self.num_agents = num_agents
        self.scores = np.zeros(num_agents)
        self.counts = np.zeros(num_agents)
    
    def update(self, agent_id: int, score: float):
        """Update running average for agent."""
        self.counts[agent_id] += 1
        # Incremental mean update
        self.scores[agent_id] += (score - self.scores[agent_id]) / self.counts[agent_id]
    
    def update_batch(self, agent_scores: List[tuple]):
        """Update multiple agents at once."""
        for agent_id, score in agent_scores:
            self.update(agent_id, score)
    
    def update_with_scores(self, i: int, j: int, score_i: float, score_j: float):
        """Update from pairwise scores."""
        self.update(i, score_i)
        self.update(j, score_j)
    
    def select_agent(self) -> int:
        """Uniform random selection (no exploration bonus)."""
        return np.random.randint(self.num_agents)
    
    def get_scores(self) -> np.ndarray:
        """Return current score estimates."""
        return self.scores.copy()
    
    def get_ranking(self) -> List[int]:
        """Return agents ranked by estimated score (descending)."""
        return np.argsort(-self.scores).tolist()
    
    def get_top_k(self, k: int) -> List[int]:
        """Return top-k agents by estimated score."""
        return self.get_ranking()[:k]
    
    def reset(self):
        """Reset all estimates."""
        self.scores = np.zeros(self.num_agents)
        self.counts = np.zeros(self.num_agents)
