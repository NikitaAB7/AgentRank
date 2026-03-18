"""BasicUCB - Upper Confidence Bound for stochastic bandit ranking."""
from __future__ import annotations

import numpy as np
from typing import List


class BasicUCB:
    """UCB1 algorithm for stochastic multi-armed bandit ranking.
    
    Balances exploration and exploitation using upper confidence bounds.
    Selects agents with highest UCB value: mean + c * sqrt(log(t) / n_i)
    """
    
    def __init__(self, num_agents: int, c: float = 2.0):
        self.num_agents = num_agents
        self.c = c  # Exploration constant
        self.means = np.zeros(num_agents)
        self.counts = np.zeros(num_agents)
        self.t = 0  # Total time steps
    
    def select_agent(self) -> int:
        """Select agent with highest UCB value."""
        self.t += 1
        
        # Initialize: try each agent once
        if self.t <= self.num_agents:
            return self.t - 1
        
        # UCB1 formula
        ucb_values = self.means + self.c * np.sqrt(
            np.log(self.t) / (self.counts + 1e-8)
        )
        return int(np.argmax(ucb_values))
    
    def update(self, agent_id: int, reward: float):
        """Update mean estimate for agent."""
        self.counts[agent_id] += 1
        # Incremental mean
        self.means[agent_id] += (reward - self.means[agent_id]) / self.counts[agent_id]
    
    def get_scores(self) -> np.ndarray:
        """Return current mean estimates."""
        return self.means.copy()
    
    def get_ranking(self) -> List[int]:
        """Return agents ranked by mean estimate (descending)."""
        return np.argsort(-self.means).tolist()
    
    def get_ucb_values(self) -> np.ndarray:
        """Return current UCB values for all agents."""
        if self.t == 0:
            return np.full(self.num_agents, np.inf)
        return self.means + self.c * np.sqrt(
            np.log(self.t + 1) / (self.counts + 1e-8)
        )
    
    def reset(self):
        """Reset all estimates."""
        self.means = np.zeros(self.num_agents)
        self.counts = np.zeros(self.num_agents)
        self.t = 0
