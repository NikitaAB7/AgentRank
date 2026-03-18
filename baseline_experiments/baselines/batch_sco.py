"""BatchSCO - Batch Score-based Comparison Optimization."""
from __future__ import annotations

import numpy as np
from typing import List, Dict, Tuple


class BatchSCO:
    """Batch Score-based Comparison Optimization.
    
    Collects scores in batches and optimizes ranking using
    pairwise comparison statistics.
    """
    
    def __init__(self, num_agents: int, batch_size: int = 100):
        """
        Args:
            num_agents: Number of agents
            batch_size: Number of observations before updating ranking
        """
        self.num_agents = num_agents
        self.batch_size = batch_size
        
        # Win matrix: wins[i,j] = times i beat j
        self.wins = np.zeros((num_agents, num_agents))
        self.comparisons = np.zeros((num_agents, num_agents))
        
        # Batch accumulator
        self.batch_scores: List[Dict[int, float]] = []
        
        # Current ranking estimate
        self.scores = np.zeros(num_agents)
    
    def add_observation(self, task_scores: Dict[int, float]):
        """Add task-level scores to batch."""
        self.batch_scores.append(task_scores)
        
        if len(self.batch_scores) >= self.batch_size:
            self._process_batch()
    
    def _process_batch(self):
        """Process accumulated batch and update win matrix."""
        for scores in self.batch_scores:
            agents = list(scores.keys())
            for i, agent_i in enumerate(agents):
                for agent_j in agents[i+1:]:
                    self.comparisons[agent_i, agent_j] += 1
                    self.comparisons[agent_j, agent_i] += 1
                    
                    if scores[agent_i] > scores[agent_j]:
                        self.wins[agent_i, agent_j] += 1
                    elif scores[agent_j] > scores[agent_i]:
                        self.wins[agent_j, agent_i] += 1
                    else:
                        # Tie: split
                        self.wins[agent_i, agent_j] += 0.5
                        self.wins[agent_j, agent_i] += 0.5
        
        self._update_scores()
        self.batch_scores = []
    
    def _update_scores(self):
        """Update score estimates from win matrix."""
        # Bradley-Terry-like score estimation
        with np.errstate(divide='ignore', invalid='ignore'):
            win_rates = self.wins / (self.comparisons + 1e-8)
        
        # Copeland-style scoring
        self.scores = (win_rates > 0.5).sum(axis=1).astype(float)
        
        # Add win rate margin
        margin = (win_rates - 0.5).sum(axis=1)
        self.scores += 0.1 * margin
    
    def update(self, agent_id: int, score: float):
        """Single agent update (adds to batch with others)."""
        # For single updates, accumulate and compare when batch is full
        pass
    
    def get_scores(self) -> np.ndarray:
        """Return current score estimates."""
        if self.batch_scores:
            self._process_batch()
        return self.scores.copy()
    
    def get_ranking(self) -> List[int]:
        """Return agents sorted by score."""
        return np.argsort(-self.get_scores()).tolist()
    
    def get_win_matrix(self) -> np.ndarray:
        """Return win probability matrix."""
        with np.errstate(divide='ignore', invalid='ignore'):
            return self.wins / (self.comparisons + 1e-8)
    
    def reset(self):
        """Reset all state."""
        self.wins = np.zeros((self.num_agents, self.num_agents))
        self.comparisons = np.zeros((self.num_agents, self.num_agents))
        self.batch_scores = []
        self.scores = np.zeros(self.num_agents)
