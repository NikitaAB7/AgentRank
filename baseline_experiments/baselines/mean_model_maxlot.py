"""MeanModelMaxLot - Mean Model with Maximal Lotteries (VasE variant)."""
from __future__ import annotations

import numpy as np
from typing import List, Dict, Optional
from scipy.optimize import linprog


class MeanModelMaxLot:
    """Mean Model with Maximal Lotteries aggregation.
    
    Combines average score estimation with tournament-style
    maximal lottery computation for robust ranking.
    """
    
    def __init__(self, num_agents: int):
        self.num_agents = num_agents
        
        # Score tracking
        self.score_sums = np.zeros(num_agents)
        self.score_counts = np.zeros(num_agents)
        
        # Pairwise comparison matrix
        self.comparison_matrix = np.zeros((num_agents, num_agents))
        self.comparison_counts = np.zeros((num_agents, num_agents))
    
    def update(self, agent_id: int, score: float):
        """Update mean score for agent."""
        self.score_counts[agent_id] += 1
        self.score_sums[agent_id] += score
    
    def update_comparison(self, i: int, j: int, margin: float):
        """Update pairwise comparison.
        
        Args:
            margin: Positive if i > j, negative if j > i
        """
        self.comparison_counts[i, j] += 1
        self.comparison_counts[j, i] += 1
        
        if margin > 0:
            self.comparison_matrix[i, j] += 1
        elif margin < 0:
            self.comparison_matrix[j, i] += 1
        else:
            self.comparison_matrix[i, j] += 0.5
            self.comparison_matrix[j, i] += 0.5
    
    def add_task_scores(self, task_scores: Dict[int, float]):
        """Add a complete task observation."""
        agents = list(task_scores.keys())
        
        for agent_id, score in task_scores.items():
            self.update(agent_id, score)
        
        # Update pairwise comparisons
        for i, agent_i in enumerate(agents):
            for agent_j in agents[i+1:]:
                margin = task_scores[agent_i] - task_scores[agent_j]
                self.update_comparison(agent_i, agent_j, margin)
    
    def mean_scores(self) -> np.ndarray:
        """Return mean score estimates."""
        with np.errstate(divide='ignore', invalid='ignore'):
            means = self.score_sums / (self.score_counts + 1e-8)
        means[self.score_counts == 0] = 0
        return means
    
    def margin_matrix(self) -> np.ndarray:
        """Return pairwise margin matrix M[i,j] = P(i>j) - P(j>i)."""
        with np.errstate(divide='ignore', invalid='ignore'):
            win_probs = self.comparison_matrix / (self.comparison_counts + 1e-8)
        
        # Margin: win_prob[i,j] - win_prob[j,i]
        margin = win_probs - win_probs.T
        return margin
    
    def compute_maximal_lottery(self) -> np.ndarray:
        """Compute maximal lottery distribution.
        
        Finds probability distribution p over agents such that
        p is not dominated by any other distribution in expectation.
        """
        n = self.num_agents
        M = self.margin_matrix()
        
        # LP formulation for maximal lottery
        # Maximize: min_j sum_i p_i * M[i,j]
        # Subject to: sum(p) = 1, p >= 0
        
        # Convert to standard LP
        # Variables: [p_1, ..., p_n, z] where z = min margin
        c = np.zeros(n + 1)
        c[-1] = -1  # Maximize z
        
        # Constraints: sum_i p_i * M[i,j] >= z for all j
        # i.e., -sum_i p_i * M[i,j] + z <= 0
        A_ub = np.zeros((n, n + 1))
        for j in range(n):
            A_ub[j, :n] = -M[:, j]
            A_ub[j, -1] = 1
        b_ub = np.zeros(n)
        
        # Equality: sum(p) = 1
        A_eq = np.zeros((1, n + 1))
        A_eq[0, :n] = 1
        b_eq = np.array([1.0])
        
        # Bounds: p >= 0, z unbounded
        bounds = [(0, 1) for _ in range(n)] + [(None, None)]
        
        try:
            result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                           bounds=bounds, method='highs')
            if result.success:
                return result.x[:n]
        except Exception:
            pass
        
        # Fallback to uniform
        return np.ones(n) / n
    
    def get_scores(self) -> np.ndarray:
        """Return combined scores (mean + maximal lottery weight)."""
        means = self.mean_scores()
        lottery = self.compute_maximal_lottery()
        
        # Weighted combination
        combined = 0.6 * means / (means.max() + 1e-8) + 0.4 * lottery
        return combined
    
    def get_ranking(self) -> List[int]:
        """Return agents sorted by combined score."""
        return np.argsort(-self.get_scores()).tolist()
    
    def reset(self):
        """Reset all state."""
        self.score_sums = np.zeros(self.num_agents)
        self.score_counts = np.zeros(self.num_agents)
        self.comparison_matrix = np.zeros((self.num_agents, self.num_agents))
        self.comparison_counts = np.zeros((self.num_agents, self.num_agents))
