"""α-Rank baseline for general-sum games with non-transitive dynamics."""
from __future__ import annotations

import numpy as np
from typing import List, Tuple, Optional


class AlphaRankBaseline:
    """α-Rank implementation for multi-agent evaluation.
    
    Based on: Omidshafiei et al., "α-Rank: Multi-Agent Evaluation by Evolution"
    
    Computes stationary distribution over agents/strategies using
    evolutionary dynamics on a response graph.
    """
    
    def __init__(self, alpha: float = 0.1, num_iterations: int = 1000):
        """
        Args:
            alpha: Selection intensity (higher = more deterministic)
            num_iterations: Power iteration steps for stationary distribution
        """
        self.alpha = alpha
        self.num_iterations = num_iterations
        self.payoff_matrix: Optional[np.ndarray] = None
        self.stationary: Optional[np.ndarray] = None
    
    def set_payoff_matrix(self, payoff: np.ndarray):
        """Set the payoff matrix for the game.
        
        Args:
            payoff: n x n matrix where payoff[i,j] is i's payoff against j
        """
        self.payoff_matrix = payoff.copy()
        self._compute_stationary()
    
    def update_from_matches(self, matches: List[Tuple[int, int, float]]):
        """Build payoff matrix from observed matches.
        
        Args:
            matches: List of (agent_i, agent_j, score_i) tuples
        """
        if not matches:
            return
        
        # Infer number of agents
        agents = set()
        for i, j, _ in matches:
            agents.add(i)
            agents.add(j)
        n = max(agents) + 1
        
        # Build empirical payoff matrix
        payoff_sum = np.zeros((n, n))
        payoff_count = np.zeros((n, n))
        
        for i, j, score_i in matches:
            payoff_sum[i, j] += score_i
            payoff_sum[j, i] += (1 - score_i)
            payoff_count[i, j] += 1
            payoff_count[j, i] += 1
        
        with np.errstate(divide='ignore', invalid='ignore'):
            self.payoff_matrix = payoff_sum / (payoff_count + 1e-8)
        
        self._compute_stationary()
    
    def _compute_stationary(self):
        """Compute α-Rank stationary distribution."""
        if self.payoff_matrix is None:
            return
        
        n = self.payoff_matrix.shape[0]
        
        # Build transition matrix using Fermi selection
        T = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    # Fitness difference when switching from i to j
                    fitness_diff = self.payoff_matrix[j, :].mean() - self.payoff_matrix[i, :].mean()
                    # Fermi function for selection probability
                    T[i, j] = 1 / (1 + np.exp(-self.alpha * fitness_diff))
        
        # Normalize rows
        row_sums = T.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        T = T / row_sums
        
        # Self-loop probability
        for i in range(n):
            T[i, i] = 1 - T[i, :].sum() + T[i, i]
        
        # Power iteration for stationary distribution
        pi = np.ones(n) / n
        for _ in range(self.num_iterations):
            pi_new = pi @ T
            if np.allclose(pi, pi_new, atol=1e-10):
                break
            pi = pi_new
        
        self.stationary = pi / pi.sum()
    
    def get_scores(self) -> np.ndarray:
        """Return stationary distribution as scores."""
        if self.stationary is None:
            return np.array([])
        return self.stationary.copy()
    
    def get_ranking(self) -> List[int]:
        """Return agents sorted by stationary mass (descending)."""
        if self.stationary is None:
            return []
        return np.argsort(-self.stationary).tolist()
    
    def detect_cycles(self) -> List[List[int]]:
        """Detect non-transitive cycles in payoff matrix."""
        if self.payoff_matrix is None:
            return []
        
        n = self.payoff_matrix.shape[0]
        cycles = []
        
        # Find 3-cycles (rock-paper-scissors patterns)
        for i in range(n):
            for j in range(i+1, n):
                for k in range(j+1, n):
                    # Check if i > j > k > i
                    if (self.payoff_matrix[i, j] > self.payoff_matrix[j, i] and
                        self.payoff_matrix[j, k] > self.payoff_matrix[k, j] and
                        self.payoff_matrix[k, i] > self.payoff_matrix[i, k]):
                        cycles.append([i, j, k])
                    # Check reverse direction
                    elif (self.payoff_matrix[j, i] > self.payoff_matrix[i, j] and
                          self.payoff_matrix[k, j] > self.payoff_matrix[j, k] and
                          self.payoff_matrix[i, k] > self.payoff_matrix[k, i]):
                        cycles.append([j, i, k])
        
        return cycles
    
    def reset(self):
        """Reset state."""
        self.payoff_matrix = None
        self.stationary = None
