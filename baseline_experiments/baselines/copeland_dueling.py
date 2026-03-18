"""Copeland Dueling Bandits for pairwise feedback ranking."""
from __future__ import annotations

import numpy as np
from typing import List, Tuple


class CopelandDuelingBandits:
    """Copeland-based dueling bandit algorithm.
    
    Uses pairwise comparisons to estimate Copeland scores
    (number of opponents each agent beats).
    """
    
    def __init__(self, num_agents: int, exploration_bonus: float = 1.0):
        """
        Args:
            num_agents: Number of agents
            exploration_bonus: UCB-style exploration coefficient
        """
        self.num_agents = num_agents
        self.exploration_bonus = exploration_bonus
        
        # Pairwise statistics
        self.wins = np.zeros((num_agents, num_agents))
        self.matches = np.zeros((num_agents, num_agents))
        
        self.total_comparisons = 0
    
    def select_pair(self) -> Tuple[int, int]:
        """Select pair for comparison using UCB-style exploration."""
        n = self.num_agents
        
        # Ensure all pairs compared at least once
        for i in range(n):
            for j in range(i+1, n):
                if self.matches[i, j] == 0:
                    return i, j
        
        # UCB selection
        copeland = self.copeland_scores()
        
        # Uncertainty estimates
        uncertainty = np.zeros(n)
        for i in range(n):
            total_matches = self.matches[i, :].sum()
            if total_matches > 0:
                uncertainty[i] = np.sqrt(2 * np.log(self.total_comparisons + 1) / total_matches)
            else:
                uncertainty[i] = float('inf')
        
        ucb = copeland + self.exploration_bonus * uncertainty
        
        # Select champion (highest UCB)
        champion = int(np.argmax(ucb))
        
        # Select challenger (most uncertain pairing with champion)
        challenger_uncertainty = np.zeros(n)
        for j in range(n):
            if j != champion:
                if self.matches[champion, j] > 0:
                    challenger_uncertainty[j] = 1 / np.sqrt(self.matches[champion, j])
                else:
                    challenger_uncertainty[j] = float('inf')
        
        challenger_uncertainty[champion] = -float('inf')
        challenger = int(np.argmax(challenger_uncertainty))
        
        return champion, challenger
    
    def update(self, i: int, j: int, i_wins: bool):
        """Update statistics after comparison."""
        self.matches[i, j] += 1
        self.matches[j, i] += 1
        self.total_comparisons += 1
        
        if i_wins:
            self.wins[i, j] += 1
        else:
            self.wins[j, i] += 1
    
    def update_with_score(self, i: int, j: int, score_i: float):
        """Update with continuous score (probabilistic win)."""
        self.matches[i, j] += 1
        self.matches[j, i] += 1
        self.total_comparisons += 1
        
        self.wins[i, j] += score_i
        self.wins[j, i] += (1 - score_i)
    
    def win_probabilities(self) -> np.ndarray:
        """Return estimated win probability matrix."""
        with np.errstate(divide='ignore', invalid='ignore'):
            probs = self.wins / (self.matches + 1e-8)
        return probs
    
    def copeland_scores(self) -> np.ndarray:
        """Compute Copeland scores (number of opponents beaten)."""
        win_probs = self.win_probabilities()
        # Agent i beats j if P(i > j) > 0.5
        return (win_probs > 0.5).sum(axis=1).astype(float)
    
    def get_scores(self) -> np.ndarray:
        """Return Copeland scores."""
        return self.copeland_scores()
    
    def get_ranking(self) -> List[int]:
        """Return agents sorted by Copeland score."""
        scores = self.copeland_scores()
        # Tie-break by average win margin
        win_probs = self.win_probabilities()
        margins = (win_probs - 0.5).sum(axis=1)
        
        # Combined score
        combined = scores + 0.01 * margins
        return np.argsort(-combined).tolist()
    
    def condorcet_winner(self) -> int:
        """Find Condorcet winner (beats all others), or -1 if none."""
        scores = self.copeland_scores()
        max_score = self.num_agents - 1  # Must beat everyone
        
        candidates = np.where(scores == max_score)[0]
        if len(candidates) == 1:
            return int(candidates[0])
        return -1
    
    def reset(self):
        """Reset all statistics."""
        self.wins = np.zeros((self.num_agents, self.num_agents))
        self.matches = np.zeros((self.num_agents, self.num_agents))
        self.total_comparisons = 0
