"""Elo rating systems - BatchElo and OnlineElo implementations."""
from __future__ import annotations

import numpy as np
from typing import List, Tuple


class EloRanking:
    """Base Elo rating system for pairwise comparisons.
    
    Uses the standard Elo formula with configurable K-factor.
    """
    
    def __init__(self, num_agents: int, k: float = 32.0, initial: float = 1500.0):
        self.num_agents = num_agents
        self.k = k  # K-factor (sensitivity)
        self.initial = initial
        self.ratings = np.full(num_agents, initial)
        self.match_counts = np.zeros(num_agents)
    
    def expected_score(self, rating_a: float, rating_b: float) -> float:
        """Expected win probability for player A against player B."""
        return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))
    
    def update_match(self, winner: int, loser: int, draw: bool = False):
        """Update ratings after a match."""
        expected_winner = self.expected_score(self.ratings[winner], self.ratings[loser])
        expected_loser = 1 - expected_winner
        
        if draw:
            actual_winner = 0.5
            actual_loser = 0.5
        else:
            actual_winner = 1.0
            actual_loser = 0.0
        
        self.ratings[winner] += self.k * (actual_winner - expected_winner)
        self.ratings[loser] += self.k * (actual_loser - expected_loser)
        self.match_counts[winner] += 1
        self.match_counts[loser] += 1
    
    def get_scores(self) -> np.ndarray:
        """Return current Elo ratings."""
        return self.ratings.copy()
    
    def get_ranking(self) -> List[int]:
        """Return agents ranked by Elo rating (descending)."""
        return np.argsort(-self.ratings).tolist()
    
    def predict_outcome(self, agent_a: int, agent_b: int) -> float:
        """Predict probability that agent_a beats agent_b."""
        return self.expected_score(self.ratings[agent_a], self.ratings[agent_b])
    
    def reset(self):
        """Reset all ratings."""
        self.ratings = np.full(self.num_agents, self.initial)
        self.match_counts = np.zeros(self.num_agents)


class OnlineElo(EloRanking):
    """Online Elo - updates immediately after each match.
    
    Standard real-time Elo updating for streaming pairwise data.
    """
    
    def select_pair(self) -> Tuple[int, int]:
        """Select pair with maximum uncertainty (least matches)."""
        # Prioritize under-sampled agents
        probs = 1.0 / (self.match_counts + 1)
        probs /= probs.sum()
        i = np.random.choice(self.num_agents, p=probs)
        j = np.random.choice([x for x in range(self.num_agents) if x != i])
        return i, j
    
    def update(self, i: int, j: int, i_wins: bool):
        """Update after observing match outcome."""
        if i_wins:
            self.update_match(i, j)
        else:
            self.update_match(j, i)
    
    def update_with_scores(self, i: int, j: int, score_i: float, score_j: float):
        """Update from pairwise scores (winner determined by higher score)."""
        if score_i > score_j:
            self.update_match(i, j)
        elif score_j > score_i:
            self.update_match(j, i)
        # If tied, no update


class BatchElo(EloRanking):
    """Batch Elo - accumulates updates and applies at end of batch.
    
    More stable for parallel/batch evaluation settings.
    Reduces order-dependence of sequential updates.
    """
    
    def __init__(self, num_agents: int, k: float = 32.0, initial: float = 1500.0):
        super().__init__(num_agents, k, initial)
        self.pending_deltas = np.zeros(num_agents)
        self.pending_counts = np.zeros(num_agents)
    
    def add_match(self, winner: int, loser: int, draw: bool = False):
        """Add match to pending batch (don't update yet)."""
        expected_winner = self.expected_score(self.ratings[winner], self.ratings[loser])
        expected_loser = 1 - expected_winner
        
        if draw:
            actual_winner = 0.5
            actual_loser = 0.5
        else:
            actual_winner = 1.0
            actual_loser = 0.0
        
        self.pending_deltas[winner] += self.k * (actual_winner - expected_winner)
        self.pending_deltas[loser] += self.k * (actual_loser - expected_loser)
        self.pending_counts[winner] += 1
        self.pending_counts[loser] += 1
    
    def update_batch(self, matches: List[Tuple[int, int, bool]] = None):
        """Apply all pending updates (or process new batch)."""
        if matches is not None:
            for match in matches:
                if len(match) == 2:
                    winner, loser = match
                    draw = False
                else:
                    winner, loser, draw = match
                self.add_match(winner, loser, draw)
        
        # Apply accumulated deltas
        self.ratings += self.pending_deltas
        self.match_counts += self.pending_counts
        
        # Reset pending
        self.pending_deltas = np.zeros(self.num_agents)
        self.pending_counts = np.zeros(self.num_agents)
    
    def select_pair(self) -> Tuple[int, int]:
        """Select pair for evaluation."""
        i = np.random.randint(self.num_agents)
        j = np.random.choice([x for x in range(self.num_agents) if x != i])
        return i, j
    
    def update_with_scores(self, i: int, j: int, score_i: float, score_j: float):
        """Update from pairwise scores (winner determined by higher score)."""
        if score_i > score_j:
            self.add_match(i, j)
        elif score_j > score_i:
            self.add_match(j, i)
        # Apply after every update for compatibility
        self.update_batch()
