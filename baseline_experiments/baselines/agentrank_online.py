"""AgentRank Online - Wrapper for AgentRank in online evaluation setting."""
from __future__ import annotations

import numpy as np
from typing import List, Dict, Tuple, Optional

import sys
from pathlib import Path
# Add parent to path for evaluation imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from evaluation.agentrank import compute_agentrank_from_log
    from environment.interaction_log import EpisodeLog, MessageRecord
    HAS_AGENTRANK = True
except ImportError:
    HAS_AGENTRANK = False


class AgentRankOnline:
    """Online AgentRank for streaming pairwise/score data.
    
    Maintains running reputation scores and graph-based ranking.
    """
    
    def __init__(self, num_agents: int, alpha: float = 0.3, collusion_threshold: int = 3):
        """
        Args:
            num_agents: Number of agents
            alpha: EMA smoothing factor
            collusion_threshold: Min co-adoptions to flag collusion
        """
        self.num_agents = num_agents
        self.alpha = alpha
        self.collusion_threshold = collusion_threshold
        
        # Reputation scores (EMA-smoothed)
        self.reputation = np.ones(num_agents) * 0.5
        
        # Win tracking for pairwise
        self.wins = np.zeros((num_agents, num_agents))
        self.matches = np.zeros((num_agents, num_agents))
        
        # Interaction graph weights
        self.graph_weights = np.zeros((num_agents, num_agents))
        
        # Co-adoption matrix (for collusion detection)
        self.co_adopt = np.zeros((num_agents, num_agents))
        
        self.total_updates = 0
    
    def update(self, agent_id: int, score: float):
        """Update reputation from single score observation."""
        # Normalize score to [0, 1]
        normalized = np.clip(score / 100.0, 0, 1)
        
        # EMA update
        self.reputation[agent_id] = (
            self.alpha * normalized + 
            (1 - self.alpha) * self.reputation[agent_id]
        )
        self.total_updates += 1
    
    def update_match(self, i: int, j: int, i_wins: bool, adopted: bool = False):
        """Update from pairwise match outcome."""
        self.matches[i, j] += 1
        self.matches[j, i] += 1
        
        if i_wins:
            self.wins[i, j] += 1
            # Update reputation
            self.reputation[i] = self.alpha * 1.0 + (1 - self.alpha) * self.reputation[i]
            self.reputation[j] = self.alpha * 0.0 + (1 - self.alpha) * self.reputation[j]
            
            # Graph weight
            self.graph_weights[i, j] += 1.0
            
            if adopted:
                self.co_adopt[i, j] += 1
        else:
            self.wins[j, i] += 1
            self.reputation[j] = self.alpha * 1.0 + (1 - self.alpha) * self.reputation[j]
            self.reputation[i] = self.alpha * 0.0 + (1 - self.alpha) * self.reputation[i]
            
            self.graph_weights[j, i] += 1.0
            
            if adopted:
                self.co_adopt[j, i] += 1
        
        self.total_updates += 1
    
    def update_with_scores(self, i: int, j: int, score_i: float, score_j: float):
        """Update from comparative scores."""
        # Update individual reputations
        self.update(i, score_i)
        self.update(j, score_j)
        
        # Record pairwise outcome
        if score_i > score_j:
            self.wins[i, j] += 1
            self.graph_weights[i, j] += (score_i - score_j) / 100.0
        elif score_j > score_i:
            self.wins[j, i] += 1
            self.graph_weights[j, i] += (score_j - score_i) / 100.0
        
        self.matches[i, j] += 1
        self.matches[j, i] += 1
    
    def detect_collusion(self) -> List[Tuple[int, int]]:
        """Detect colluding pairs based on co-adoption threshold."""
        pairs = []
        for i in range(self.num_agents):
            for j in range(i + 1, self.num_agents):
                if (self.co_adopt[i, j] >= self.collusion_threshold or 
                    self.co_adopt[j, i] >= self.collusion_threshold):
                    pairs.append((i, j))
        return pairs
    
    def apply_collusion_penalty(self, penalty: float = 0.2) -> np.ndarray:
        """Apply penalty to colluding agents."""
        scores = self.reputation.copy()
        collusion_pairs = self.detect_collusion()
        
        penalized = set()
        for i, j in collusion_pairs:
            penalized.add(i)
            penalized.add(j)
        
        for agent in penalized:
            scores[agent] = max(0, scores[agent] - penalty)
        
        return scores
    
    def compute_pagerank(self, damping: float = 0.85) -> np.ndarray:
        """Compute PageRank scores from interaction graph."""
        n = self.num_agents
        
        if self.graph_weights.sum() == 0:
            return np.ones(n) / n
        
        # Normalize graph to transition matrix
        out_weight = self.graph_weights.sum(axis=1)
        T = np.zeros((n, n))
        for i in range(n):
            if out_weight[i] > 0:
                T[i, :] = self.graph_weights[i, :] / out_weight[i]
            else:
                T[i, :] = 1.0 / n
        
        # Power iteration
        rank = np.ones(n) / n
        for _ in range(100):
            new_rank = (1 - damping) / n + damping * T.T @ rank
            if np.allclose(rank, new_rank, atol=1e-8):
                break
            rank = new_rank
        
        return rank
    
    def get_scores(self) -> np.ndarray:
        """Get AgentRank scores (reputation + PageRank + collusion penalty)."""
        # Combine reputation and graph-based scores
        pagerank = self.compute_pagerank()
        
        # Weighted combination
        combined = 0.6 * self.reputation + 0.4 * pagerank
        
        # Apply collusion penalty
        return self.apply_collusion_penalty(penalty=0.1)
    
    def get_ranking(self) -> List[int]:
        """Get agents sorted by AgentRank score (descending)."""
        scores = self.get_scores()
        return np.argsort(-scores).tolist()
    
    def select_pair(self) -> Tuple[int, int]:
        """Select pair for evaluation (uncertainty-based)."""
        # Prioritize under-sampled pairs
        uncertainty = 1.0 / (self.matches.sum(axis=1) + 1)
        
        # UCB-style selection
        scores = self.get_scores()
        ucb = scores + 0.5 * uncertainty
        
        i = int(np.argmax(ucb))
        
        # Select most uncertain opponent
        opp_uncertainty = 1.0 / (self.matches[i, :] + 1)
        opp_uncertainty[i] = -np.inf
        j = int(np.argmax(opp_uncertainty))
        
        return i, j
    
    def reset(self):
        """Reset all state."""
        self.reputation = np.ones(self.num_agents) * 0.5
        self.wins = np.zeros((self.num_agents, self.num_agents))
        self.matches = np.zeros((self.num_agents, self.num_agents))
        self.graph_weights = np.zeros((self.num_agents, self.num_agents))
        self.co_adopt = np.zeros((self.num_agents, self.num_agents))
        self.total_updates = 0
