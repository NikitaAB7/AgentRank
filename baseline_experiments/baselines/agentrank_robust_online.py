"""AgentRankRobust Online - Enhanced AgentRank with heterogeneous noise detection."""
from __future__ import annotations

import sys
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# Add parent paths
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.agentrank_robust import AgentRankRobust


class AgentRankRobustOnline:
    """Online version of AgentRankRobust for streaming adversarial scenarios.
    
    Incorporates:
    - Heterogeneous noise detection (distinguish random from adversarial)
    - Sparse endorsement graph for PageRank
    - Collusion ring detection
    - Sybil resistance
    """
    
    def __init__(self, num_agents: int, alpha: float = 0.1,
                 endorsement_threshold: float = 0.65,
                 collusion_cycle_threshold: int = 2,
                 sybil_min_history: int = 15):
        """
        Args:
            num_agents: Number of agents to rank
            alpha: EMA smoothing factor
            endorsement_threshold: Agreement threshold for PageRank endorsement
            collusion_cycle_threshold: Min cycles to flag collusion
            sybil_min_history: Min ratings for Sybil trust
        """
        self.num_agents = num_agents
        self.alpha = alpha
        
        # Initialize robust ranking engine
        self.robust_ranker = AgentRankRobust(
            n_agents=num_agents,
            n_raters=num_agents,
            endorsement_threshold=endorsement_threshold,
            collusion_cycle_threshold=collusion_cycle_threshold,
            sybil_min_history=sybil_min_history,
            ema_alpha=alpha,
            seed_rater_fraction=0.05
        )
        
        # Basic reputation for compatibility with other baseline interfaces
        self.reputation = np.ones(num_agents) * 0.5
        
        self.total_updates = 0
    
    def update(self, agent_id: int, score: float):
        """Update reputation from single score observation."""
        # This is called when we have a direct score for an agent
        # In adversarial settings, we typically use rater-based feedback
        normalized = np.clip(score / 100.0, 0, 1)
        self.reputation[agent_id] = (
            self.alpha * normalized + 
            (1 - self.alpha) * self.reputation[agent_id]
        )
        self.total_updates += 1
    
    def update_with_scores(self, i: int, j: int, score_i: float, score_j: float):
        """Update from comparative scores.
        
        Args:
            i: Agent i ID
            j: Agent j ID
            score_i: Score given to agent i (from agent j as rater)
            score_j: Score given to agent j (from agent i as rater)
        """
        # Normalize scores
        norm_i = np.clip(score_i, 0, 1)
        norm_j = np.clip(score_j, 0, 1)
        
        # Agent j rates agent i
        self.robust_ranker.update(rater=j, agent=i, score=norm_i)
        
        # Agent i rates agent j
        self.robust_ranker.update(rater=i, agent=j, score=norm_j)
        
        # Update basic reputation (for compatibility)
        self.reputation[i] = self.alpha * norm_i + (1 - self.alpha) * self.reputation[i]
        self.reputation[j] = self.alpha * norm_j + (1 - self.alpha) * self.reputation[j]
        
        self.total_updates += 1
    
    def update_agent_score(self, rater_id: int, agent_id: int, score: float):
        """Update from explicit rater-agent score pair.
        
        This is the primary interface for adversarial experiments.
        """
        normalized = np.clip(score, 0, 1)
        self.robust_ranker.update(rater=rater_id, agent=agent_id, score=normalized)
        self.total_updates += 1
    
    def get_ranking(self) -> np.ndarray:
        """Get agent rankings (0 = best, n-1 = worst)."""
        return self.robust_ranker.get_rankings()
    
    def get_scores(self) -> np.ndarray:
        """Get agent scores."""
        return self.robust_ranker.get_scores()
    
    def get_score(self, agent_id: int) -> float:
        """Get score for a specific agent."""
        return self.robust_ranker.get_score(agent_id)
    
    def get_defense_stats(self) -> Dict:
        """Get statistics about defense mechanisms."""
        return self.robust_ranker.get_defense_stats()
    
    def get_detailed_info(self) -> Dict:
        """Get detailed information about the ranking state."""
        return {
            'scores': self.robust_ranker.get_scores(),
            'rankings': self.robust_ranker.get_rankings(),
            'defense_stats': self.robust_ranker.get_defense_stats(),
            'sybil_trust_levels': self.robust_ranker.sybil_resistance.trust_levels.copy(),
            'noise_confidence': self.robust_ranker.noise_detector.noise_confidence.copy(),
            'total_updates': self.total_updates
        }
