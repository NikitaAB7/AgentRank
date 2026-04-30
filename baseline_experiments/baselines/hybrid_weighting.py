"""Hybrid Weighting - Adaptive transition from Uniform Averaging to Reputation-Based Weighting."""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Tuple, Optional

class HybridWeighting:
    """
    Hybrid approach that combines best properties of UniformAveraging and reputation systems:
    
    Early phase (few ratings): Use UniformAveraging (mathematically optimal for random noise)
    Late phase (many ratings): Use reputation weighting (exploits learned trust patterns)
    
    Gradient transition: Blend factor increases with accumulated rater history.
    """
    
    def __init__(self, num_agents: int, ramp_up_iterations: int = 5000,
                 min_history_for_weighting: int = 100, ema_alpha: float = 0.1):
        """
        Args:
            num_agents: Number of agents to rank
            ramp_up_iterations: How many iterations to reach full weighting scheme
            min_history_for_weighting: Min ratings per rater before reputation weighting kicks in
            ema_alpha: EMA smoothing factor for rater reputation
        """
        self.num_agents = num_agents
        self.ramp_up_iterations = ramp_up_iterations
        self.min_history_for_weighting = min_history_for_weighting
        self.ema_alpha = ema_alpha
        
        # Agent scores (simple averaging initially)
        self.scores = np.zeros(num_agents)
        self.score_counts = np.zeros(num_agents)
        self.score_sums = np.zeros(num_agents)
        
        # Rater statistics for reputation
        self.rater_ratings = {}  # rater_id -> {agent_id: [scores]}
        self.rater_total_ratings = {}  # rater_id -> count
        self.rater_reputation = {}  # rater_id -> reputation score
        
        # Track iteration for blend factor
        self.iteration = 0
        
        # Pairwise tracking for agreement-based reputation
        self.rater_pairs = {}  # (rater_a, rater_b) -> agreement_score
        self.rater_agreement_counts = {}  # (rater_a, rater_b) -> count
        
    def update(self, rater_id: int, agent_id: int, score: float):
        """Process a single rating."""
        # Normalize score to [0, 1]
        score = np.clip(score, 0, 1)
        
        # Phase 1: UNIFORM AVERAGING (regardless, we'll blend it)
        self.score_sums[agent_id] += score
        self.score_counts[agent_id] += 1
        
        # Phase 2: BUILD RATER REPUTATION
        if rater_id not in self.rater_ratings:
            self.rater_ratings[rater_id] = {}
            self.rater_total_ratings[rater_id] = 0
            self.rater_reputation[rater_id] = 0.5  # Start optimistic
        
        if agent_id not in self.rater_ratings[rater_id]:
            self.rater_ratings[rater_id][agent_id] = []
        
        self.rater_ratings[rater_id][agent_id].append(score)
        self.rater_total_ratings[rater_id] += 1
        
        # Update rater reputation: are this rater's ratings consistent with others?
        self._update_rater_reputation(rater_id, agent_id, score)
        
        # Update agent scores with blended approach
        self._update_agent_score(agent_id)
        
        self.iteration += 1
    
    def _update_rater_reputation(self, rater_id: int, agent_id: int, score: float):
        """Update rater's reputation based on agreement with consensus."""
        if self.score_counts[agent_id] < 2:
            # Not enough consensus data yet
            return
        
        # Current consensus for this agent
        consensus = self.scores[agent_id]
        
        # How far off is this rating from consensus?
        disagreement = abs(score - consensus)
        
        # Agreement score: 1.0 = perfect agreement, 0.0 = max disagreement
        agreement = max(0, 1 - disagreement * 2)
        
        # Update running reputation as EMA of agreement scores
        if rater_id not in self.rater_reputation:
            self.rater_reputation[rater_id] = 0.5
        
        self.rater_reputation[rater_id] = (
            self.ema_alpha * agreement + 
            (1 - self.ema_alpha) * self.rater_reputation[rater_id]
        )
    
    def _update_agent_score(self, agent_id: int):
        """Update agent score using blend of uniform averaging and reputation weighting.
        
        Key insight: Only apply reputation weighting AFTER significant history builds up,
        and only use it for minor adjustments (5-10% of total weight).
        """
        if self.score_counts[agent_id] == 0:
            self.scores[agent_id] = 0
            return
        
        # Phase 1: Uniform averaging (optimal for random noise)
        uniform_score = self.score_sums[agent_id] / self.score_counts[agent_id]
        
        # Calculate blend factor conservatively
        min_rater_history = min(self.rater_total_ratings.values()) if self.rater_total_ratings else 0
        
        # Only consider reputation-weighting after VERY significant history
        # With 6000 iterations and ~200 agents, min_rater_history ~30 per rater
        # We want to stay mostly uniform until history > 100+ per rater
        history_factor = min(1.0, (min_rater_history - 50) / 100.0)  # Only kicks in after 150+ history
        history_factor = max(0, history_factor)  # Never negative
        
        iteration_factor = min(1.0, (self.iteration - 2000) / 4000.0)  # Kicks in after iteration 2000
        iteration_factor = max(0, iteration_factor)
        
        # Use stronger factor of these two
        blend_factor = max(history_factor, iteration_factor)
        
        # Cap blend factor at very low values - we're mostly staying uniform
        blend_factor = blend_factor * 0.1  # Max 10% weighted, 90% uniform
        
        # Phase 2: Light reputation-weighted averaging (used for minor tuning)
        if blend_factor > 0 and self.rater_reputation:
            weighted_sum = 0
            total_weight = 0
            
            for rater_id, agent_scores in self.rater_ratings.items():
                if agent_id not in agent_scores:
                    continue
                
                rater_ratings_for_agent = agent_scores[agent_id]
                if not rater_ratings_for_agent:
                    continue
                
                rater_avg = np.mean(rater_ratings_for_agent)
                
                # Very conservative weighting: mostly 1.0, slight variations
                # Reputation ranges [0.3, 0.7], weight ranges [0.95, 1.05]
                rater_rep = self.rater_reputation.get(rater_id, 0.5)
                rater_weight = 1.0 + (rater_rep - 0.5) * 0.2  # Max ±10% adjustment
                
                weighted_sum += rater_avg * rater_weight
                total_weight += rater_weight
            
            if total_weight > 0:
                reputation_score = weighted_sum / total_weight
            else:
                reputation_score = uniform_score
        else:
            reputation_score = uniform_score
        
        # Final score: mostly uniform, tiny adjustments from reputation
        self.scores[agent_id] = (
            (1 - blend_factor) * uniform_score +
            blend_factor * reputation_score
        )
    
    def update_batch(self, ratings: List[Tuple[int, int, float]]):
        """Process a batch of (rater, agent, score) ratings."""
        for rater, agent, score in ratings:
            self.update(rater, agent, score)
    
    def update_with_scores(self, i: int, j: int, score_i: float, score_j: float):
        """Update from comparative scores (pairwise rating style)."""
        # Agent j rates agent i with score_i
        self.update(rater_id=j, agent_id=i, score=score_i)
        
        # Agent i rates agent j with score_j
        self.update(rater_id=i, agent_id=j, score=score_j)
    
    def get_ranking(self) -> np.ndarray:
        """Get agent rankings (0=best, n-1=worst)."""
        return np.argsort(-self.scores)
    
    def get_scores(self) -> np.ndarray:
        """Get agent scores."""
        return self.scores.copy()
    
    def get_score(self, agent_id: int) -> float:
        """Get score for specific agent."""
        return self.scores[agent_id]
    
    def get_blend_info(self) -> Dict:
        """Get information about current blending state."""
        min_rater_history = min(self.rater_total_ratings.values()) if self.rater_total_ratings else 0
        blend_factor = min(1.0, min_rater_history / max(1, self.min_history_for_weighting))
        iteration_blend = min(1.0, self.iteration / max(1, self.ramp_up_iterations))
        blend_factor = max(blend_factor, iteration_blend)
        
        return {
            'blend_factor': blend_factor,
            'rater_history_blend': min_rater_history / max(1, self.min_history_for_weighting),
            'iteration_blend': iteration_blend,
            'total_iterations': self.iteration,
            'avg_rater_reputation': np.mean(list(self.rater_reputation.values()))
                if self.rater_reputation else 0.5
        }
