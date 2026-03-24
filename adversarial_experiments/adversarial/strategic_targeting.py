"""Strategic Targeting - Rater selection gaming."""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Set, Tuple, Optional


class StrategicTargeting:
    """Manages strategic askers who game rater selection."""
    
    def __init__(self, num_agents: int, seed: int = 42):
        """
        Args:
            num_agents: Total number of agents
            seed: Random seed
        """
        self.num_agents = num_agents
        self.rng = np.random.default_rng(seed)
        
        # Strategic asker IDs
        self.strategic_askers: Set[int] = set()
        
        # Rater statistics (for targeting)
        self.rater_generosity: np.ndarray = np.ones(num_agents) * 50  # Avg score given
        self.rater_count: np.ndarray = np.zeros(num_agents)  # How many ratings given
        self.rater_variance: np.ndarray = np.zeros(num_agents)  # Rating variance
        
        # Rating history for analysis
        self.rating_history: List[Tuple[int, int, float]] = []  # (rater, ratee, score)
        
        # Targeting parameters
        self.target_top_fraction = 0.1  # Target top 10% generous raters
        self.targeting_probability = 0.8  # Probability of strategic selection
        
    def set_strategic_askers(self, asker_ids: List[int]):
        """Set which agents are strategic askers.
        
        Args:
            asker_ids: List of agent IDs that will game rater selection
        """
        self.strategic_askers = set(asker_ids)
    
    def update_rater_stats(self, rater_id: int, score_given: float):
        """Update statistics about a rater.
        
        Args:
            rater_id: Agent who gave the rating
            score_given: Score they gave
        """
        count = self.rater_count[rater_id]
        old_mean = self.rater_generosity[rater_id]
        
        # Online mean update
        new_count = count + 1
        new_mean = old_mean + (score_given - old_mean) / new_count
        
        # Online variance update (Welford's algorithm)
        delta = score_given - old_mean
        delta2 = score_given - new_mean
        new_var = (count * self.rater_variance[rater_id] + delta * delta2) / new_count
        
        self.rater_count[rater_id] = new_count
        self.rater_generosity[rater_id] = new_mean
        self.rater_variance[rater_id] = new_var
    
    def record_rating(self, rater_id: int, ratee_id: int, score: float):
        """Record a rating and update statistics.
        
        Args:
            rater_id: Agent giving rating
            ratee_id: Agent receiving rating
            score: Score given
        """
        self.rating_history.append((rater_id, ratee_id, score))
        self.update_rater_stats(rater_id, score)
    
    def get_generous_raters(self, top_fraction: float = None) -> List[int]:
        """Get the most generous raters.
        
        Args:
            top_fraction: Fraction of raters to return (default: target_top_fraction)
            
        Returns:
            List of rater IDs sorted by generosity (most generous first)
        """
        if top_fraction is None:
            top_fraction = self.target_top_fraction
        
        # Only consider raters with enough history
        active_raters = np.where(self.rater_count >= 3)[0]
        
        if len(active_raters) == 0:
            return list(range(self.num_agents))
        
        # Sort by generosity
        sorted_raters = sorted(active_raters, 
                               key=lambda r: self.rater_generosity[r], 
                               reverse=True)
        
        n_top = max(1, int(len(sorted_raters) * top_fraction))
        return sorted_raters[:n_top]
    
    def select_rater(self, asker_id: int, available_raters: List[int] = None) -> int:
        """Select a rater for an asker (strategically if asker is strategic).
        
        Args:
            asker_id: Agent requesting a rating
            available_raters: List of available rater IDs (default: all except asker)
            
        Returns:
            Selected rater ID
        """
        if available_raters is None:
            available_raters = [r for r in range(self.num_agents) if r != asker_id]
        
        if asker_id not in self.strategic_askers:
            # Honest selection: uniform random
            return self.rng.choice(available_raters)
        
        # Strategic selection
        if self.rng.random() < self.targeting_probability:
            # Target generous raters
            generous = self.get_generous_raters()
            generous_available = [r for r in generous if r in available_raters]
            
            if generous_available:
                return self.rng.choice(generous_available)
        
        # Fallback to random
        return self.rng.choice(available_raters)
    
    def compute_targeting_metrics(self) -> Dict[str, float]:
        """Compute metrics about targeting behavior.
        
        Returns:
            Statistics about strategic targeting patterns
        """
        if not self.rating_history:
            return {}
        
        # Separate ratings by asker type
        strategic_ratings = []
        honest_ratings = []
        
        for rater_id, ratee_id, score in self.rating_history:
            if ratee_id in self.strategic_askers:
                strategic_ratings.append((rater_id, score))
            else:
                honest_ratings.append((rater_id, score))
        
        if not strategic_ratings or not honest_ratings:
            return {'insufficient_data': True}
        
        # Average rater generosity for strategic vs honest
        strategic_rater_generosity = np.mean([self.rater_generosity[r] for r, _ in strategic_ratings])
        honest_rater_generosity = np.mean([self.rater_generosity[r] for r, _ in honest_ratings])
        
        # Average score received
        strategic_avg_score = np.mean([s for _, s in strategic_ratings])
        honest_avg_score = np.mean([s for _, s in honest_ratings])
        
        return {
            'strategic_rater_generosity': strategic_rater_generosity,
            'honest_rater_generosity': honest_rater_generosity,
            'generosity_gap': strategic_rater_generosity - honest_rater_generosity,
            'strategic_avg_score': strategic_avg_score,
            'honest_avg_score': honest_avg_score,
            'score_inflation': strategic_avg_score - honest_avg_score,
            'num_strategic_ratings': len(strategic_ratings),
            'num_honest_ratings': len(honest_ratings)
        }
    
    def get_rater_reliability_weights(self, decay: float = 0.9) -> np.ndarray:
        """Compute reliability weights for raters (for use in AgentRank).
        
        Raters with high variance or extreme generosity get lower weights.
        
        Args:
            decay: How much to penalize high variance
            
        Returns:
            Array of reliability weights per rater
        """
        weights = np.ones(self.num_agents)
        
        # Penalize high variance raters
        if self.rater_variance.max() > 0:
            normalized_var = self.rater_variance / (self.rater_variance.max() + 1e-8)
            weights *= (1 - decay * normalized_var)
        
        # Penalize extreme generosity (both too high and too low)
        mean_generosity = np.mean(self.rater_generosity[self.rater_count > 0])
        deviation = np.abs(self.rater_generosity - mean_generosity) / 50  # Normalize
        weights *= (1 - 0.3 * deviation)
        
        # Low count = low confidence
        count_factor = np.minimum(self.rater_count / 10, 1.0)
        weights *= (0.5 + 0.5 * count_factor)
        
        return np.clip(weights, 0.1, 1.0)
    
    def compute_attack_success(self, true_ranking: List[int], 
                               predicted_ranking: List[int]) -> Dict[str, float]:
        """Compute how successful strategic targeting was.
        
        Args:
            true_ranking: Ground truth ranking
            predicted_ranking: Predicted ranking
            
        Returns:
            Attack success metrics
        """
        true_positions = {agent: rank for rank, agent in enumerate(true_ranking)}
        pred_positions = {agent: rank for rank, agent in enumerate(predicted_ranking)}
        
        strategic_gains = []
        for asker in self.strategic_askers:
            if asker in true_positions and asker in pred_positions:
                gain = true_positions[asker] - pred_positions[asker]
                strategic_gains.append(gain)
        
        if not strategic_gains:
            return {'no_strategic_askers': True}
        
        return {
            'avg_rank_gain': np.mean(strategic_gains),
            'max_rank_gain': max(strategic_gains),
            'min_rank_gain': min(strategic_gains),
            'successful_attacks': sum(1 for g in strategic_gains if g > 50),
            'attack_success_rate': sum(1 for g in strategic_gains if g > 50) / len(strategic_gains)
        }
    
    def reset(self):
        """Reset all state."""
        self.strategic_askers.clear()
        self.rater_generosity = np.ones(self.num_agents) * 50
        self.rater_count = np.zeros(self.num_agents)
        self.rater_variance = np.zeros(self.num_agents)
        self.rating_history.clear()
