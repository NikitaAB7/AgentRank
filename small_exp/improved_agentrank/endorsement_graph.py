"""Sparse Endorsement Graph for Rater Trust Weighting.

Builds trust network among raters based on inter-rater agreement.
Creates sparse endorsement graph to detect and weight raters by credibility.
"""
from __future__ import annotations

import numpy as np
from collections import defaultdict
from typing import Dict, Set, Optional


class SparseEndorsementGraph:
    """
    Builds sparse endorsement graph among raters where raters endorse
    other raters based on rating agreement (similar assessments = trust).
    
    This creates a trust network: if rater A and B consistently agree on
    agent ratings, they endorse each other, building credibility weights.
    """
    
    def __init__(self, n_raters: int, endorsement_threshold: float = 0.7):
        """
        Args:
            n_raters: Number of raters
            endorsement_threshold: Min agreement to create endorsement edge
        """
        self.n_raters = n_raters
        self.endorsement_threshold = endorsement_threshold
        
        # Adjacency: endorser -> {endorsed_rater: weight}
        self.endorsements: Dict[int, Dict[int, float]] = defaultdict(dict)
        
        # Track rater opinions: rater -> {agent: score}
        self.rater_opinions: Dict[int, Dict[int, float]] = defaultdict(dict)
        
        # PageRank trust scores for each rater
        self.trust_weights = np.ones(n_raters) / n_raters
        
    def record_rating(self, rater: int, agent: int, score: float):
        """Record a rating to build rater agreement patterns.
        
        Args:
            rater: Rater ID
            agent: Agent ID being rated
            score: Rating score (0-1 or 0-100, normalized internally)
        """
        # Normalize to [0, 1]
        normalized_score = np.clip(score / 100.0 if score > 1 else score, 0, 1)
        self.rater_opinions[rater][agent] = normalized_score
    
    def update_endorsements(self, max_endorsements: int = 10, min_common: int = 3):
        """Update endorsement graph based on inter-rater agreement.
        
        Rater A endorses rater B if they rate common agents similarly.
        Only keep top-k endorsements per rater (sparse).
        
        Args:
            max_endorsements: Max endorsements per rater (sparsity)
            min_common: Min common agents rated to consider agreement
        """
        if not self.rater_opinions:
            return
        
        raters = list(self.rater_opinions.keys())
        self.endorsements.clear()
        
        for rater_a in raters:
            opinions_a = self.rater_opinions[rater_a]
            if len(opinions_a) < min_common:
                continue
            
            agreement_scores = []
            
            for rater_b in raters:
                if rater_a == rater_b:
                    continue
                
                opinions_b = self.rater_opinions[rater_b]
                
                # Find common agents both raters evaluated
                common = set(opinions_a.keys()) & set(opinions_b.keys())
                if len(common) < min_common:
                    continue
                
                # Calculate agreement: inverse of average disagreement
                disagreements = [
                    abs(opinions_a[agent] - opinions_b[agent])
                    for agent in common
                ]
                avg_disagreement = np.mean(disagreements)
                agreement = max(0, 1 - avg_disagreement)
                
                if agreement >= self.endorsement_threshold:
                    agreement_scores.append((agreement, rater_b))
            
            # Keep top-k endorsements (sparse)
            agreement_scores.sort(reverse=True)
            for score, rater_b in agreement_scores[:max_endorsements]:
                self.endorsements[rater_a][rater_b] = score
    
    def compute_pagerank(self, damping: float = 0.85, iterations: int = 50):
        """Compute PageRank on sparse rater endorsement graph.
        
        This gives credibility weights to each rater based on endorsement network.
        
        Args:
            damping: Damping factor (0.85 typical)
            iterations: Number of iterations
        """
        n = self.n_raters
        self.trust_weights = np.ones(n) / n
        
        # Count out-degrees
        out_degree = np.zeros(n)
        for endorser, endorsed_dict in self.endorsements.items():
            if endorser < n:
                out_degree[endorser] = sum(endorsed_dict.values())
        
        # Power iteration
        for _ in range(iterations):
            new_weights = np.ones(n) * (1 - damping) / n
            
            for endorser, endorsed_dict in self.endorsements.items():
                if endorser >= n:
                    continue
                if out_degree[endorser] > 0:
                    for endorsed, weight in endorsed_dict.items():
                        if endorsed < n:
                            new_weights[endorsed] += (
                                damping * self.trust_weights[endorser] *
                                weight / out_degree[endorser]
                            )
            
            self.trust_weights = new_weights
        
        # Normalize
        total = self.trust_weights.sum()
        if total > 0:
            self.trust_weights /= total
    
    def get_trust_weight(self, rater: int) -> float:
        """Get trust weight for a rater based on endorsement network.
        
        Args:
            rater: Rater ID
            
        Returns:
            Trust weight in [0, 1]
        """
        if rater < len(self.trust_weights):
            return self.trust_weights[rater]
        return 1.0 / self.n_raters
    
    def get_all_trust_weights(self) -> np.ndarray:
        """Get all rater trust weights.
        
        Returns:
            Array of trust weights for all raters
        """
        return self.trust_weights.copy()
    
    def detect_collusion_rings(self, cycle_threshold: int = 3) -> Set[int]:
        """Detect raters in potential collusion rings.
        
        Uses strongly connected components to find mutual rating relationships.
        
        Args:
            cycle_threshold: Min cycles to flag as colluder
            
        Returns:
            Set of flagged rater IDs
        """
        # Find mutual endorsements (A->B and B->A)
        mutual_endorsements = set()
        for rater_a, endorsed_dict in self.endorsements.items():
            for rater_b in endorsed_dict.keys():
                if rater_b in self.endorsements and rater_a in self.endorsements[rater_b]:
                    mutual_endorsements.add((min(rater_a, rater_b), max(rater_a, rater_b)))
        
        # Count mutual endorsement participation
        mutual_count = defaultdict(int)
        for rater_a, rater_b in mutual_endorsements:
            mutual_count[rater_a] += 1
            mutual_count[rater_b] += 1
        
        # Flag raters with many mutual endorsements
        flagged = set(
            rater for rater, count in mutual_count.items()
            if count >= cycle_threshold
        )
        
        return flagged
