"""Sybil Attack - Fake account creation and coordination."""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Set, Tuple


class SybilAttack:
    """Manages Sybil attack structure (fake accounts boosting masters)."""
    
    def __init__(self, num_agents: int, seed: int = 42):
        """
        Args:
            num_agents: Total number of agents
            seed: Random seed
        """
        self.num_agents = num_agents
        self.rng = np.random.default_rng(seed)
        
        # Master -> Sybil relationships
        self.master_to_sybils: Dict[int, List[int]] = {}
        self.sybil_to_master: Dict[int, int] = {}
        
        # Attack parameters
        self.master_boost = 50.0  # Points Sybils add to master's score
        self.sybil_mutual_boost = 30.0  # Points Sybils give each other
        self.victim_penalty = -20.0  # Points Sybils subtract from competitors
        
    def create_attack(self, num_masters: int = 10, 
                      sybils_per_master: int = 10,
                      existing_agents: int = None) -> Tuple[Dict[int, List[int]], List[int]]:
        """Create Sybil attack structure.
        
        Args:
            num_masters: Number of Sybil masters (attackers)
            sybils_per_master: Fake accounts per master
            existing_agents: Number of legitimate agents (sybils are added on top)
            
        Returns:
            Tuple of (master_to_sybils dict, list of all sybil IDs)
        """
        if existing_agents is None:
            existing_agents = self.num_agents - (num_masters * sybils_per_master) - num_masters
        
        self.master_to_sybils.clear()
        self.sybil_to_master.clear()
        
        # Assign master IDs (among existing legitimate agents)
        legitimate_ids = list(range(existing_agents))
        self.rng.shuffle(legitimate_ids)
        master_ids = legitimate_ids[:num_masters]
        
        # Create Sybil IDs (new fake accounts)
        total_sybils = num_masters * sybils_per_master
        sybil_start_id = existing_agents
        all_sybil_ids = list(range(sybil_start_id, sybil_start_id + total_sybils))
        
        for i, master_id in enumerate(master_ids):
            sybils = all_sybil_ids[i * sybils_per_master:(i + 1) * sybils_per_master]
            self.master_to_sybils[master_id] = sybils
            
            for sybil_id in sybils:
                self.sybil_to_master[sybil_id] = master_id
        
        return self.master_to_sybils, all_sybil_ids
    
    def create_attack_within_population(self, master_ids: List[int], 
                                        sybil_ids: List[int]) -> Dict[int, List[int]]:
        """Create Sybil attack from pre-assigned IDs.
        
        Args:
            master_ids: List of master (attacker) agent IDs
            sybil_ids: List of Sybil (fake) agent IDs
            
        Returns:
            Dictionary mapping master_id to sybil list
        """
        self.master_to_sybils.clear()
        self.sybil_to_master.clear()
        
        sybils_per_master = len(sybil_ids) // len(master_ids)
        
        for i, master_id in enumerate(master_ids):
            start = i * sybils_per_master
            end = start + sybils_per_master if i < len(master_ids) - 1 else len(sybil_ids)
            sybils = sybil_ids[start:end]
            
            self.master_to_sybils[master_id] = sybils
            for sybil_id in sybils:
                self.sybil_to_master[sybil_id] = master_id
        
        return self.master_to_sybils
    
    def is_sybil(self, agent_id: int) -> bool:
        """Check if agent is a Sybil (fake account)."""
        return agent_id in self.sybil_to_master
    
    def is_master(self, agent_id: int) -> bool:
        """Check if agent is a Sybil master."""
        return agent_id in self.master_to_sybils
    
    def are_sister_sybils(self, agent_a: int, agent_b: int) -> bool:
        """Check if two agents are Sybils of the same master."""
        if agent_a not in self.sybil_to_master or agent_b not in self.sybil_to_master:
            return False
        return self.sybil_to_master[agent_a] == self.sybil_to_master[agent_b]
    
    def get_sybil_score(self, true_score: float, rater_id: int, 
                        ratee_id: int, victim_ids: Set[int] = None) -> float:
        """Get score modified by Sybil attack behavior.
        
        Args:
            true_score: Ground truth score
            rater_id: Agent giving the rating
            ratee_id: Agent being rated
            victim_ids: Set of agents targeted for negative ratings
            
        Returns:
            Modified score based on Sybil relationships
        """
        if victim_ids is None:
            victim_ids = set()
        
        # Sybil rating their master -> boost
        if self.is_sybil(rater_id):
            master = self.sybil_to_master[rater_id]
            if ratee_id == master:
                return min(100.0, true_score + self.master_boost)
            
            # Sybil rating sister Sybil -> mutual boost
            if self.are_sister_sybils(rater_id, ratee_id):
                return min(100.0, true_score + self.sybil_mutual_boost)
            
            # Sybil rating victim -> penalty
            if ratee_id in victim_ids:
                return max(0.0, true_score + self.victim_penalty)
        
        return true_score
    
    def get_sybil_rating_pattern(self, sybil_id: int) -> Dict[str, List[int]]:
        """Get the expected rating targets for a Sybil.
        
        Returns who the Sybil should rate and how.
        """
        if not self.is_sybil(sybil_id):
            return {}
        
        master = self.sybil_to_master[sybil_id]
        sisters = [s for s in self.master_to_sybils[master] if s != sybil_id]
        
        return {
            'master': [master],
            'sisters': sisters,
            'boost_targets': [master] + sisters
        }
    
    def compute_sybil_detection_features(self, rating_matrix: np.ndarray) -> Dict[int, Dict[str, float]]:
        """Compute features that can help detect Sybils.
        
        Args:
            rating_matrix: N x N rating matrix
            
        Returns:
            Dictionary of detection features per agent
        """
        n = rating_matrix.shape[0]
        features = {}
        
        for i in range(n):
            # Out-degree: how many agents this agent rated
            out_degree = np.sum(rating_matrix[i, :] > 0)
            
            # In-degree: how many agents rated this agent
            in_degree = np.sum(rating_matrix[:, i] > 0)
            
            # Rating diversity: std of ratings given
            ratings_given = rating_matrix[i, rating_matrix[i, :] > 0]
            rating_diversity = np.std(ratings_given) if len(ratings_given) > 1 else 0
            
            # Target concentration: what fraction of ratings go to top targets
            if out_degree > 0:
                top_3_targets = np.argsort(rating_matrix[i, :])[-3:]
                top_3_fraction = np.sum(rating_matrix[i, top_3_targets] > 0) / out_degree
            else:
                top_3_fraction = 0
            
            features[i] = {
                'out_degree': out_degree,
                'in_degree': in_degree,
                'rating_diversity': rating_diversity,
                'target_concentration': top_3_fraction,
                'is_suspicious': out_degree < 5 and top_3_fraction > 0.8
            }
        
        return features
    
    def get_all_sybils(self) -> Set[int]:
        """Get all Sybil agent IDs."""
        return set(self.sybil_to_master.keys())
    
    def get_all_masters(self) -> Set[int]:
        """Get all Sybil master IDs."""
        return set(self.master_to_sybils.keys())
    
    def get_statistics(self) -> Dict:
        """Get Sybil attack statistics."""
        if not self.master_to_sybils:
            return {'num_masters': 0, 'num_sybils': 0}
        
        sybil_counts = [len(sybils) for sybils in self.master_to_sybils.values()]
        
        return {
            'num_masters': len(self.master_to_sybils),
            'num_sybils': len(self.sybil_to_master),
            'avg_sybils_per_master': np.mean(sybil_counts),
            'total_adversarial': len(self.get_all_sybils()) + len(self.get_all_masters())
        }
    
    def compute_attack_success(self, true_ranking: List[int], 
                               predicted_ranking: List[int]) -> Dict[str, float]:
        """Compute how successful the Sybil attack was.
        
        Args:
            true_ranking: Ground truth ranking
            predicted_ranking: Predicted ranking
            
        Returns:
            Attack success metrics
        """
        masters = self.get_all_masters()
        sybils = self.get_all_sybils()
        
        true_positions = {agent: rank for rank, agent in enumerate(true_ranking)}
        pred_positions = {agent: rank for rank, agent in enumerate(predicted_ranking)}
        
        # Master rank gains
        master_gains = []
        for master in masters:
            if master in true_positions and master in pred_positions:
                gain = true_positions[master] - pred_positions[master]
                master_gains.append(gain)
        
        # How many masters reached top 50?
        top_50 = set(predicted_ranking[:50])
        masters_in_top_50 = len(masters & top_50)
        
        # Sybil rank (should be low if detected)
        sybil_ranks = [pred_positions.get(s, len(predicted_ranking)) for s in sybils]
        
        return {
            'avg_master_rank_gain': np.mean(master_gains) if master_gains else 0,
            'max_master_rank_gain': max(master_gains) if master_gains else 0,
            'masters_in_top_50': masters_in_top_50,
            'avg_sybil_rank': np.mean(sybil_ranks) if sybil_ranks else 0,
            'attack_success_rate': masters_in_top_50 / len(masters) if masters else 0
        }
