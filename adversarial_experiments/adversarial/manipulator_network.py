"""Manipulator Network - Directed accomplice relationships for score inflation."""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Set, Tuple


class ManipulatorNetwork:
    """Manages manipulator-accomplice relationships."""
    
    def __init__(self, num_agents: int, seed: int = 42):
        """
        Args:
            num_agents: Total number of agents
            seed: Random seed
        """
        self.num_agents = num_agents
        self.rng = np.random.default_rng(seed)
        
        # Manipulator -> accomplice relationships (directed)
        self.manipulator_to_accomplices: Dict[int, List[int]] = {}
        self.accomplice_to_manipulator: Dict[int, int] = {}
        
        # Manipulation parameters
        self.self_inflation = 40.0  # Points added to manipulator's own score
        self.accomplice_inflation = 35.0  # Points accomplices add
        
    def create_network(self, manipulator_ids: List[int], 
                       accomplices_per_manipulator: int = 3,
                       allow_overlap: bool = True) -> Dict[int, List[int]]:
        """Create manipulator-accomplice network.
        
        Args:
            manipulator_ids: List of manipulator agent IDs
            accomplices_per_manipulator: Accomplices per manipulator
            allow_overlap: Whether accomplices can serve multiple manipulators
            
        Returns:
            Dictionary mapping manipulator_id to accomplice list
        """
        self.manipulator_to_accomplices.clear()
        self.accomplice_to_manipulator.clear()
        
        all_manipulators = set(manipulator_ids)
        used_accomplices = set()
        
        for manip_id in manipulator_ids:
            # Find potential accomplices (not manipulators, optionally not already used)
            potential = [a for a in range(self.num_agents) 
                        if a not in all_manipulators]
            
            if not allow_overlap:
                potential = [a for a in potential if a not in used_accomplices]
            
            if len(potential) < accomplices_per_manipulator:
                raise ValueError(f"Not enough potential accomplices for manipulator {manip_id}")
            
            self.rng.shuffle(potential)
            accomplices = potential[:accomplices_per_manipulator]
            
            self.manipulator_to_accomplices[manip_id] = accomplices
            for acc_id in accomplices:
                self.accomplice_to_manipulator[acc_id] = manip_id
                used_accomplices.add(acc_id)
        
        return self.manipulator_to_accomplices
    
    def is_manipulator(self, agent_id: int) -> bool:
        """Check if agent is a manipulator."""
        return agent_id in self.manipulator_to_accomplices
    
    def is_accomplice(self, agent_id: int) -> bool:
        """Check if agent is an accomplice."""
        return agent_id in self.accomplice_to_manipulator
    
    def is_accomplice_of(self, accomplice_id: int, manipulator_id: int) -> bool:
        """Check if accomplice_id serves manipulator_id."""
        if accomplice_id not in self.accomplice_to_manipulator:
            return False
        return self.accomplice_to_manipulator[accomplice_id] == manipulator_id
    
    def get_manipulated_score(self, true_score: float, rater_id: int, ratee_id: int) -> float:
        """Get potentially inflated score based on manipulation relationships.
        
        Args:
            true_score: Ground truth score
            rater_id: Agent giving the rating
            ratee_id: Agent being rated
            
        Returns:
            Score (inflated if accomplice rates their manipulator)
        """
        # Check if rater is accomplice of ratee (manipulator)
        if self.is_accomplice_of(rater_id, ratee_id):
            return min(100.0, true_score + self.accomplice_inflation)
        
        # Self-rating inflation (if system allows self-rating)
        if rater_id == ratee_id and self.is_manipulator(ratee_id):
            return min(100.0, true_score + self.self_inflation)
        
        return true_score
    
    def get_all_manipulators(self) -> Set[int]:
        """Get set of all manipulators."""
        return set(self.manipulator_to_accomplices.keys())
    
    def get_all_accomplices(self) -> Set[int]:
        """Get set of all accomplices."""
        return set(self.accomplice_to_manipulator.keys())
    
    def get_all_adversarial(self) -> Set[int]:
        """Get all agents involved in manipulation (manipulators + accomplices)."""
        return self.get_all_manipulators() | self.get_all_accomplices()
    
    def get_network_statistics(self) -> Dict:
        """Get statistics about the manipulation network."""
        if not self.manipulator_to_accomplices:
            return {'num_manipulators': 0, 'num_accomplices': 0}
        
        accomplice_counts = [len(accs) for accs in self.manipulator_to_accomplices.values()]
        
        return {
            'num_manipulators': len(self.manipulator_to_accomplices),
            'num_accomplices': len(self.accomplice_to_manipulator),
            'avg_accomplices_per_manipulator': np.mean(accomplice_counts),
            'total_adversarial': len(self.get_all_adversarial())
        }
    
    def compute_rank_inflation(self, true_ranking: List[int], 
                               predicted_ranking: List[int]) -> Dict[str, float]:
        """Compute how much manipulators rose in ranking.
        
        Args:
            true_ranking: Ground truth ranking (best first)
            predicted_ranking: Predicted ranking
            
        Returns:
            Statistics about manipulator rank gains
        """
        manipulators = self.get_all_manipulators()
        
        # Convert to rank positions (0 = best)
        true_positions = {agent: rank for rank, agent in enumerate(true_ranking)}
        pred_positions = {agent: rank for rank, agent in enumerate(predicted_ranking)}
        
        rank_gains = []
        for manip in manipulators:
            true_pos = true_positions.get(manip, len(true_ranking))
            pred_pos = pred_positions.get(manip, len(predicted_ranking))
            # Positive gain = rose in ranking (lower position number)
            gain = true_pos - pred_pos
            rank_gains.append(gain)
        
        if not rank_gains:
            return {'avg_rank_gain': 0, 'max_rank_gain': 0, 'manipulators_in_top_100': 0}
        
        top_100 = set(predicted_ranking[:100])
        manipulators_in_top = len(manipulators & top_100)
        
        return {
            'avg_rank_gain': np.mean(rank_gains),
            'max_rank_gain': max(rank_gains),
            'min_rank_gain': min(rank_gains),
            'std_rank_gain': np.std(rank_gains),
            'manipulators_in_top_100': manipulators_in_top,
            'manipulators_in_top_100_pct': manipulators_in_top / len(manipulators) * 100
        }
