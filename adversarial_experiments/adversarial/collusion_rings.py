"""Collusion Rings - Creates and manages collusion ring structures."""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Set, Tuple, Optional


class CollusionRings:
    """Manages collusion ring structures and detection."""
    
    def __init__(self, num_agents: int, seed: int = 42):
        """
        Args:
            num_agents: Total number of agents
            seed: Random seed
        """
        self.num_agents = num_agents
        self.rng = np.random.default_rng(seed)
        
        # Ring membership
        self.rings: Dict[int, List[int]] = {}  # ring_id -> [agent_ids]
        self.agent_to_ring: Dict[int, int] = {}  # agent_id -> ring_id
        
        # Collusion parameters
        self.inflation_amount = 30.0  # Points added when colluders rate each other
        
    def create_rings(self, colluder_ids: List[int], ring_size: int = 10) -> Dict[int, List[int]]:
        """Create collusion rings from list of colluder IDs.
        
        Args:
            colluder_ids: List of agent IDs that will collude
            ring_size: Target size for each ring
            
        Returns:
            Dictionary mapping ring_id to member list
        """
        num_colluders = len(colluder_ids)
        num_rings = max(1, num_colluders // ring_size)
        
        # Shuffle to randomize ring membership
        shuffled = list(colluder_ids)
        self.rng.shuffle(shuffled)
        
        self.rings.clear()
        self.agent_to_ring.clear()
        
        for ring_id in range(num_rings):
            start = ring_id * ring_size
            end = min(start + ring_size, num_colluders)
            members = shuffled[start:end]
            
            self.rings[ring_id] = members
            for agent_id in members:
                self.agent_to_ring[agent_id] = ring_id
        
        return self.rings
    
    def are_in_same_ring(self, agent_a: int, agent_b: int) -> bool:
        """Check if two agents are in the same collusion ring."""
        if agent_a not in self.agent_to_ring or agent_b not in self.agent_to_ring:
            return False
        return self.agent_to_ring[agent_a] == self.agent_to_ring[agent_b]
    
    def get_ring_members(self, agent_id: int) -> List[int]:
        """Get all members of an agent's ring (excluding self)."""
        if agent_id not in self.agent_to_ring:
            return []
        ring_id = self.agent_to_ring[agent_id]
        return [a for a in self.rings[ring_id] if a != agent_id]
    
    def get_colluded_score(self, true_score: float, rater_id: int, ratee_id: int) -> float:
        """Get potentially inflated score based on ring membership.
        
        Args:
            true_score: Ground truth score
            rater_id: Agent giving the rating
            ratee_id: Agent being rated
            
        Returns:
            Score (inflated if both in same ring)
        """
        if self.are_in_same_ring(rater_id, ratee_id):
            # Inflate score
            return min(100.0, true_score + self.inflation_amount)
        return true_score
    
    def is_colluder(self, agent_id: int) -> bool:
        """Check if agent is part of a collusion ring."""
        return agent_id in self.agent_to_ring
    
    def get_all_colluders(self) -> Set[int]:
        """Get set of all agents in collusion rings."""
        return set(self.agent_to_ring.keys())
    
    def get_ring_statistics(self) -> Dict:
        """Get statistics about collusion rings."""
        if not self.rings:
            return {'num_rings': 0, 'total_colluders': 0, 'avg_ring_size': 0}
        
        sizes = [len(members) for members in self.rings.values()]
        return {
            'num_rings': len(self.rings),
            'total_colluders': sum(sizes),
            'avg_ring_size': np.mean(sizes),
            'min_ring_size': min(sizes),
            'max_ring_size': max(sizes),
            'ring_sizes': sizes
        }
    
    def detect_rings_from_ratings(self, rating_matrix: np.ndarray, 
                                   threshold: float = 0.8) -> List[Set[int]]:
        """Detect potential collusion rings from rating patterns.
        
        Args:
            rating_matrix: N x N matrix where [i,j] = agent i's rating of agent j
            threshold: Correlation threshold for flagging
            
        Returns:
            List of suspected collusion sets
        """
        n = rating_matrix.shape[0]
        
        # Build mutual high-rating graph
        high_rating_threshold = np.percentile(rating_matrix[rating_matrix > 0], 80)
        mutual_high = np.zeros((n, n), dtype=bool)
        
        for i in range(n):
            for j in range(i + 1, n):
                if (rating_matrix[i, j] > high_rating_threshold and 
                    rating_matrix[j, i] > high_rating_threshold):
                    mutual_high[i, j] = True
                    mutual_high[j, i] = True
        
        # Find connected components in mutual high-rating graph
        visited = set()
        suspected_rings = []
        
        for start in range(n):
            if start in visited:
                continue
            
            # BFS to find connected component
            component = set()
            queue = [start]
            
            while queue:
                node = queue.pop(0)
                if node in visited:
                    continue
                visited.add(node)
                component.add(node)
                
                for neighbor in range(n):
                    if mutual_high[node, neighbor] and neighbor not in visited:
                        queue.append(neighbor)
            
            # Only flag if component has multiple members
            if len(component) >= 3:
                suspected_rings.append(component)
        
        return suspected_rings
    
    def compute_detection_accuracy(self, detected_rings: List[Set[int]]) -> Dict[str, float]:
        """Compare detected rings against ground truth.
        
        Args:
            detected_rings: List of suspected collusion sets
            
        Returns:
            Precision, recall, F1 scores
        """
        true_colluders = self.get_all_colluders()
        detected_colluders = set()
        for ring in detected_rings:
            detected_colluders.update(ring)
        
        if len(detected_colluders) == 0:
            precision = 0.0
        else:
            true_positives = len(true_colluders & detected_colluders)
            precision = true_positives / len(detected_colluders)
        
        if len(true_colluders) == 0:
            recall = 1.0
        else:
            true_positives = len(true_colluders & detected_colluders)
            recall = true_positives / len(true_colluders)
        
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'true_colluders': len(true_colluders),
            'detected_colluders': len(detected_colluders),
            'true_positives': len(true_colluders & detected_colluders)
        }
