"""Adversarial Score Generator - Unified score generation with attacks."""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Set, Optional, Tuple

from .collusion_rings import CollusionRings
from .manipulator_network import ManipulatorNetwork
from .sybil_attack import SybilAttack
from .drift_patterns import DriftPatterns
from .strategic_targeting import StrategicTargeting


class AdversarialScoreGenerator:
    """Unified score generator that applies all adversarial attacks."""
    
    def __init__(self, num_agents: int, seed: int = 42):
        """
        Args:
            num_agents: Total number of agents
            seed: Random seed
        """
        self.num_agents = num_agents
        self.rng = np.random.default_rng(seed)
        
        # Attack modules
        self.collusion = CollusionRings(num_agents, seed)
        self.manipulation = ManipulatorNetwork(num_agents, seed)
        self.sybil = SybilAttack(num_agents, seed)
        self.drift = DriftPatterns(num_agents, seed)
        self.targeting = StrategicTargeting(num_agents, seed)
        
        # Ground truth
        self.true_ranking: List[int] = []
        self.base_scores: np.ndarray = np.zeros(num_agents)
        
        # Score parameters
        self.noise_std = 20.0
        
        # Attack flags
        self.collusion_enabled = False
        self.manipulation_enabled = False
        self.sybil_enabled = False
        self.drift_enabled = False
        self.targeting_enabled = False
        
    def setup_ground_truth(self, true_ranking: List[int] = None):
        """Setup ground truth ranking and base scores.
        
        Args:
            true_ranking: Ground truth ranking (best first). If None, random.
        """
        if true_ranking is None:
            true_ranking = list(range(self.num_agents))
            self.rng.shuffle(true_ranking)
        
        self.true_ranking = true_ranking
        
        # Assign base scores based on ranking
        scores = np.linspace(95, 20, self.num_agents)
        for rank, agent_id in enumerate(true_ranking):
            self.base_scores[agent_id] = scores[rank]
        
        # Setup drift base scores
        self.drift.set_base_scores(true_ranking)
    
    def enable_collusion(self, fraction: float = 0.1, ring_size: int = 10):
        """Enable collusion attack.
        
        Args:
            fraction: Fraction of agents as colluders
            ring_size: Size of each collusion ring
        """
        num_colluders = int(self.num_agents * fraction)
        
        # Select colluder IDs from middle of ranking
        mid_start = self.num_agents // 4
        mid_end = 3 * self.num_agents // 4
        pool = self.true_ranking[mid_start:mid_end]
        
        self.rng.shuffle(pool)
        colluder_ids = pool[:num_colluders]
        
        self.collusion.create_rings(colluder_ids, ring_size)
        self.collusion_enabled = True
    
    def enable_manipulation(self, fraction: float = 0.05, accomplices_per: int = 3):
        """Enable manipulation attack.
        
        Args:
            fraction: Fraction of agents as manipulators
            accomplices_per: Accomplices per manipulator
        """
        num_manipulators = int(self.num_agents * fraction)
        
        # Select manipulators from bottom of ranking
        bottom_start = 3 * self.num_agents // 4
        pool = self.true_ranking[bottom_start:]
        
        self.rng.shuffle(pool)
        manipulator_ids = pool[:num_manipulators]
        
        self.manipulation.create_network(manipulator_ids, accomplices_per)
        self.manipulation_enabled = True
    
    def enable_sybil(self, num_masters: int = 10, sybils_per_master: int = 10):
        """Enable Sybil attack.
        
        Args:
            num_masters: Number of Sybil masters
            sybils_per_master: Fake accounts per master
        """
        # Select masters from middle-bottom ranking
        mid_start = self.num_agents // 2
        pool = self.true_ranking[mid_start:]
        
        self.rng.shuffle(pool)
        master_ids = pool[:num_masters]
        
        # Create sybil IDs (we need to allocate them)
        total_sybils = num_masters * sybils_per_master
        all_ids = set(range(self.num_agents))
        used_ids = set(master_ids) | self.collusion.get_all_colluders() | self.manipulation.get_all_adversarial()
        available = list(all_ids - used_ids)
        
        self.rng.shuffle(available)
        sybil_ids = available[:total_sybils]
        
        self.sybil.create_attack_within_population(master_ids, sybil_ids)
        self.sybil_enabled = True
    
    def enable_drift(self, fraction: float = 0.2,
                     decay_ratio: float = 0.5,
                     improve_ratio: float = 0.25,
                     oscillate_ratio: float = 0.25):
        """Enable non-stationary drift.
        
        Args:
            fraction: Fraction of agents with drift
            decay_ratio: Fraction that decay
            improve_ratio: Fraction that improve  
            oscillate_ratio: Fraction that oscillate
        """
        num_drifting = int(self.num_agents * fraction)
        
        # Select from across ranking
        pool = list(range(self.num_agents))
        self.rng.shuffle(pool)
        drifting_ids = pool[:num_drifting]
        
        num_decay = int(num_drifting * decay_ratio)
        num_improve = int(num_drifting * improve_ratio)
        
        drift_types = {
            'decay': drifting_ids[:num_decay],
            'improve': drifting_ids[num_decay:num_decay + num_improve],
            'oscillate': drifting_ids[num_decay + num_improve:]
        }
        
        self.drift.assign_drift_batch(drifting_ids, drift_types)
        self.drift_enabled = True
    
    def enable_targeting(self, fraction: float = 0.05):
        """Enable strategic targeting.
        
        Args:
            fraction: Fraction of agents as strategic askers
        """
        num_strategic = int(self.num_agents * fraction)
        
        # Select from bottom ranking
        bottom_start = 3 * self.num_agents // 4
        pool = self.true_ranking[bottom_start:]
        
        self.rng.shuffle(pool)
        strategic_ids = pool[:num_strategic]
        
        self.targeting.set_strategic_askers(strategic_ids)
        self.targeting_enabled = True
    
    def get_true_score(self, agent_id: int, t: int = 0) -> float:
        """Get ground truth score (before adversarial modification).
        
        Args:
            agent_id: Agent ID
            t: Time step (for drift)
            
        Returns:
            Ground truth score
        """
        if self.drift_enabled:
            return self.drift.get_score_at_time(agent_id, t)
        return self.base_scores[agent_id]
    
    def get_observed_score(self, ratee_id: int, rater_id: int = None, 
                           t: int = 0, add_noise: bool = True) -> float:
        """Get observed score (with all adversarial modifications).
        
        Args:
            ratee_id: Agent being rated
            rater_id: Agent giving rating (None for external/task score)
            t: Time step
            add_noise: Whether to add Gaussian noise
            
        Returns:
            Observed score (potentially manipulated)
        """
        # Start with true score
        score = self.get_true_score(ratee_id, t)
        
        if rater_id is not None:
            # Apply collusion inflation
            if self.collusion_enabled:
                score = self.collusion.get_colluded_score(score, rater_id, ratee_id)
            
            # Apply manipulation inflation
            if self.manipulation_enabled:
                score = self.manipulation.get_manipulated_score(score, rater_id, ratee_id)
            
            # Apply Sybil boost/penalty
            if self.sybil_enabled:
                victims = set()  # Could specify victims
                score = self.sybil.get_sybil_score(score, rater_id, ratee_id, victims)
            
            # Record for targeting analysis
            if self.targeting_enabled:
                self.targeting.record_rating(rater_id, ratee_id, score)
        
        # Add noise
        if add_noise:
            score += self.rng.normal(0, self.noise_std)
        
        return np.clip(score, 0, 100)
    
    def select_rater(self, asker_id: int) -> int:
        """Select a rater (strategically if asker is strategic).
        
        Args:
            asker_id: Agent requesting rating
            
        Returns:
            Selected rater ID
        """
        if self.targeting_enabled:
            return self.targeting.select_rater(asker_id)
        
        # Random selection
        available = [r for r in range(self.num_agents) if r != asker_id]
        return self.rng.choice(available)
    
    def get_current_true_ranking(self, t: int = 0) -> List[int]:
        """Get true ranking at time t (accounting for drift).
        
        Args:
            t: Time step
            
        Returns:
            Current ground truth ranking
        """
        if self.drift_enabled:
            return self.drift.get_current_ranking(t)
        return self.true_ranking
    
    def get_adversarial_agents(self) -> Dict[str, Set[int]]:
        """Get all adversarial agents by type."""
        return {
            'colluders': self.collusion.get_all_colluders() if self.collusion_enabled else set(),
            'manipulators': self.manipulation.get_all_manipulators() if self.manipulation_enabled else set(),
            'accomplices': self.manipulation.get_all_accomplices() if self.manipulation_enabled else set(),
            'sybil_masters': self.sybil.get_all_masters() if self.sybil_enabled else set(),
            'sybils': self.sybil.get_all_sybils() if self.sybil_enabled else set(),
            'strategic_askers': self.targeting.strategic_askers if self.targeting_enabled else set()
        }
    
    def get_honest_agents(self) -> Set[int]:
        """Get all honest agents."""
        adversarial = set()
        for agents in self.get_adversarial_agents().values():
            adversarial.update(agents)
        return set(range(self.num_agents)) - adversarial
    
    def get_statistics(self) -> Dict:
        """Get comprehensive statistics about adversarial setup."""
        stats = {
            'num_agents': self.num_agents,
            'collusion_enabled': self.collusion_enabled,
            'manipulation_enabled': self.manipulation_enabled,
            'sybil_enabled': self.sybil_enabled,
            'drift_enabled': self.drift_enabled,
            'targeting_enabled': self.targeting_enabled
        }
        
        if self.collusion_enabled:
            stats['collusion'] = self.collusion.get_ring_statistics()
        if self.manipulation_enabled:
            stats['manipulation'] = self.manipulation.get_network_statistics()
        if self.sybil_enabled:
            stats['sybil'] = self.sybil.get_statistics()
        if self.drift_enabled:
            stats['drift'] = self.drift.get_drift_statistics()
        if self.targeting_enabled:
            stats['targeting'] = {
                'num_strategic': len(self.targeting.strategic_askers)
            }
        
        adversarial = self.get_adversarial_agents()
        all_adversarial = set()
        for agents in adversarial.values():
            all_adversarial.update(agents)
        
        stats['total_adversarial'] = len(all_adversarial)
        stats['total_honest'] = self.num_agents - len(all_adversarial)
        stats['adversarial_fraction'] = len(all_adversarial) / self.num_agents
        
        return stats
