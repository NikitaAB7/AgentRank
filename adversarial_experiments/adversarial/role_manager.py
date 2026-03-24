"""Role Manager - Assigns adversarial roles to agents."""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class AgentRole:
    """Defines an agent's role and adversarial behavior."""
    agent_id: int
    is_honest: bool = True
    is_colluder: bool = False
    collusion_ring_id: Optional[int] = None
    is_manipulator: bool = False
    accomplice_ids: List[int] = field(default_factory=list)
    is_sybil: bool = False
    sybil_master_id: Optional[int] = None
    is_sybil_master: bool = False
    is_drifting: bool = False
    drift_type: Optional[str] = None  # 'decay', 'improve', 'oscillate'
    is_strategic_asker: bool = False
    

class RoleManager:
    """Manages assignment of adversarial roles to agents."""
    
    def __init__(self, num_agents: int, seed: int = 42):
        """
        Args:
            num_agents: Total number of agents
            seed: Random seed for reproducibility
        """
        self.num_agents = num_agents
        self.rng = np.random.default_rng(seed)
        
        # Initialize all agents as honest
        self.roles: Dict[int, AgentRole] = {
            i: AgentRole(agent_id=i) for i in range(num_agents)
        }
        
        # Track role assignments
        self.colluders: Set[int] = set()
        self.manipulators: Set[int] = set()
        self.sybils: Set[int] = set()
        self.sybil_masters: Set[int] = set()
        self.drifting_agents: Set[int] = set()
        self.strategic_askers: Set[int] = set()
        self.honest_agents: Set[int] = set(range(num_agents))
    
    def assign_colluders(self, fraction: float = 0.1, ring_size: int = 10) -> Dict[int, List[int]]:
        """Assign agents to collusion rings.
        
        Args:
            fraction: Fraction of agents to be colluders
            ring_size: Size of each collusion ring
            
        Returns:
            Dictionary mapping ring_id to list of agent_ids
        """
        num_colluders = int(self.num_agents * fraction)
        num_rings = max(1, num_colluders // ring_size)
        
        # Select colluder agents
        available = list(self.honest_agents)
        self.rng.shuffle(available)
        colluder_ids = available[:num_colluders]
        
        # Assign to rings
        rings: Dict[int, List[int]] = {}
        for ring_id in range(num_rings):
            start_idx = ring_id * ring_size
            end_idx = min(start_idx + ring_size, num_colluders)
            ring_members = colluder_ids[start_idx:end_idx]
            rings[ring_id] = ring_members
            
            for agent_id in ring_members:
                self.roles[agent_id].is_honest = False
                self.roles[agent_id].is_colluder = True
                self.roles[agent_id].collusion_ring_id = ring_id
                self.colluders.add(agent_id)
                self.honest_agents.discard(agent_id)
        
        return rings
    
    def assign_manipulators(self, fraction: float = 0.05, accomplices_per_manipulator: int = 3) -> Dict[int, List[int]]:
        """Assign manipulators and their accomplices.
        
        Args:
            fraction: Fraction of agents to be manipulators
            accomplices_per_manipulator: Number of accomplices each manipulator has
            
        Returns:
            Dictionary mapping manipulator_id to list of accomplice_ids
        """
        num_manipulators = int(self.num_agents * fraction)
        
        # Select manipulators (from honest or already adversarial)
        available = list(self.honest_agents)
        self.rng.shuffle(available)
        manipulator_ids = available[:num_manipulators]
        
        manipulator_network: Dict[int, List[int]] = {}
        
        for manip_id in manipulator_ids:
            # Select accomplices (can overlap with colluders)
            potential_accomplices = [a for a in range(self.num_agents) 
                                     if a != manip_id and a not in manipulator_ids]
            self.rng.shuffle(potential_accomplices)
            accomplice_ids = potential_accomplices[:accomplices_per_manipulator]
            
            manipulator_network[manip_id] = accomplice_ids
            
            self.roles[manip_id].is_honest = False
            self.roles[manip_id].is_manipulator = True
            self.roles[manip_id].accomplice_ids = accomplice_ids
            self.manipulators.add(manip_id)
            self.honest_agents.discard(manip_id)
        
        return manipulator_network
    
    def assign_sybils(self, num_attackers: int = 10, sybils_per_attacker: int = 10) -> Dict[int, List[int]]:
        """Assign Sybil attackers and their fake accounts.
        
        Args:
            num_attackers: Number of Sybil masters
            sybils_per_attacker: Fake accounts per master
            
        Returns:
            Dictionary mapping master_id to list of sybil_ids
        """
        total_sybils = num_attackers * sybils_per_attacker
        
        # First num_attackers agents are masters (could be from any pool)
        available = list(self.honest_agents)
        self.rng.shuffle(available)
        
        if len(available) < num_attackers + total_sybils:
            raise ValueError(f"Not enough agents for Sybil attack: need {num_attackers + total_sybils}, have {len(available)}")
        
        master_ids = available[:num_attackers]
        sybil_ids = available[num_attackers:num_attackers + total_sybils]
        
        sybil_network: Dict[int, List[int]] = {}
        
        for i, master_id in enumerate(master_ids):
            sybils_for_master = sybil_ids[i * sybils_per_attacker:(i + 1) * sybils_per_attacker]
            sybil_network[master_id] = sybils_for_master
            
            # Mark master
            self.roles[master_id].is_honest = False
            self.roles[master_id].is_sybil_master = True
            self.sybil_masters.add(master_id)
            self.honest_agents.discard(master_id)
            
            # Mark sybils
            for sybil_id in sybils_for_master:
                self.roles[sybil_id].is_honest = False
                self.roles[sybil_id].is_sybil = True
                self.roles[sybil_id].sybil_master_id = master_id
                self.sybils.add(sybil_id)
                self.honest_agents.discard(sybil_id)
        
        return sybil_network
    
    def assign_drifting(self, fraction: float = 0.2, 
                        decay_ratio: float = 0.5,
                        improve_ratio: float = 0.25,
                        oscillate_ratio: float = 0.25) -> Dict[str, List[int]]:
        """Assign agents with non-stationary quality.
        
        Args:
            fraction: Fraction of agents with drift
            decay_ratio: Fraction of drifters that decay
            improve_ratio: Fraction that improve
            oscillate_ratio: Fraction that oscillate
            
        Returns:
            Dictionary mapping drift_type to list of agent_ids
        """
        num_drifting = int(self.num_agents * fraction)
        
        available = list(self.honest_agents)
        self.rng.shuffle(available)
        drifting_ids = available[:num_drifting]
        
        # Split by drift type
        num_decay = int(num_drifting * decay_ratio)
        num_improve = int(num_drifting * improve_ratio)
        # Rest oscillate
        
        drift_assignment: Dict[str, List[int]] = {
            'decay': [],
            'improve': [],
            'oscillate': []
        }
        
        for i, agent_id in enumerate(drifting_ids):
            if i < num_decay:
                drift_type = 'decay'
            elif i < num_decay + num_improve:
                drift_type = 'improve'
            else:
                drift_type = 'oscillate'
            
            drift_assignment[drift_type].append(agent_id)
            
            self.roles[agent_id].is_drifting = True
            self.roles[agent_id].drift_type = drift_type
            self.drifting_agents.add(agent_id)
            # Note: drifting agents can still be honest (quality changes but no intentional manipulation)
        
        return drift_assignment
    
    def assign_strategic_askers(self, fraction: float = 0.05) -> List[int]:
        """Assign strategic askers who game rater selection.
        
        Args:
            fraction: Fraction of agents as strategic askers
            
        Returns:
            List of strategic asker agent_ids
        """
        num_strategic = int(self.num_agents * fraction)
        
        available = list(self.honest_agents)
        self.rng.shuffle(available)
        strategic_ids = available[:num_strategic]
        
        for agent_id in strategic_ids:
            self.roles[agent_id].is_honest = False
            self.roles[agent_id].is_strategic_asker = True
            self.strategic_askers.add(agent_id)
            self.honest_agents.discard(agent_id)
        
        return strategic_ids
    
    def get_role(self, agent_id: int) -> AgentRole:
        """Get role for specific agent."""
        return self.roles[agent_id]
    
    def is_honest(self, agent_id: int) -> bool:
        """Check if agent is honest."""
        return self.roles[agent_id].is_honest
    
    def get_adversarial_agents(self) -> Set[int]:
        """Get all adversarial (non-honest) agents."""
        return set(range(self.num_agents)) - self.honest_agents
    
    def get_statistics(self) -> Dict[str, int]:
        """Get role assignment statistics."""
        return {
            'total_agents': self.num_agents,
            'honest': len(self.honest_agents),
            'colluders': len(self.colluders),
            'manipulators': len(self.manipulators),
            'sybil_masters': len(self.sybil_masters),
            'sybils': len(self.sybils),
            'drifting': len(self.drifting_agents),
            'strategic_askers': len(self.strategic_askers),
            'adversarial_total': len(self.get_adversarial_agents())
        }
    
    def reset(self):
        """Reset all role assignments."""
        self.roles = {i: AgentRole(agent_id=i) for i in range(self.num_agents)}
        self.colluders.clear()
        self.manipulators.clear()
        self.sybils.clear()
        self.sybil_masters.clear()
        self.drifting_agents.clear()
        self.strategic_askers.clear()
        self.honest_agents = set(range(self.num_agents))
