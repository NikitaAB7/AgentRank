"""Drift Patterns - Non-stationary agent quality over time."""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Callable, Optional


class DriftPatterns:
    """Manages time-varying quality patterns for agents."""
    
    def __init__(self, num_agents: int, seed: int = 42):
        """
        Args:
            num_agents: Total number of agents
            seed: Random seed
        """
        self.num_agents = num_agents
        self.rng = np.random.default_rng(seed)
        
        # Base scores (initial quality)
        self.base_scores = np.zeros(num_agents)
        
        # Drift assignments
        self.drift_type: Dict[int, str] = {}  # agent_id -> drift type
        self.drift_params: Dict[int, Dict] = {}  # agent_id -> parameters
        
        # Drift functions
        self.drift_functions: Dict[str, Callable] = {
            'decay': self._decay_function,
            'improve': self._improve_function,
            'oscillate': self._oscillate_function,
            'sudden_drop': self._sudden_drop_function,
            'sudden_rise': self._sudden_rise_function,
            'random_walk': self._random_walk_function
        }
    
    def set_base_scores(self, true_ranking: List[int], 
                        min_score: float = 20.0, 
                        max_score: float = 95.0):
        """Set base scores from true ranking.
        
        Args:
            true_ranking: List of agent IDs ranked best to worst
            min_score: Minimum base score
            max_score: Maximum base score
        """
        n = len(true_ranking)
        scores = np.linspace(max_score, min_score, n)
        
        for rank, agent_id in enumerate(true_ranking):
            self.base_scores[agent_id] = scores[rank]
    
    def assign_drift(self, agent_id: int, drift_type: str, **params):
        """Assign drift pattern to an agent.
        
        Args:
            agent_id: Agent to assign drift
            drift_type: One of 'decay', 'improve', 'oscillate', 'sudden_drop', 'sudden_rise', 'random_walk'
            **params: Parameters for the drift function
        """
        if drift_type not in self.drift_functions:
            raise ValueError(f"Unknown drift type: {drift_type}")
        
        self.drift_type[agent_id] = drift_type
        self.drift_params[agent_id] = params
    
    def assign_drift_batch(self, agent_ids: List[int], 
                           drift_types: Dict[str, List[int]]) -> Dict[str, List[int]]:
        """Assign drift patterns to multiple agents.
        
        Args:
            agent_ids: List of agents to assign drift
            drift_types: Dict mapping drift_type to list of agent_ids
            
        Returns:
            The drift assignments made
        """
        for drift_type, agents in drift_types.items():
            for agent_id in agents:
                # Default parameters for each drift type
                if drift_type == 'decay':
                    params = {'rate': 0.005 + self.rng.random() * 0.01}
                elif drift_type == 'improve':
                    params = {'rate': 0.003 + self.rng.random() * 0.007}
                elif drift_type == 'oscillate':
                    params = {
                        'amplitude': 15 + self.rng.random() * 15,
                        'period': 300 + self.rng.integers(0, 400)
                    }
                elif drift_type == 'sudden_drop':
                    params = {
                        'drop_time': self.rng.integers(1000, 5000),
                        'drop_amount': 30 + self.rng.random() * 20
                    }
                elif drift_type == 'sudden_rise':
                    params = {
                        'rise_time': self.rng.integers(1000, 5000),
                        'rise_amount': 25 + self.rng.random() * 20
                    }
                else:
                    params = {'volatility': 0.5 + self.rng.random() * 0.5}
                
                self.assign_drift(agent_id, drift_type, **params)
        
        return drift_types
    
    def _decay_function(self, base_score: float, t: int, params: Dict) -> float:
        """Quality decays over time."""
        rate = params.get('rate', 0.005)
        decayed = base_score - rate * t
        return max(10.0, decayed)
    
    def _improve_function(self, base_score: float, t: int, params: Dict) -> float:
        """Quality improves over time."""
        rate = params.get('rate', 0.003)
        improved = base_score + rate * t
        return min(95.0, improved)
    
    def _oscillate_function(self, base_score: float, t: int, params: Dict) -> float:
        """Quality oscillates periodically."""
        amplitude = params.get('amplitude', 20.0)
        period = params.get('period', 500)
        offset = amplitude * np.sin(2 * np.pi * t / period)
        return np.clip(base_score + offset, 10.0, 95.0)
    
    def _sudden_drop_function(self, base_score: float, t: int, params: Dict) -> float:
        """Quality drops suddenly at a specific time."""
        drop_time = params.get('drop_time', 2000)
        drop_amount = params.get('drop_amount', 40.0)
        
        if t >= drop_time:
            return max(10.0, base_score - drop_amount)
        return base_score
    
    def _sudden_rise_function(self, base_score: float, t: int, params: Dict) -> float:
        """Quality rises suddenly at a specific time."""
        rise_time = params.get('rise_time', 2000)
        rise_amount = params.get('rise_amount', 35.0)
        
        if t >= rise_time:
            return min(95.0, base_score + rise_amount)
        return base_score
    
    def _random_walk_function(self, base_score: float, t: int, params: Dict) -> float:
        """Quality follows random walk."""
        volatility = params.get('volatility', 0.5)
        # Use deterministic pseudo-random based on t
        walk = np.sin(t * 0.1) * volatility * 10 + np.cos(t * 0.07) * volatility * 8
        return np.clip(base_score + walk, 10.0, 95.0)
    
    def get_score_at_time(self, agent_id: int, t: int) -> float:
        """Get agent's true score at time t.
        
        Args:
            agent_id: Agent ID
            t: Time step
            
        Returns:
            Score at time t (may differ from base if drifting)
        """
        base = self.base_scores[agent_id]
        
        if agent_id not in self.drift_type:
            return base
        
        drift_type = self.drift_type[agent_id]
        params = self.drift_params.get(agent_id, {})
        
        drift_func = self.drift_functions[drift_type]
        return drift_func(base, t, params)
    
    def get_current_ranking(self, t: int) -> List[int]:
        """Get true ranking at time t.
        
        Args:
            t: Time step
            
        Returns:
            List of agent IDs sorted by current score (best first)
        """
        current_scores = [self.get_score_at_time(i, t) for i in range(self.num_agents)]
        return list(np.argsort(current_scores)[::-1])
    
    def get_drifting_agents(self) -> Dict[str, List[int]]:
        """Get all agents with drift, grouped by type."""
        result: Dict[str, List[int]] = {}
        for agent_id, dtype in self.drift_type.items():
            if dtype not in result:
                result[dtype] = []
            result[dtype].append(agent_id)
        return result
    
    def compute_adaptation_metrics(self, predictions_over_time: Dict[int, List[int]],
                                    checkpoints: List[int]) -> Dict[str, float]:
        """Compute how well a method adapts to drift.
        
        Args:
            predictions_over_time: Dict mapping time -> predicted ranking
            checkpoints: Time points to evaluate
            
        Returns:
            Adaptation metrics
        """
        from scipy.stats import kendalltau
        
        tau_values = []
        for t in checkpoints:
            if t not in predictions_over_time:
                continue
            
            true_ranking = self.get_current_ranking(t)
            pred_ranking = predictions_over_time[t]
            
            # Convert to same format for comparison
            true_order = {agent: rank for rank, agent in enumerate(true_ranking)}
            pred_order = {agent: rank for rank, agent in enumerate(pred_ranking)}
            
            common_agents = set(true_order.keys()) & set(pred_order.keys())
            if len(common_agents) < 2:
                continue
            
            agents = sorted(common_agents)
            true_ranks = [true_order[a] for a in agents]
            pred_ranks = [pred_order[a] for a in agents]
            
            tau, _ = kendalltau(true_ranks, pred_ranks)
            tau_values.append(tau)
        
        if not tau_values:
            return {'avg_tau': 0, 'min_tau': 0, 'adaptation_stability': 0}
        
        return {
            'avg_tau': np.mean(tau_values),
            'min_tau': min(tau_values),
            'max_tau': max(tau_values),
            'tau_std': np.std(tau_values),
            'adaptation_stability': 1 - np.std(tau_values)  # Higher = more stable
        }
    
    def get_drift_statistics(self) -> Dict:
        """Get statistics about drift assignments."""
        drift_counts = {}
        for dtype in self.drift_type.values():
            drift_counts[dtype] = drift_counts.get(dtype, 0) + 1
        
        return {
            'total_drifting': len(self.drift_type),
            'by_type': drift_counts,
            'fraction_drifting': len(self.drift_type) / self.num_agents
        }
