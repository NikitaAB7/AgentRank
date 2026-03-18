"""Score generation consistent with task rankings."""
from __future__ import annotations

import numpy as np
from typing import Dict, List


def generate_scores(
    task_ranking: List[int],
    num_agents: int,
    base_max: float = 100.0,
    base_min: float = 0.0,
    noise_std: float = 20.0,
    seed: int = None
) -> Dict[int, float]:
    """Generate noisy scores consistent with task ranking.
    
    Args:
        task_ranking: Ranking for this task (best first)
        num_agents: Total number of agents
        base_max: Maximum base score
        base_min: Minimum base score
        noise_std: Standard deviation of Gaussian noise
        seed: Random seed
        
    Returns:
        Dict mapping agent_id to score
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Assign base scores by rank position
    n = len(task_ranking)
    base_scores = np.linspace(base_max, base_min, n)
    
    scores = {}
    for i, agent_id in enumerate(task_ranking):
        # Add Gaussian noise
        noisy_score = base_scores[i] + np.random.normal(0, noise_std)
        # Clip to valid range
        scores[agent_id] = np.clip(noisy_score, 0, 100)
    
    return scores


def generate_task_scores(
    task_rankings: List[List[int]],
    num_agents: int,
    base_max: float = 100.0,
    base_min: float = 0.0,
    noise_std: float = 20.0,
    seed: int = None
) -> List[Dict[int, float]]:
    """Generate scores for multiple tasks.
    
    Args:
        task_rankings: List of rankings, one per task
        num_agents: Total number of agents
        base_max: Maximum base score
        base_min: Minimum base score
        noise_std: Standard deviation of Gaussian noise
        seed: Random seed
        
    Returns:
        List of score dictionaries, one per task
    """
    if seed is not None:
        np.random.seed(seed)
    
    return [
        generate_scores(ranking, num_agents, base_max, base_min, noise_std)
        for ranking in task_rankings
    ]


def scores_to_pairwise(scores: Dict[int, float]) -> List[tuple]:
    """Convert task scores to pairwise outcomes.
    
    Returns:
        List of (winner, loser) tuples
    """
    agents = list(scores.keys())
    outcomes = []
    
    for i, agent_i in enumerate(agents):
        for agent_j in agents[i+1:]:
            if scores[agent_i] > scores[agent_j]:
                outcomes.append((agent_i, agent_j))
            elif scores[agent_j] > scores[agent_i]:
                outcomes.append((agent_j, agent_i))
            # Ties are skipped
    
    return outcomes


def scores_to_ranking(scores: Dict[int, float]) -> List[int]:
    """Convert scores to ranking (sorted by score descending)."""
    return sorted(scores.keys(), key=lambda x: scores[x], reverse=True)


def add_missing_agents(
    scores: Dict[int, float],
    num_agents: int,
    default_score: float = 50.0
) -> Dict[int, float]:
    """Add missing agents with default score."""
    result = dict(scores)
    for agent_id in range(num_agents):
        if agent_id not in result:
            result[agent_id] = default_score
    return result
