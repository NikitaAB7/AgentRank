"""Mallows Model for generating task-specific rankings."""
from __future__ import annotations

import numpy as np
from typing import List


def kendall_distance(ranking1: List[int], ranking2: List[int]) -> int:
    """Compute Kendall tau distance between two rankings."""
    n = len(ranking1)
    pos1 = {v: i for i, v in enumerate(ranking1)}
    pos2 = {v: i for i, v in enumerate(ranking2)}
    
    distance = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = ranking1[i], ranking1[j]
            if (pos1[a] < pos1[b]) != (pos2[a] < pos2[b]):
                distance += 1
    return distance


def sample_mallows_ranking(center: List[int], phi: float) -> List[int]:
    """Sample a ranking from Mallows model.
    
    Args:
        center: Central (modal) ranking
        phi: Dispersion parameter (0 = always center, 1 = uniform)
        
    Returns:
        Sampled ranking
    """
    n = len(center)
    
    if phi >= 1.0:
        # Uniform random permutation
        result = list(center)
        np.random.shuffle(result)
        return result
    
    if phi <= 0.0:
        return list(center)
    
    # Repeated insertion algorithm
    ranking = []
    remaining = list(center)
    
    for i in range(n):
        # Compute insertion probabilities
        k = len(remaining)
        probs = np.array([phi ** j for j in range(k)])
        probs /= probs.sum()
        
        # Sample position
        pos = np.random.choice(k, p=probs)
        ranking.append(remaining.pop(pos))
    
    return ranking


def generate_task_rankings(
    true_ranking: List[int],
    num_tasks: int,
    phi: float,
    seed: int = None
) -> List[List[int]]:
    """Generate multiple task rankings from Mallows model.
    
    Args:
        true_ranking: Ground truth global ranking
        num_tasks: Number of task rankings to generate
        phi: Dispersion parameter
        seed: Random seed
        
    Returns:
        List of task-specific rankings
    """
    if seed is not None:
        np.random.seed(seed)
    
    return [sample_mallows_ranking(true_ranking, phi) for _ in range(num_tasks)]


def mallows_probability(ranking: List[int], center: List[int], phi: float) -> float:
    """Compute probability of ranking under Mallows model."""
    n = len(ranking)
    distance = kendall_distance(ranking, center)
    
    # Normalization constant
    Z = 1.0
    for i in range(1, n + 1):
        Z *= (1 - phi ** i) / (1 - phi)
    
    return (phi ** distance) / Z


def estimate_phi_mle(rankings: List[List[int]], center: List[int]) -> float:
    """Estimate Mallows phi parameter via MLE."""
    if not rankings:
        return 0.5
    
    # Average Kendall distance
    avg_distance = np.mean([kendall_distance(r, center) for r in rankings])
    n = len(center)
    max_distance = n * (n - 1) / 2
    
    # Approximate MLE
    if avg_distance == 0:
        return 0.0
    if avg_distance >= max_distance:
        return 1.0
    
    # Binary search for phi
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        expected = sum(i * mid ** i / (1 - mid ** i) for i in range(1, n))
        if expected < avg_distance:
            lo = mid
        else:
            hi = mid
    
    return (lo + hi) / 2
