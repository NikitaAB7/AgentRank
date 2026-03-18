"""Kendall Tau correlation metrics."""
from __future__ import annotations

import numpy as np
from typing import List
from scipy.stats import kendalltau


def kendall_tau(ranking1: List[int], ranking2: List[int]) -> float:
    """Compute Kendall Tau correlation between two rankings.
    
    Args:
        ranking1: First ranking (list of agent IDs)
        ranking2: Second ranking (list of agent IDs)
        
    Returns:
        Kendall tau correlation in [-1, 1]
    """
    # Convert rankings to position arrays
    n = len(ranking1)
    
    if n != len(ranking2):
        raise ValueError("Rankings must have same length")
    
    if set(ranking1) != set(ranking2):
        raise ValueError("Rankings must contain same elements")
    
    # Map agents to positions in each ranking
    pos1 = {agent: i for i, agent in enumerate(ranking1)}
    pos2 = {agent: i for i, agent in enumerate(ranking2)}
    
    # Create position arrays for scipy
    arr1 = [pos1[agent] for agent in ranking1]
    arr2 = [pos2[agent] for agent in ranking1]  # Same order
    
    tau, _ = kendalltau(arr1, arr2)
    return tau


def normalized_kendall_tau(ranking1: List[int], ranking2: List[int]) -> float:
    """Compute normalized Kendall Tau in [0, 1] range.
    
    0 = reverse order, 0.5 = random, 1 = identical
    """
    tau = kendall_tau(ranking1, ranking2)
    return (tau + 1) / 2


def kendall_distance(ranking1: List[int], ranking2: List[int]) -> int:
    """Compute Kendall tau distance (number of discordant pairs)."""
    n = len(ranking1)
    
    pos1 = {agent: i for i, agent in enumerate(ranking1)}
    pos2 = {agent: i for i, agent in enumerate(ranking2)}
    
    distance = 0
    agents = list(ranking1)
    
    for i in range(n):
        for j in range(i + 1, n):
            a, b = agents[i], agents[j]
            # Check if pair is concordant or discordant
            if (pos1[a] < pos1[b]) != (pos2[a] < pos2[b]):
                distance += 1
    
    return distance


def normalized_kendall_distance(ranking1: List[int], ranking2: List[int]) -> float:
    """Compute normalized Kendall distance in [0, 1] range."""
    n = len(ranking1)
    max_distance = n * (n - 1) / 2
    
    if max_distance == 0:
        return 0.0
    
    return kendall_distance(ranking1, ranking2) / max_distance
