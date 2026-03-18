"""Top-k error and accuracy metrics."""
from __future__ import annotations

from typing import List, Set


def top_k_error(
    true_ranking: List[int],
    pred_ranking: List[int],
    k: int
) -> float:
    """Compute top-k error: fraction of true top-k agents missed.
    
    Args:
        true_ranking: Ground truth ranking (best first)
        pred_ranking: Predicted ranking (best first)
        k: Number of top agents to consider
        
    Returns:
        Error rate in [0, 1] (0 = perfect, 1 = all wrong)
    """
    if k <= 0:
        return 0.0
    
    k = min(k, len(true_ranking), len(pred_ranking))
    
    true_top_k: Set[int] = set(true_ranking[:k])
    pred_top_k: Set[int] = set(pred_ranking[:k])
    
    correct = len(true_top_k & pred_top_k)
    return 1.0 - (correct / k)


def top_k_accuracy(
    true_ranking: List[int],
    pred_ranking: List[int],
    k: int
) -> float:
    """Compute top-k accuracy: fraction of true top-k agents found.
    
    Args:
        true_ranking: Ground truth ranking (best first)
        pred_ranking: Predicted ranking (best first)
        k: Number of top agents to consider
        
    Returns:
        Accuracy in [0, 1] (1 = perfect)
    """
    return 1.0 - top_k_error(true_ranking, pred_ranking, k)


def top_k_precision_at_position(
    true_ranking: List[int],
    pred_ranking: List[int],
    k: int
) -> float:
    """Compute precision: what fraction of predicted top-k are truly top-k."""
    if k <= 0:
        return 0.0
    
    k = min(k, len(true_ranking), len(pred_ranking))
    
    true_top_k = set(true_ranking[:k])
    pred_top_k = set(pred_ranking[:k])
    
    return len(true_top_k & pred_top_k) / k


def top_k_recall(
    true_ranking: List[int],
    pred_ranking: List[int],
    k: int,
    retrieved: int = None
) -> float:
    """Compute recall: what fraction of true top-k are in predicted top-retrieved.
    
    Args:
        true_ranking: Ground truth ranking
        pred_ranking: Predicted ranking
        k: True top-k to find
        retrieved: How many predictions to consider (default: k)
    """
    if k <= 0:
        return 0.0
    
    if retrieved is None:
        retrieved = k
    
    k = min(k, len(true_ranking))
    retrieved = min(retrieved, len(pred_ranking))
    
    true_top_k = set(true_ranking[:k])
    pred_retrieved = set(pred_ranking[:retrieved])
    
    return len(true_top_k & pred_retrieved) / k


def position_error(
    true_ranking: List[int],
    pred_ranking: List[int],
    agents: List[int] = None
) -> float:
    """Compute average absolute position error for specified agents.
    
    Args:
        true_ranking: Ground truth ranking
        pred_ranking: Predicted ranking
        agents: Agents to evaluate (default: all)
        
    Returns:
        Average absolute position difference
    """
    if agents is None:
        agents = true_ranking
    
    true_pos = {agent: i for i, agent in enumerate(true_ranking)}
    pred_pos = {agent: i for i, agent in enumerate(pred_ranking)}
    
    total_error = 0
    count = 0
    
    for agent in agents:
        if agent in true_pos and agent in pred_pos:
            total_error += abs(true_pos[agent] - pred_pos[agent])
            count += 1
    
    return total_error / count if count > 0 else 0.0
