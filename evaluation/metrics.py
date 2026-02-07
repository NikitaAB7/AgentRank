from __future__ import annotations

from typing import Dict, List, Tuple

try:
    from scipy.stats import spearmanr
except ImportError:  # pragma: no cover
    spearmanr = None


def spearman_rank_correlation(true_rank: List[str], predicted_rank: List[str]) -> float:
    if spearmanr is None:
        return 0.0
    true_order = {agent_id: idx for idx, agent_id in enumerate(true_rank)}
    pred_order = {agent_id: idx for idx, agent_id in enumerate(predicted_rank)}
    common = [agent_id for agent_id in true_rank if agent_id in pred_order]
    x = [true_order[a] for a in common]
    y = [pred_order[a] for a in common]
    if len(x) < 2:
        return 0.0
    return float(spearmanr(x, y).correlation)


def top_k_accuracy(true_rank: List[str], predicted_rank: List[str], k: int = 3) -> float:
    true_top = set(true_rank[:k])
    pred_top = set(predicted_rank[:k])
    if not true_top:
        return 0.0
    return len(true_top.intersection(pred_top)) / len(true_top)
