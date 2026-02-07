from __future__ import annotations

from typing import Dict, List


def compute_alpha_rank(agent_ids: List[str]) -> Dict[str, float]:
    """Placeholder for α-Rank. Returns uniform distribution."""
    if not agent_ids:
        return {}
    value = 1.0 / len(agent_ids)
    return {agent_id: value for agent_id in agent_ids}
