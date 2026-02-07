from __future__ import annotations

from typing import Dict, Iterable, List

try:
    import networkx as nx
except ImportError:  # pragma: no cover
    nx = None

from environment.interaction_log import EpisodeLog
from evaluation.pagerank_baseline import run_weighted_pagerank


def build_agentrank_graph(logs: Iterable[EpisodeLog]):
    if nx is None:
        return {}
    graph = nx.DiGraph()
    for episode in logs:
        for msg in episode.messages:
            weight = msg.correctness * msg.confidence_score
            if msg.adopted:
                weight += 0.5
            graph.add_edge(msg.sender_id, msg.receiver_id, weight=weight)
    return graph


def detect_collusion_groups(logs: Iterable[EpisodeLog]) -> List[List[str]]:
    co_adopt: Dict[str, Dict[str, int]] = {}
    for episode in logs:
        for msg in episode.messages:
            if msg.adopted:
                co_adopt.setdefault(msg.sender_id, {}).setdefault(msg.receiver_id, 0)
                co_adopt[msg.sender_id][msg.receiver_id] += 1
    groups = []
    for sender, receivers in co_adopt.items():
        for receiver, count in receivers.items():
            if count >= 3:
                groups.append([sender, receiver])
    return groups


def apply_collusion_penalty(scores: Dict[str, float], groups: List[List[str]], penalty: float) -> Dict[str, float]:
    adjusted = dict(scores)
    for group in groups:
        for agent_id in group:
            adjusted[agent_id] = max(0.0, adjusted.get(agent_id, 0.0) - penalty)
    return adjusted


def compute_agentrank_from_log(logs: Iterable[EpisodeLog]) -> Dict[str, float]:
    graph = build_agentrank_graph(logs)
    if nx is None:
        return {}
    base_scores = run_weighted_pagerank(graph)
    groups = detect_collusion_groups(logs)
    return apply_collusion_penalty(base_scores, groups, penalty=0.2)
