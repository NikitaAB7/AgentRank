from __future__ import annotations

from typing import Dict, Iterable, List

try:
    import networkx as nx
except ImportError:  # pragma: no cover
    nx = None

from environment.interaction_log import EpisodeLog
from evaluation.pagerank_baseline import run_weighted_pagerank


def build_agentrank_graph(logs: Iterable[EpisodeLog], use_mutual_ratings: bool = True):
    """Build a directed graph with edge weights based on interaction quality.
    
    Args:
        logs: Episode logs containing message records
        use_mutual_ratings: If True, incorporate mutual rating feedback into weights
    """
    if nx is None:
        return {}
    graph = nx.DiGraph()
    for episode in logs:
        for msg in episode.messages:
            # Base weight from correctness and confidence
            weight = msg.correctness * msg.confidence_score
            if msg.adopted:
                weight += 0.5
            
            # Incorporate mutual ratings if available
            if use_mutual_ratings and msg.mutual_rating is not None:
                # Answer quality boosts responder's outgoing edge weight
                answer_quality = msg.mutual_rating.answer_overall
                # Question quality indicates asker gave a good question
                question_quality = msg.mutual_rating.question_overall
                
                # Weighted combination: base (40%) + answer rating (40%) + question rating (20%)
                mutual_weight = 0.4 * answer_quality + 0.2 * question_quality
                weight = 0.4 * weight + 0.6 * mutual_weight
            
            # Determine edge direction based on who's the responder vs asker
            if msg.responder_id and msg.asker_id:
                # Responder answers --> Asker receives
                # Good answer = responder earns reputation from asker
                graph.add_edge(msg.responder_id, msg.asker_id, weight=weight)
            else:
                # Fallback to sender/receiver
                graph.add_edge(msg.sender_id, msg.receiver_id, weight=weight)
    return graph


def build_two_sided_agentrank_graphs(logs: Iterable[EpisodeLog]):
    """Build separate graphs for responder and asker reputations.
    
    Returns two graphs:
    - responder_graph: Edges weighted by answer quality
    - asker_graph: Edges weighted by question quality
    """
    if nx is None:
        return {}, {}
    
    responder_graph = nx.DiGraph()
    asker_graph = nx.DiGraph()
    
    for episode in logs:
        for msg in episode.messages:
            if msg.mutual_rating is None:
                continue
            
            responder_id = msg.responder_id or msg.sender_id
            asker_id = msg.asker_id or msg.receiver_id
            
            # Responder graph: weight based on how well they answered
            answer_weight = msg.mutual_rating.answer_overall
            if msg.correctness > 0:
                answer_weight += 0.3
            responder_graph.add_edge(responder_id, asker_id, weight=answer_weight)
            
            # Asker graph: weight based on question quality
            question_weight = msg.mutual_rating.question_overall
            if msg.was_target_capable:
                question_weight += 0.2  # Bonus for targeting capable agents
            asker_graph.add_edge(asker_id, responder_id, weight=question_weight)
    
    return responder_graph, asker_graph


def detect_collusion_groups(logs: Iterable[EpisodeLog]) -> List[List[str]]:
    co_adopt: Dict[str, Dict[str, int]] = {}
    for episode in logs:
        for msg in episode.messages:
            if msg.adopted:
                sender = msg.responder_id or msg.sender_id
                receiver = msg.asker_id or msg.receiver_id
                co_adopt.setdefault(sender, {}).setdefault(receiver, 0)
                co_adopt[sender][receiver] += 1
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


def compute_agentrank_from_log(
    logs: Iterable[EpisodeLog],
    use_mutual_ratings: bool = True,
) -> Dict[str, float]:
    """Compute AgentRank scores from interaction logs.
    
    Args:
        logs: Episode logs to analyze
        use_mutual_ratings: If True, incorporate mutual rating feedback
    """
    graph = build_agentrank_graph(logs, use_mutual_ratings=use_mutual_ratings)
    if nx is None:
        return {}
    base_scores = run_weighted_pagerank(graph)
    groups = detect_collusion_groups(logs)
    return apply_collusion_penalty(base_scores, groups, penalty=0.2)


def compute_two_sided_agentrank(logs: Iterable[EpisodeLog]) -> Dict[str, Dict[str, float]]:
    """Compute separate AgentRank scores for responder and asker roles.
    
    Returns dict with:
    - 'responder_scores': Rankings based on answer quality
    - 'asker_scores': Rankings based on question quality
    - 'combined_scores': Weighted combination (60% responder, 40% asker)
    """
    if nx is None:
        return {"responder_scores": {}, "asker_scores": {}, "combined_scores": {}}
    
    responder_graph, asker_graph = build_two_sided_agentrank_graphs(logs)
    
    responder_scores = run_weighted_pagerank(responder_graph) if responder_graph else {}
    asker_scores = run_weighted_pagerank(asker_graph) if asker_graph else {}
    
    # Apply collusion penalty to responder scores
    groups = detect_collusion_groups(logs)
    responder_scores = apply_collusion_penalty(responder_scores, groups, penalty=0.15)
    
    # Compute combined scores
    all_agents = set(responder_scores.keys()) | set(asker_scores.keys())
    combined_scores = {}
    for agent_id in all_agents:
        r_score = responder_scores.get(agent_id, 0.0)
        a_score = asker_scores.get(agent_id, 0.0)
        combined_scores[agent_id] = 0.6 * r_score + 0.4 * a_score
    
    return {
        "responder_scores": responder_scores,
        "asker_scores": asker_scores,
        "combined_scores": combined_scores,
    }
