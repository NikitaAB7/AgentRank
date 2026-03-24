"""Improved AgentRank with Sparse Endorsement Graph and Adaptive Weighting."""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Iterable, Optional, Tuple
from collections import defaultdict

try:
    import networkx as nx
except ImportError:
    nx = None

from .endorsement_graph import SparseEndorsementGraph


def build_agentrank_graph(
    logs: Iterable,
    use_mutual_ratings: bool = True,
    trust_weights: Optional[Dict[int, float]] = None,
    correctness_exponent: float = 2.0,
    adoption_bonus: float = 1.0,
    recency_decay_lambda: float = 0.01
) -> Dict:
    """Build directed graph with edge weights based on interaction quality.
    
    Args:
        logs: Episode logs containing message records
        use_mutual_ratings: If True, incorporate mutual rating feedback
        trust_weights: Dict mapping rater IDs to trust weights (0-1)
        correctness_exponent: Exponent for correctness signal (amplify accuracy)
        adoption_bonus: Bonus weight for adopted responses
        recency_decay_lambda: Exponential decay factor for old interactions
    """
    if nx is None:
        return {}
    
    graph = nx.DiGraph()
    
    for episode_idx, episode in enumerate(logs):
        for msg_idx, msg in enumerate(episode.messages):
            # Base weight with correctness amplification
            base_correctness = msg.correctness ** correctness_exponent
            weight = base_correctness * msg.confidence_score
            
            if msg.adopted:
                weight += adoption_bonus
            
            # Recency decay: newer messages get higher weight
            age = episode_idx + msg_idx / 10000.0  # Approximate age
            recency_factor = np.exp(-recency_decay_lambda * age) if age > 0 else 1.0
            weight *= recency_factor
            
            # Incorporate mutual ratings with adaptive weighting
            if use_mutual_ratings and msg.mutual_rating is not None:
                answer_quality = msg.mutual_rating.answer_overall
                question_quality = msg.mutual_rating.question_overall
                
                # Adaptive weighting based on rating availability
                # If we have good mutual rating data, trust it more
                responder_id = msg.responder_id or msg.sender_id
                if trust_weights and responder_id in trust_weights:
                    # Higher trust -> higher mutual_rating weight
                    rater_trust = trust_weights[responder_id]
                    mutual_weight_base = 0.7 if rater_trust > 0.6 else 0.5
                else:
                    mutual_weight_base = 0.6
                
                mutual_weight = (
                    mutual_weight_base * answer_quality +
                    (1 - mutual_weight_base) * 0.3 * question_quality
                )
                
                # Combine: 40% direct signal, 60% mutual rating
                weight = 0.4 * weight + 0.6 * mutual_weight
            
            # Add to graph
            if msg.responder_id and msg.asker_id:
                # Good answer = responder earns reputation from asker
                graph.add_edge(msg.responder_id, msg.asker_id, weight=weight)
            else:
                graph.add_edge(msg.sender_id, msg.receiver_id, weight=weight)
    
    return graph


def compute_pagerank_weighted(graph: Dict, damping: float = 0.85, iterations: int = 50) -> Dict[str, float]:
    """Compute weighted PageRank scores.
    
    Args:
        graph: NetworkX directed graph with edge weights
        damping: Damping factor
        iterations: Number of iterations
        
    Returns:
        Dict mapping node IDs to PageRank scores
    """
    if not graph or nx is None:
        return {}
    
    try:
        return nx.pagerank(graph, alpha=damping, max_iter=iterations, weight='weight')
    except:
        return {}


def detect_collusion_groups(logs: Iterable) -> List[List[str]]:
    """Detect collusion groups based on co-adoption patterns.
    
    Args:
        logs: Episode logs
        
    Returns:
        List of collusion groups (each group is list of agent IDs)
    """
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
            # Higher threshold than before (3 -> 5) for more robust detection
            if count >= 5:
                groups.append([sender, receiver])
    
    return groups


def apply_collusion_penalty(
    scores: Dict[str, float],
    groups: List[List[str]],
    max_penalty: float = 0.5
) -> Dict[str, float]:
    """Apply penalties to colluding agents.
    
    Args:
        scores: Original scores
        groups: Collusion groups
        max_penalty: Maximum penalty to apply
        
    Returns:
        Adjusted scores
    """
    adjusted = dict(scores)
    
    # Count group participation
    group_count = defaultdict(int)
    for group in groups:
        for agent_id in group:
            group_count[agent_id] += 1
    
    # Scale penalty by collusion severity
    for agent_id, count in group_count.items():
        # Agents in more groups get higher penalty
        penalty = min(max_penalty, (count / 10.0) * max_penalty)
        adjusted[agent_id] = max(0.0, adjusted.get(agent_id, 0.0) - penalty)
    
    return adjusted


def compute_improved_agentrank(
    logs: Iterable,
    use_mutual_ratings: bool = True,
    use_endorsement_graph: bool = True,
    correctness_exponent: float = 2.0,
    adoption_bonus: float = 1.0,
) -> Dict[str, float]:
    """Compute improved AgentRank with sparse endorsement graph + adaptive weighting.
    
    Args:
        logs: Episode logs to analyze
        use_mutual_ratings: If True, incorporate mutual rating feedback
        use_endorsement_graph: If True, use rater trust weighting
        correctness_exponent: Exponent for correctness amplification
        adoption_bonus: Bonus for adopted responses
        
    Returns:
        Dict mapping agent IDs to scores
    """
    if nx is None:
        return {}
    
    logs_list = list(logs)
    
    # Build endorsement graph to get rater trust weights
    trust_weights = None
    if use_endorsement_graph:
        endorsement_graph = SparseEndorsementGraph(n_raters=1000, endorsement_threshold=0.7)
        
        # Record ratings from all messages
        for episode in logs_list:
            for msg in episode.messages:
                rater_id = msg.responder_id or msg.sender_id
                agent_id = msg.asker_id or msg.receiver_id
                
                # Use correctness as rating
                endorsement_graph.record_rating(rater_id, agent_id, msg.correctness * 100)
        
        # Update endorsement graph and compute trust weights
        endorsement_graph.update_endorsements(max_endorsements=10, min_common=3)
        endorsement_graph.compute_pagerank(damping=0.85, iterations=50)
        
        # Convert to dict for easier lookup
        trust_weights = {i: endorsement_graph.get_trust_weight(i) for i in range(1000)}
    
    # Build main interaction graph
    graph = build_agentrank_graph(
        logs_list,
        use_mutual_ratings=use_mutual_ratings,
        trust_weights=trust_weights,
        correctness_exponent=correctness_exponent,
        adoption_bonus=adoption_bonus,
        recency_decay_lambda=0.01
    )
    
    # Compute PageRank scores
    base_scores = compute_pagerank_weighted(graph)
    
    # Apply collusion detection and penalties
    groups = detect_collusion_groups(logs_list)
    final_scores = apply_collusion_penalty(base_scores, groups, max_penalty=0.5)
    
    return final_scores


def compute_two_sided_improved_agentrank(logs: Iterable) -> Dict[str, Dict[str, float]]:
    """Compute separate scores for responder and asker roles with improvements.
    
    Returns dict with:
    - 'responder_scores': Rankings based on answer quality
    - 'asker_scores': Rankings based on question quality
    - 'combined_scores': Weighted combination (60% responder, 40% asker)
    """
    if nx is None:
        return {"responder_scores": {}, "asker_scores": {}, "combined_scores": {}}
    
    logs_list = list(logs)
    
    responder_graph = nx.DiGraph()
    asker_graph = nx.DiGraph()
    
    for episode in logs_list:
        for msg in episode.messages:
            if msg.mutual_rating is None:
                continue
            
            responder_id = msg.responder_id or msg.sender_id
            asker_id = msg.asker_id or msg.receiver_id
            
            # Responder graph: weight based on answer quality
            answer_weight = msg.mutual_rating.answer_overall ** 1.5  # Amplify
            if msg.correctness > 0:
                answer_weight += 0.3
            responder_graph.add_edge(responder_id, asker_id, weight=answer_weight)
            
            # Asker graph: weight based on question quality
            question_weight = msg.mutual_rating.question_overall
            if msg.was_target_capable:
                question_weight += 0.2
            asker_graph.add_edge(asker_id, responder_id, weight=question_weight)
    
    # Compute PageRank for each
    responder_scores = compute_pagerank_weighted(responder_graph) if responder_graph.nodes() else {}
    asker_scores = compute_pagerank_weighted(asker_graph) if asker_graph.nodes() else {}
    
    # Apply collusion penalty to responder scores
    groups = detect_collusion_groups(logs_list)
    responder_scores = apply_collusion_penalty(responder_scores, groups, max_penalty=0.3)
    
    # Combine scores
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
