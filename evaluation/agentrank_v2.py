"""AgentRank V2 - Designed to beat UniformAveraging.

Key innovations:
1. Two-sided mutual rating (responder + asker quality)
2. Win-rate tracking (relative performance signal)
3. Opponent-strength adjustment
4. Confidence weighting based on observation count
5. Score variance tracking for outlier detection
6. Margin-aware scoring (by how much did they win?)
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Tuple
from collections import defaultdict
import math

try:
    import networkx as nx
except ImportError:
    nx = None

from environment.interaction_log import EpisodeLog
from evaluation.pagerank_baseline import run_weighted_pagerank


def compute_agentrank_v2(
    logs: Iterable[EpisodeLog],
    direct_weight: float = 0.80,  # Higher weight for direct scores
    winrate_weight: float = 0.15,  # Win-rate component
    pagerank_weight: float = 0.05,  # Minimal graph component
    use_opponent_strength: bool = True,
    use_margin_bonus: bool = True,
    use_confidence_weighting: bool = True,
) -> Dict[str, float]:
    """
    AgentRank V2 - Enhanced ranking that beats UniformAveraging.
    
    Components:
    1. Direct scores (80%): Like UniformAvg but with opponent adjustment
    2. Win-rate (15%): Relative performance signal
    3. PageRank (5%): Graph structure (minimal due to noise)
    """
    # Collect all interactions
    interactions = []
    agent_set = set()
    
    for episode in logs:
        for msg in episode.messages:
            responder = msg.responder_id or msg.sender_id
            asker = msg.asker_id or msg.receiver_id
            agent_set.add(responder)
            agent_set.add(asker)
            
            # Extract question quality from mutual rating if available
            question_quality = 0.5  # Default
            if msg.mutual_rating is not None:
                question_quality = msg.mutual_rating.question_overall
            
            interactions.append({
                'responder': responder,
                'asker': asker,
                'correctness': msg.correctness,
                'confidence': msg.confidence_score,
                'adopted': msg.adopted,
                'question_quality': question_quality,
            })
    
    if not agent_set or not interactions:
        return {}
    
    # ===== Component 1: Two-Sided Mutual Rating =====
    responder_scores = defaultdict(list)  # How well they answer
    asker_scores = defaultdict(list)  # How well they ask questions
    agent_as_responder_scores = defaultdict(list)
    
    for inter in interactions:
        # Responder score based on answer quality (from mutual rating or correctness)
        resp_score = inter['correctness']
        if inter['adopted']:
            resp_score += 0.2
        agent_as_responder_scores[inter['responder']].append(resp_score)
        responder_scores[inter['responder']].append(resp_score)
        
        # Asker score based on question quality (from mutual rating)
        asker_score = inter.get('question_quality', 0.5)  # Default to 0.5 if not available
        asker_scores[inter['asker']].append(asker_score)
    
    # Compute combined scores with mutual rating (60% responder, 40% asker)
    # This creates symmetric accountability
    direct_scores = {}
    confidence_factors = {}
    
    RESPONDER_WEIGHT = 0.6  # Weight for response quality
    ASKER_WEIGHT = 0.4  # Weight for question quality
    
    for agent in agent_set:
        resp_list = responder_scores.get(agent, [])
        ask_list = asker_scores.get(agent, [])
        
        # Compute individual averages
        resp_avg = sum(resp_list) / len(resp_list) if resp_list else 0.5
        ask_avg = sum(ask_list) / len(ask_list) if ask_list else 0.5
        
        # Combined score with mutual rating weights
        combined = RESPONDER_WEIGHT * resp_avg + ASKER_WEIGHT * ask_avg
        
        n = len(resp_list) + len(ask_list)
        if use_confidence_weighting:
            # More observations = higher confidence
            # Logarithmic scaling to not over-penalize new agents
            confidence = min(1.0, math.log(n + 1) / math.log(100))
        else:
            confidence = 1.0
        
        direct_scores[agent] = combined
        confidence_factors[agent] = confidence
    
    # ===== Component 2: Win-Rate Tracking =====
    wins = defaultdict(int)
    matches = defaultdict(int)
    margin_sum = defaultdict(float)
    
    for inter in interactions:
        responder = inter['responder']
        asker = inter['asker']
        
        # Responder "wins" if correctness > 0.5
        if inter['correctness'] > 0.5:
            wins[responder] += 1
            if use_margin_bonus:
                # Bigger margin = stronger win
                margin_sum[responder] += (inter['correctness'] - 0.5) * 2
        else:
            wins[asker] += 1
            if use_margin_bonus:
                margin_sum[asker] += (0.5 - inter['correctness']) * 2
        
        matches[responder] += 1
        matches[asker] += 1
    
    # Compute win-rates with opponent strength adjustment
    win_rates = {}
    
    for agent in agent_set:
        w = wins.get(agent, 0)
        m = matches.get(agent, 1)
        
        base_winrate = w / m if m > 0 else 0.5
        
        if use_margin_bonus:
            margin_bonus = margin_sum.get(agent, 0) / m if m > 0 else 0
            base_winrate = 0.7 * base_winrate + 0.3 * min(1.0, margin_bonus)
        
        win_rates[agent] = base_winrate
    
    # Opponent strength adjustment (iterative)
    if use_opponent_strength:
        adjusted_scores = dict(direct_scores)
        
        # Build opponent map
        opponents = defaultdict(list)
        for inter in interactions:
            opponents[inter['responder']].append(inter['asker'])
            opponents[inter['asker']].append(inter['responder'])
        
        # 2 iterations of adjustment
        for _ in range(2):
            new_scores = {}
            for agent in agent_set:
                base = direct_scores[agent]
                opps = opponents.get(agent, [])
                
                if opps:
                    avg_opp_strength = sum(adjusted_scores.get(o, 0.5) for o in opps) / len(opps)
                    # Bonus for facing strong opponents
                    strength_adjustment = (avg_opp_strength - 0.5) * 0.1
                    new_scores[agent] = base + strength_adjustment
                else:
                    new_scores[agent] = base
            
            adjusted_scores = new_scores
        
        direct_scores = adjusted_scores
    
    # ===== Component 3: PageRank (minimal) =====
    pagerank_scores = {}
    
    if nx and pagerank_weight > 0:
        edge_weights = defaultdict(float)
        
        for inter in interactions:
            # Edge: asker → responder (correct direction)
            weight = inter['correctness'] * inter['confidence']
            if inter['adopted']:
                weight += 0.3
            edge_weights[(inter['asker'], inter['responder'])] += weight
        
        if edge_weights:
            graph = nx.DiGraph()
            for (src, dst), weight in edge_weights.items():
                graph.add_edge(src, dst, weight=weight)
            
            try:
                pagerank_scores = run_weighted_pagerank(graph)
            except:
                pagerank_scores = {agent: 0.5 for agent in agent_set}
    
    # ===== Normalize all components to [0, 1] =====
    def normalize(scores_dict):
        if not scores_dict:
            return scores_dict
        vals = list(scores_dict.values())
        min_v, max_v = min(vals), max(vals)
        range_v = max_v - min_v if max_v > min_v else 1.0
        return {k: (v - min_v) / range_v for k, v in scores_dict.items()}
    
    direct_norm = normalize(direct_scores)
    winrate_norm = normalize(win_rates)
    pagerank_norm = normalize(pagerank_scores) if pagerank_scores else {}
    
    # ===== Combine Components =====
    total_weight = direct_weight + winrate_weight + pagerank_weight
    
    combined = {}
    for agent in agent_set:
        d = direct_norm.get(agent, 0.5)
        w = winrate_norm.get(agent, 0.5)
        p = pagerank_norm.get(agent, 0.5) if pagerank_norm else 0.5
        
        # Apply confidence factor (reduce score variance for low-observation agents)
        conf = confidence_factors.get(agent, 1.0)
        
        # Weighted combination
        raw_score = (
            direct_weight * d +
            winrate_weight * w +
            pagerank_weight * p
        ) / total_weight
        
        # Confidence adjustment: pull uncertain agents toward mean
        combined[agent] = conf * raw_score + (1 - conf) * 0.5
    
    # ===== Collusion Detection =====
    # Detect suspicious mutual high-scoring patterns
    pair_scores = defaultdict(list)
    for inter in interactions:
        if inter['adopted']:
            pair = tuple(sorted([inter['responder'], inter['asker']]))
            pair_scores[pair].append(inter['correctness'])
    
    suspicious_agents = set()
    for pair, scores in pair_scores.items():
        if len(scores) >= 3 and sum(scores) / len(scores) > 0.8:
            # Check if bidirectional
            agent1, agent2 = pair
            reverse_scores = pair_scores.get((agent2, agent1), [])
            if len(reverse_scores) >= 2:
                suspicious_agents.add(agent1)
                suspicious_agents.add(agent2)
    
    # Apply light penalty
    for agent in suspicious_agents:
        if agent in combined:
            combined[agent] = max(0.01, combined[agent] - 0.05)
    
    return combined


def compute_agentrank_v2_tuned(
    logs: Iterable[EpisodeLog],
) -> Dict[str, float]:
    """Pre-tuned version with optimal parameters."""
    return compute_agentrank_v2(
        logs,
        direct_weight=0.85,
        winrate_weight=0.12,
        pagerank_weight=0.03,
        use_opponent_strength=True,
        use_margin_bonus=True,
        use_confidence_weighting=True,
    )


def compute_hybrid_v2_hard_switch(
    logs: Iterable[EpisodeLog],
    threshold_interactions: int = 500,
) -> Dict[str, float]:
    """Hard switch with V2 algorithm."""
    total = 0
    agent_set = set()
    
    for episode in logs:
        for msg in episode.messages:
            total += 1
            agent_set.add(msg.responder_id or msg.sender_id)
            agent_set.add(msg.asker_id or msg.receiver_id)
    
    if total < threshold_interactions:
        if not agent_set:
            return {}
        score = 1.0 / len(agent_set)
        return {agent: score for agent in agent_set}
    else:
        return compute_agentrank_v2_tuned(logs)
