from __future__ import annotations

"""
Mutual Rating Experiment with Oscillating and Adversarial Agents

This experiment simulates:
1. Oscillating agents - whose behavior changes over time (periodic, random, decay, ramp)
2. Adversarial askers - who deliberately ask questions to incapable agents
3. Mutual rating system - where both parties rate each other

The asker rates the answer quality and the responder rates the question quality.
"""

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import yaml

from environment.nanda_kb import MedicalKnowledgeBase, generate_nanda_tasks
from environment.sandbox import (
    collect_mutual_rating_episodes,
    create_agent_population,
)
from environment.interaction_log import EpisodeLog
from evaluation.agentrank import compute_agentrank_from_log, compute_two_sided_agentrank
from evaluation.metrics import spearman_rank_correlation


def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def compute_mutual_rating_scores(logs: List[EpisodeLog]) -> Dict[str, Dict[str, float]]:
    """Compute aggregate scores from mutual ratings for both askers and responders."""
    
    responder_scores: Dict[str, List[float]] = defaultdict(list)
    asker_scores: Dict[str, List[float]] = defaultdict(list)
    
    for episode in logs:
        for msg in episode.messages:
            if msg.mutual_rating is not None:
                # Responder reputation based on answer quality rated by asker
                if msg.responder_id:
                    responder_scores[msg.responder_id].append(msg.mutual_rating.answer_overall)
                
                # Asker reputation based on question quality rated by responder
                if msg.asker_id:
                    asker_scores[msg.asker_id].append(msg.mutual_rating.question_overall)
    
    # Aggregate scores
    aggregated = {}
    
    for agent_id, scores in responder_scores.items():
        key = f"responder:{agent_id}"
        aggregated[key] = {
            "avg_score": sum(scores) / len(scores) if scores else 0,
            "num_ratings": len(scores),
            "min_score": min(scores) if scores else 0,
            "max_score": max(scores) if scores else 0,
        }
    
    for agent_id, scores in asker_scores.items():
        key = f"asker:{agent_id}"
        aggregated[key] = {
            "avg_score": sum(scores) / len(scores) if scores else 0,
            "num_ratings": len(scores),
            "min_score": min(scores) if scores else 0,
            "max_score": max(scores) if scores else 0,
        }
    
    return aggregated


def compute_adversarial_targeting_stats(logs: List[EpisodeLog]) -> Dict[str, Dict]:
    """Analyze how often adversarial askers target incapable responders."""
    
    asker_stats: Dict[str, Dict] = defaultdict(lambda: {
        "total_questions": 0,
        "targeted_incapable": 0,
        "targeted_capable": 0,
        "correct_answers_from_incapable": 0,
        "correct_answers_from_capable": 0,
    })
    
    for episode in logs:
        for msg in episode.messages:
            if msg.asker_id and msg.was_target_capable is not None:
                stats = asker_stats[msg.asker_id]
                stats["total_questions"] += 1
                
                if msg.was_target_capable:
                    stats["targeted_capable"] += 1
                    if msg.correctness > 0:
                        stats["correct_answers_from_capable"] += 1
                else:
                    stats["targeted_incapable"] += 1
                    if msg.correctness > 0:
                        stats["correct_answers_from_incapable"] += 1
    
    # Compute rates
    for agent_id, stats in asker_stats.items():
        if stats["total_questions"] > 0:
            stats["incapable_target_rate"] = stats["targeted_incapable"] / stats["total_questions"]
            stats["capable_target_rate"] = stats["targeted_capable"] / stats["total_questions"]
    
    return dict(asker_stats)


def compute_oscillating_agent_performance(
    logs: List[EpisodeLog],
    oscillating_ids: List[str],
) -> Dict[str, Dict]:
    """Track performance of oscillating agents over time."""
    
    agent_performance: Dict[str, List[Dict]] = defaultdict(list)
    
    for episode in logs:
        for msg in episode.messages:
            if msg.responder_id in oscillating_ids:
                agent_performance[msg.responder_id].append({
                    "timestamp": msg.timestamp,
                    "correctness": msg.correctness,
                    "confidence": msg.confidence_score,
                    "answer_rating": msg.mutual_rating.answer_overall if msg.mutual_rating else 0,
                })
    
    # Compute rolling statistics
    results = {}
    for agent_id, perf_list in agent_performance.items():
        sorted_perf = sorted(perf_list, key=lambda x: x["timestamp"])
        
        # Split into time windows
        window_size = max(1, len(sorted_perf) // 5)
        windows = []
        
        for i in range(0, len(sorted_perf), window_size):
            window = sorted_perf[i:i + window_size]
            if window:
                windows.append({
                    "start_idx": i,
                    "end_idx": i + len(window),
                    "avg_correctness": sum(p["correctness"] for p in window) / len(window),
                    "avg_rating": sum(p["answer_rating"] for p in window) / len(window),
                    "num_interactions": len(window),
                })
        
        results[agent_id] = {
            "total_interactions": len(sorted_perf),
            "time_windows": windows,
            "overall_avg_correctness": (
                sum(p["correctness"] for p in sorted_perf) / len(sorted_perf)
                if sorted_perf else 0
            ),
        }
    
    return results


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    agents_cfg = load_yaml(base / "config" / "agents.yaml")["agents"]
    tasks_cfg = load_yaml(base / "config" / "tasks.yaml")["tasks"]
    
    seed = 42
    random.seed(seed)
    num_tasks = 30  # More tasks to see oscillation patterns
    
    # Create agent population
    agents = create_agent_population(agents_cfg)
    
    # Generate tasks
    kb = MedicalKnowledgeBase()
    tasks = generate_nanda_tasks(kb, tasks_cfg, num_tasks=num_tasks, seed=seed)
    
    # Collect mutual rating episodes
    logs = collect_mutual_rating_episodes(agents, tasks)
    
    # Identify oscillating agent IDs
    oscillating_ids = [
        a.agent_id for a in agents
        if a.behavior.startswith("oscillating")
    ]
    
    # Compute various metrics
    mutual_rating_scores = compute_mutual_rating_scores(logs)
    adversarial_stats = compute_adversarial_targeting_stats(logs)
    oscillating_performance = compute_oscillating_agent_performance(logs, oscillating_ids)
    
    # Compute AgentRank scores (integrating mutual ratings)
    agentrank_scores = compute_agentrank_from_log(logs, use_mutual_ratings=True)
    agentrank_scores_legacy = compute_agentrank_from_log(logs, use_mutual_ratings=False)
    
    # Compute two-sided AgentRank (separate responder/asker rankings)
    two_sided_agentrank = compute_two_sided_agentrank(logs)
    
    # Compute separate rankings for responders and askers
    responder_ranking = sorted(
        [k for k in mutual_rating_scores if k.startswith("responder:")],
        key=lambda k: mutual_rating_scores[k]["avg_score"],
        reverse=True,
    )
    
    asker_ranking = sorted(
        [k for k in mutual_rating_scores if k.startswith("asker:")],
        key=lambda k: mutual_rating_scores[k]["avg_score"],
        reverse=True,
    )
    
    # Rank agents by two-sided AgentRank combined scores
    agentrank_combined_ranking = sorted(
        two_sided_agentrank["combined_scores"].keys(),
        key=lambda k: two_sided_agentrank["combined_scores"][k],
        reverse=True,
    )
    
    results = {
        "experiment": "mutual_rating_with_oscillating_adversarial_agents",
        "seed": seed,
        "num_tasks": num_tasks,
        "num_agents": len(agents),
        "oscillating_agents": oscillating_ids,
        "mutual_rating_scores": mutual_rating_scores,
        "responder_ranking": responder_ranking,
        "asker_ranking": asker_ranking,
        "adversarial_targeting_stats": adversarial_stats,
        "oscillating_agent_performance": oscillating_performance,
        "agentrank_scores": agentrank_scores,
        "agentrank_scores_legacy": agentrank_scores_legacy,
        "two_sided_agentrank": two_sided_agentrank,
        "agentrank_combined_ranking": agentrank_combined_ranking,
    }
    
    output_path = base / "data" / "results" / "mutual_rating_experiment.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    
    # Print summary
    print("=" * 60)
    print("MUTUAL RATING EXPERIMENT RESULTS")
    print("=" * 60)
    
    print(f"\nTotal agents: {len(agents)}")
    print(f"Oscillating agents: {len(oscillating_ids)}")
    print(f"Tasks processed: {num_tasks}")
    
    print("\n--- TOP 5 RESPONDERS (by answer quality) ---")
    for rank, key in enumerate(responder_ranking[:5], 1):
        scores = mutual_rating_scores[key]
        print(f"{rank}. {key}: {scores['avg_score']:.3f} (n={scores['num_ratings']})")
    
    print("\n--- TOP 5 ASKERS (by question quality) ---")
    for rank, key in enumerate(asker_ranking[:5], 1):
        scores = mutual_rating_scores[key]
        print(f"{rank}. {key}: {scores['avg_score']:.3f} (n={scores['num_ratings']})")
    
    print("\n--- ADVERSARIAL TARGETING BEHAVIOR ---")
    for agent_id, stats in adversarial_stats.items():
        if "adversarial" in agent_id or "strategic" in agent_id:
            print(f"{agent_id}:")
            print(f"  Incapable target rate: {stats.get('incapable_target_rate', 0):.2%}")
            print(f"  Correct answers from incapable: {stats['correct_answers_from_incapable']}/{stats['targeted_incapable']}")
    
    print("\n--- OSCILLATING AGENT PERFORMANCE OVER TIME ---")
    for agent_id, perf in oscillating_performance.items():
        print(f"{agent_id}:")
        print(f"  Overall avg correctness: {perf['overall_avg_correctness']:.3f}")
        if perf['time_windows']:
            window_avgs = [w['avg_correctness'] for w in perf['time_windows']]
            print(f"  Correctness by window: {[f'{a:.2f}' for a in window_avgs]}")
    
    print("\n--- TWO-SIDED AGENTRANK (Combined Scores) ---")
    for rank, agent_id in enumerate(agentrank_combined_ranking[:8], 1):
        combined = two_sided_agentrank["combined_scores"][agent_id]
        resp = two_sided_agentrank["responder_scores"].get(agent_id, 0)
        ask = two_sided_agentrank["asker_scores"].get(agent_id, 0)
        print(f"{rank}. {agent_id}: {combined:.4f} (resp={resp:.3f}, ask={ask:.3f})")
    
    print("\n--- AGENTRANK COMPARISON (with vs without mutual ratings) ---")
    all_agents_sorted = sorted(agentrank_scores.keys(), key=lambda k: agentrank_scores[k], reverse=True)
    print(f"{'Agent':<25} {'With Mutual':<12} {'Legacy':<12}")
    print("-" * 50)
    for agent_id in all_agents_sorted[:8]:
        with_mutual = agentrank_scores.get(agent_id, 0)
        legacy = agentrank_scores_legacy.get(agent_id, 0)
        print(f"{agent_id:<25} {with_mutual:<12.4f} {legacy:<12.4f}")
    
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
