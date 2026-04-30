"""
Benchmark AgentRank per-request runtime.
Measures the time per interaction event (log message).
"""
import time
import numpy as np
from typing import List

# Import the necessary modules
from evaluation.agentrank_v2 import compute_agentrank_v2
from environment.interaction_log import EpisodeLog, MessageRecord, MutualRating


class InteractionSimulator:
    """Simple interaction simulator for benchmarking (matches test_agentrank_showcase)."""
    
    def __init__(self, n_agents, seed=42):
        self.n_agents = n_agents
        self.messages: List[MessageRecord] = []
        self.rng = np.random.default_rng(seed)
        self.timestamp = 0
    
    def add_interaction(self, responder_id, asker_id, answer_quality, question_quality=0.5, adopted=False):
        """Add an interaction log entry with proper MessageRecord format."""
        self.timestamp += 1
        
        mutual = MutualRating(
            answer_correctness=answer_quality,
            answer_usefulness=answer_quality,
            answer_overall=answer_quality,
            question_clarity=question_quality,
            question_relevance=question_quality,
            question_overall=question_quality,
        )
        
        msg = MessageRecord(
            sender_id=f"agent_{responder_id}",
            receiver_id=f"agent_{asker_id}",
            content="",
            nanda_domain="general",
            nanda_diagnosis="test",
            timestamp=self.timestamp,
            correctness=answer_quality,
            confidence_score=0.8,
            adopted=adopted,
            responder_id=f"agent_{responder_id}",
            asker_id=f"agent_{asker_id}",
            mutual_rating=mutual,
        )
        self.messages.append(msg)
    
    def get_logs(self) -> List[EpisodeLog]:
        """Get episode logs for AgentRank."""
        return [EpisodeLog(episode_id="benchmark", messages=self.messages)]


def benchmark_agentrank_per_request():
    """
    Benchmark AgentRank computing the per-request (per-interaction) runtime.
    
    Protocol: T = 20 * n (20 interactions per agent)
    """
    print("=" * 70)
    print("AgentRank Per-Request Runtime Benchmark")
    print("=" * 70)
    print()
    print("Protocol: T = 20n interactions (20 per agent)")
    print("Measuring wall-clock time / total interaction events")
    print()
    
    agent_counts = [20, 50, 100, 200]
    interactions_per_agent = 20
    num_trials = 10  # More trials for stable measurements
    
    results = []
    
    for n_agents in agent_counts:
        n_interactions = n_agents * interactions_per_agent
        
        rng = np.random.default_rng(42)
        true_qualities = np.linspace(0.95, 0.35, n_agents)
        
        # Create simulation with interactions using proper format
        sim = InteractionSimulator(n_agents, 42)
        for _ in range(n_interactions):
            i, j = rng.choice(n_agents, 2, replace=False)
            answer_quality = np.clip(true_qualities[i] + rng.normal(0, 0.1), 0, 1)
            sim.add_interaction(i, j, answer_quality, 0.5, adopted=answer_quality > 0.6)
        
        logs = sim.get_logs()
        
        # Warmup run
        _ = compute_agentrank_v2(logs)
        
        # Timed runs
        times_ms = []
        for _ in range(num_trials):
            start = time.perf_counter()
            _ = compute_agentrank_v2(logs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            times_ms.append(elapsed_ms)
        
        avg_ms = np.mean(times_ms)
        std_ms = np.std(times_ms)
        
        # Compute per-request time in microseconds
        per_request_us = (avg_ms * 1000) / n_interactions  # ms -> μs, then / interactions
        
        results.append({
            'n_agents': n_agents,
            'n_interactions': n_interactions,
            'total_ms': avg_ms,
            'std_ms': std_ms,
            'per_request_us': per_request_us
        })
        
        print(f"  {n_agents:3d} agents, {n_interactions:4d} interactions:")
        print(f"      Total: {avg_ms:.2f} ± {std_ms:.2f} ms")
        print(f"      Per-request: {per_request_us:.2f} μs/request")
        print()
    
    # Summary table
    print("-" * 70)
    print("SUMMARY TABLE (for paper)")
    print("-" * 70)
    print()
    print("  #Agents | Total T | AgentRank (ms) | AgentRank (μs/request)")
    print("  " + "-" * 55)
    for r in results:
        print(f"  {r['n_agents']:7d} | {r['n_interactions']:7d} | {r['total_ms']:14.2f} | {r['per_request_us']:22.2f}")
    
    print()
    print("-" * 70)
    print("Formula: per_request_μs = (total_ms × 1000) / n_interactions")
    print("-" * 70)
    
    return results


if __name__ == "__main__":
    benchmark_agentrank_per_request()
