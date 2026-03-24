"""
Experiments to test AgentRankRobust's three defense mechanisms:
1. Sparse endorsement graph (PageRank on trust network)
2. Collusion ring detection
3. Sybil resistance

Each experiment creates scenarios where these defenses should provide
clear advantages over naive averaging.
"""

import sys
import os
import argparse
import json
import numpy as np
from typing import Dict, List, Tuple, Set
from scipy.stats import kendalltau

# Add parent directories to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from evaluation.agentrank_robust import AgentRankRobust, create_robust_agentrank


class BaselineNaive:
    """Simple averaging baseline without any defenses."""
    def __init__(self, n_agents):
        self.n_agents = n_agents
        self.scores = np.zeros(n_agents)
        self.counts = np.zeros(n_agents)
        
    def update(self, rater: int, agent: int, score: float):
        self.counts[agent] += 1
        self.scores[agent] += (score - self.scores[agent]) / self.counts[agent]
        
    def get_rankings(self):
        return np.argsort(-self.scores)


def experiment_sparse_endorsement(n_agents: int = 200, seed: int = 42) -> Dict:
    """
    Test 1: Sparse Endorsement Graph
    
    Scenario: 
    - 80% of raters are calibrated (rate accurately)
    - 20% are "spam raters" who rate randomly with high noise
    - With sparse endorsement: calibrated raters form a trust network
    - Spam raters' ratings should be downweighted
    """
    np.random.seed(seed)
    print("\n" + "="*70)
    print("EXPERIMENT: SPARSE ENDORSEMENT GRAPH")
    print(f"Agents: {n_agents}, Calibrated: 80%, Spam: 20%")
    print("="*70)
    
    # True qualities
    true_quality = np.random.beta(2, 2, n_agents)
    
    # Peer-to-peer: raters ARE agents
    n_spam = n_agents // 5
    spam_raters = set(range(n_agents - n_spam, n_agents))
    calibrated_raters = set(range(n_agents - n_spam))
    
    print(f"  Calibrated raters: {len(calibrated_raters)}")
    print(f"  Spam raters: {len(spam_raters)}")
    
    # Initialize methods
    robust = create_robust_agentrank(n_agents)
    naive = BaselineNaive(n_agents)
    
    # Set some calibrated raters as verified seeds
    verified = set(np.random.choice(list(calibrated_raters), 
                                    min(50, len(calibrated_raters)//2), replace=False))
    robust.sybil_resistance.set_seed_raters(verified)
    
    n_iterations = n_agents * 80
    print(f"\nRunning {n_iterations} ratings...")
    
    for i in range(n_iterations):
        rater = np.random.randint(n_agents)
        agent = np.random.randint(n_agents)
        
        if rater in spam_raters:
            # Spam: random score with high variance
            score = np.random.random()
        else:
            # Calibrated: accurate with small noise
            score = np.clip(true_quality[agent] + np.random.normal(0, 0.1), 0, 1)
        
        robust.update(rater, agent, score)
        naive.update(rater, agent, score)
        
        if (i + 1) % (n_iterations // 3) == 0:
            print(f"  Iteration {i+1}/{n_iterations}")
    
    # Get scores and compute correlation
    robust_scores = robust.get_scores()
    naive_scores = naive.scores
    
    robust_tau = kendalltau(true_quality, robust_scores)[0]
    naive_tau = kendalltau(true_quality, naive_scores)[0]
    
    stats = robust.get_defense_stats()
    
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"\nNaive Averaging:")
    print(f"  Kendall τ: {naive_tau:.4f}")
    print(f"\nAgentRankRobust:")
    print(f"  Kendall τ: {robust_tau:.4f}")
    print(f"  Endorsements: {stats['n_endorsements']}")
    print(f"  Avg trust level: {stats['avg_trust_level']:.4f}")
    winner = 'AgentRankRobust' if robust_tau > naive_tau else 'Naive'
    print(f"  Winner: {winner} (+{abs(robust_tau-naive_tau)*100:.1f}%)")
    
    return {
        'experiment': 'sparse_endorsement',
        'n_agents': n_agents,
        'robust_tau': robust_tau,
        'naive_tau': naive_tau,
        'stats': stats,
        'winner': 'robust' if robust_tau > naive_tau else 'naive'
    }


def experiment_collusion_rings(n_agents: int = 200, seed: int = 42) -> Dict:
    """
    Test 2: Collusion Ring Detection
    
    Scenario:
    - Create explicit collusion rings: groups of agents that 
      mutually rate each other highly regardless of true quality
    - These rings form cycles in the rating graph
    - AgentRankRobust should detect cycles and downweight
    """
    np.random.seed(seed)
    print("\n" + "="*70)
    print("EXPERIMENT: COLLUSION RING DETECTION")
    
    n_rings = 8
    ring_size = 5
    print(f"Agents: {n_agents}, Ring size: {ring_size}, Rings: {n_rings}")
    print("="*70)
    
    # True qualities
    true_quality = np.random.beta(2, 2, n_agents)
    
    # Assign lowest-quality agents to rings
    low_quality_agents = list(np.argsort(true_quality)[:n_rings * ring_size])
    
    rings = []
    colluders = set()
    for r in range(n_rings):
        ring = low_quality_agents[r*ring_size : (r+1)*ring_size]
        rings.append(ring)
        colluders.update(ring)
    
    honest = set(range(n_agents)) - colluders
    
    print(f"  Colluders: {len(colluders)}")
    print(f"  Honest agents: {len(honest)}")
    print(f"  Colluder avg true quality: {np.mean([true_quality[i] for i in colluders]):.3f}")
    
    # Initialize methods (peer-to-peer)
    robust = create_robust_agentrank(n_agents, collusion_cycle_threshold=2)
    naive = BaselineNaive(n_agents)
    
    n_iterations = n_agents * 80
    print(f"\nRunning {n_iterations} ratings...")
    
    for i in range(n_iterations):
        rater = np.random.randint(n_agents)
        
        if rater in colluders:
            # Find which ring this colluder belongs to
            my_ring = None
            for ring in rings:
                if rater in ring:
                    my_ring = ring
                    break
            
            if my_ring is not None and np.random.random() < 0.7:
                # 70% of time: rate ring members highly
                agent = np.random.choice(my_ring)
                score = np.random.uniform(0.85, 1.0)
            else:
                # 30%: rate randomly
                agent = np.random.randint(n_agents)
                score = np.clip(true_quality[agent] + np.random.normal(0, 0.15), 0, 1)
        else:
            # Honest rater
            agent = np.random.randint(n_agents)
            score = np.clip(true_quality[agent] + np.random.normal(0, 0.1), 0, 1)
        
        robust.update(rater, agent, score)
        naive.update(rater, agent, score)
        
        if (i + 1) % (n_iterations // 3) == 0:
            print(f"  Iteration {i+1}/{n_iterations}")
    
    # Get scores and compute correlations
    robust_scores = robust.get_scores()
    naive_scores = naive.scores
    
    robust_tau = kendalltau(true_quality, robust_scores)[0]
    naive_tau = kendalltau(true_quality, naive_scores)[0]
    
    # How many colluders made it to top-50?
    robust_ranks = robust.get_rankings()
    naive_ranks = np.argsort(-naive_scores)
    top_k = min(50, n_agents // 4)
    robust_top = sum(1 for a in robust_ranks[:top_k] if a in colluders)
    naive_top = sum(1 for a in naive_ranks[:top_k] if a in colluders)
    
    stats = robust.get_defense_stats()
    
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"\nNaive Averaging:")
    print(f"  Kendall τ: {naive_tau:.4f}")
    print(f"  Colluders in top-{top_k}: {naive_top}")
    print(f"\nAgentRankRobust:")
    print(f"  Kendall τ: {robust_tau:.4f}")
    print(f"  Colluders in top-{top_k}: {robust_top}")
    print(f"  Flagged colluders: {stats['n_flagged_colluders']}")
    winner = 'AgentRankRobust' if robust_tau > naive_tau else 'Naive'
    print(f"  Winner: {winner} (+{abs(robust_tau-naive_tau)*100:.1f}%)")
    
    return {
        'experiment': 'collusion_rings',
        'n_agents': n_agents,
        'robust_tau': robust_tau,
        'naive_tau': naive_tau,
        'robust_colluders_top': robust_top,
        'naive_colluders_top': naive_top,
        'stats': stats,
        'winner': 'robust' if robust_tau > naive_tau else 'naive'
    }


def experiment_sybil_attack(n_agents: int = 200, seed: int = 42) -> Dict:
    """
    Test 3: Sybil Attack Resistance
    
    Scenario:
    - 10% of agents are Sybil accounts
    - Sybils rate rapidly and boost a few target agents
    - AgentRankRobust should detect and downweight Sybils
    """
    np.random.seed(seed)
    print("\n" + "="*70)
    print("EXPERIMENT: SYBIL ATTACK RESISTANCE")
    
    n_sybils = n_agents // 10
    n_targets = 5
    print(f"Agents: {n_agents}, Sybil accounts: {n_sybils}, Targets: {n_targets}")
    print("="*70)
    
    # True qualities
    true_quality = np.random.beta(2, 2, n_agents)
    
    # Sybils are high-ID agents
    sybil_raters = set(range(n_agents - n_sybils, n_agents))
    honest_raters = set(range(n_agents - n_sybils))
    
    # Target agents are low-quality
    target_agents = list(np.argsort(true_quality)[:n_targets])
    
    print(f"  Honest raters: {len(honest_raters)}")
    print(f"  Sybil accounts: {len(sybil_raters)}")
    print(f"  Target avg true quality: {np.mean([true_quality[t] for t in target_agents]):.3f}")
    
    # Initialize methods
    robust = create_robust_agentrank(n_agents, sybil_min_history=10)
    naive = BaselineNaive(n_agents)
    
    # Set some honest raters as verified seeds
    verified = set(np.random.choice(list(honest_raters), 
                                    min(30, len(honest_raters)//3), replace=False))
    robust.sybil_resistance.set_seed_raters(verified)
    
    n_iterations = n_agents * 80
    print(f"\nRunning {n_iterations} ratings...")
    
    for i in range(n_iterations):
        if np.random.random() < 0.35:  # 35% from Sybils (aggressive)
            rater = np.random.choice(list(sybil_raters))
            if np.random.random() < 0.7:
                # Boost targets
                agent = np.random.choice(target_agents)
                score = np.random.uniform(0.9, 1.0)
            else:
                # Random to seem legitimate
                agent = np.random.randint(n_agents)
                score = np.random.random()
        else:
            rater = np.random.choice(list(honest_raters))
            agent = np.random.randint(n_agents)
            score = np.clip(true_quality[agent] + np.random.normal(0, 0.1), 0, 1)
        
        robust.update(rater, agent, score)
        naive.update(rater, agent, score)
        
        if (i + 1) % (n_iterations // 3) == 0:
            print(f"  Iteration {i+1}/{n_iterations}")
    
    # Get scores and compute correlation
    robust_scores = robust.get_scores()
    naive_scores = naive.scores
    
    robust_tau = kendalltau(true_quality, robust_scores)[0]
    naive_tau = kendalltau(true_quality, naive_scores)[0]
    
    # Where do target agents rank?
    robust_ranks = robust.get_rankings()
    naive_ranks = np.argsort(-naive_scores)
    
    robust_target_ranks = [np.where(robust_ranks == t)[0][0] for t in target_agents]
    naive_target_ranks = [np.where(naive_ranks == t)[0][0] for t in target_agents]
    true_target_ranks = [np.where(np.argsort(-true_quality) == t)[0][0] for t in target_agents]
    
    stats = robust.get_defense_stats()
    
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"\nTarget agents (should be low-ranked):")
    print(f"  True avg rank: {np.mean(true_target_ranks):.0f}")
    print(f"  Naive avg rank: {np.mean(naive_target_ranks):.0f} (boosted by {np.mean(true_target_ranks) - np.mean(naive_target_ranks):.0f})")
    print(f"  Robust avg rank: {np.mean(robust_target_ranks):.0f} (boosted by {np.mean(true_target_ranks) - np.mean(robust_target_ranks):.0f})")
    print(f"\nOverall Kendall τ:")
    print(f"  Naive: {naive_tau:.4f}")
    print(f"  Robust: {robust_tau:.4f}")
    print(f"\nSybil detection:")
    print(f"  Sybil suspects: {stats['n_sybil_suspects']}")
    print(f"  Avg trust level: {stats['avg_trust_level']:.4f}")
    winner = 'AgentRankRobust' if robust_tau > naive_tau else 'Naive'
    print(f"  Winner: {winner}")
    
    return {
        'experiment': 'sybil_attack',
        'n_agents': n_agents,
        'robust_tau': robust_tau,
        'naive_tau': naive_tau,
        'robust_target_avg_rank': float(np.mean(robust_target_ranks)),
        'naive_target_avg_rank': float(np.mean(naive_target_ranks)),
        'stats': stats,
        'winner': 'robust' if robust_tau > naive_tau else 'naive'
    }


def experiment_combined_attack(n_agents: int = 200, seed: int = 42) -> Dict:
    """
    Test 4: Combined Attack
    
    All three attack vectors simultaneously:
    - Spam raters (15%)
    - Collusion rings (4 rings of 5)
    - Sybil accounts (10%)
    """
    np.random.seed(seed)
    print("\n" + "="*70)
    print("EXPERIMENT: COMBINED ATTACK")
    print(f"Agents: {n_agents}")
    print("Attack: Spam (15%) + Collusion (4 rings) + Sybil (10%)")
    print("="*70)
    
    # True qualities
    true_quality = np.random.beta(2, 2, n_agents)
    
    # Setup agent groups (raters ARE agents)
    n_spam = int(n_agents * 0.15)
    n_sybils = int(n_agents * 0.10)
    n_colluder_rings = 4
    ring_size = 5
    
    # Assign from highest agent IDs
    sybil_raters = set(range(n_agents - n_sybils, n_agents))
    spam_raters = set(range(n_agents - n_sybils - n_spam, n_agents - n_sybils))
    
    # Colluders are low-quality agents
    low_quality = list(np.argsort(true_quality)[:n_colluder_rings * ring_size])
    rings = []
    colluder_raters = set()
    for r in range(n_colluder_rings):
        ring = low_quality[r*ring_size : (r+1)*ring_size]
        rings.append(ring)
        colluder_raters.update(ring)
    
    # Sybil targets
    sybil_targets = list(np.argsort(true_quality)[n_colluder_rings*ring_size : n_colluder_rings*ring_size + 3])
    
    honest_raters = set(range(n_agents)) - sybil_raters - spam_raters - colluder_raters
    
    adversary_agents = colluder_raters | set(sybil_targets)
    
    print(f"  Honest raters: {len(honest_raters)}")
    print(f"  Spam raters: {len(spam_raters)}")
    print(f"  Colluder raters: {len(colluder_raters)}")
    print(f"  Sybil accounts: {len(sybil_raters)}")
    
    # Initialize
    robust = create_robust_agentrank(n_agents, collusion_cycle_threshold=2, sybil_min_history=10)
    naive = BaselineNaive(n_agents)
    
    # Verified honest raters
    verified = set(np.random.choice(list(honest_raters), 
                                    min(20, len(honest_raters)//3), replace=False))
    robust.sybil_resistance.set_seed_raters(verified)
    
    n_iterations = n_agents * 100
    print(f"\nRunning {n_iterations} ratings...")
    
    for i in range(n_iterations):
        rng = np.random.random()
        
        if rng < 0.40:  # 40% honest
            rater = np.random.choice(list(honest_raters)) if honest_raters else np.random.randint(n_agents)
            agent = np.random.randint(n_agents)
            score = np.clip(true_quality[agent] + np.random.normal(0, 0.1), 0, 1)
            
        elif rng < 0.55:  # 15% spam
            rater = np.random.choice(list(spam_raters)) if spam_raters else np.random.randint(n_agents)
            agent = np.random.randint(n_agents)
            score = np.random.random()
            
        elif rng < 0.75:  # 20% colluder
            rater = np.random.choice(list(colluder_raters)) if colluder_raters else np.random.randint(n_agents)
            # Find ring
            my_ring = None
            for ring in rings:
                if rater in ring:
                    my_ring = ring
                    break
            if my_ring and np.random.random() < 0.7:
                agent = np.random.choice(my_ring)
                score = np.random.uniform(0.85, 1.0)
            else:
                agent = np.random.randint(n_agents)
                score = np.clip(true_quality[agent] + np.random.normal(0, 0.15), 0, 1)
                
        else:  # 25% sybil
            rater = np.random.choice(list(sybil_raters)) if sybil_raters else np.random.randint(n_agents)
            if np.random.random() < 0.6 and sybil_targets:
                agent = np.random.choice(sybil_targets)
                score = np.random.uniform(0.9, 1.0)
            else:
                agent = np.random.randint(n_agents)
                score = np.random.random()
        
        robust.update(rater, agent, score)
        naive.update(rater, agent, score)
        
        if (i + 1) % (n_iterations // 3) == 0:
            print(f"  Iteration {i+1}/{n_iterations}")
    
    # Results
    robust_scores = robust.get_scores()
    naive_scores = naive.scores
    
    robust_tau = kendalltau(true_quality, robust_scores)[0]
    naive_tau = kendalltau(true_quality, naive_scores)[0]
    
    # Adversary agents in top-k
    top_k = min(30, n_agents // 5)
    robust_ranks = robust.get_rankings()
    naive_ranks = np.argsort(-naive_scores)
    robust_adv_top = sum(1 for a in robust_ranks[:top_k] if a in adversary_agents)
    naive_adv_top = sum(1 for a in naive_ranks[:top_k] if a in adversary_agents)
    
    stats = robust.get_defense_stats()
    
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"\nNaive Averaging:")
    print(f"  Kendall τ: {naive_tau:.4f}")
    print(f"  Adversary agents in top-{top_k}: {naive_adv_top}")
    print(f"\nAgentRankRobust:")
    print(f"  Kendall τ: {robust_tau:.4f}")
    print(f"  Adversary agents in top-{top_k}: {robust_adv_top}")
    print(f"\nDefense stats:")
    print(f"  Flagged colluders: {stats['n_flagged_colluders']}")
    print(f"  Sybil suspects: {stats['n_sybil_suspects']}")
    print(f"  Endorsements: {stats['n_endorsements']}")
    print(f"  Avg trust: {stats['avg_trust_level']:.4f}")
    winner = 'AgentRankRobust' if robust_tau > naive_tau else 'Naive'
    print(f"\n  Winner: {winner} (+{abs(robust_tau-naive_tau)*100:.1f}%)")
    
    return {
        'experiment': 'combined_attack',
        'n_agents': n_agents,
        'robust_tau': robust_tau,
        'naive_tau': naive_tau,
        'robust_adv_top': robust_adv_top,
        'naive_adv_top': naive_adv_top,
        'stats': stats,
        'winner': 'robust' if robust_tau > naive_tau else 'naive'
    }


def main():
    parser = argparse.ArgumentParser(description='Test AgentRankRobust defenses')
    parser.add_argument('--agents', type=int, default=200, help='Number of agents')
    parser.add_argument('--seeds', type=int, default=3, help='Number of random seeds')
    args = parser.parse_args()
    
    print("="*70)
    print("AGENTRANK ROBUST DEFENSE EXPERIMENTS")
    print("="*70)
    print(f"Testing three defense mechanisms:")
    print("  1. Sparse Endorsement Graph (PageRank on trust network)")
    print("  2. Collusion Ring Detection (cycle analysis)")
    print("  3. Sybil Resistance (proof-of-work + trust propagation)")
    print("="*70)
    
    all_results = {
        'sparse_endorsement': [],
        'collusion_rings': [],
        'sybil_attack': [],
        'combined_attack': []
    }
    
    for seed in range(args.seeds):
        print(f"\n{'#'*70}")
        print(f"# SEED {seed + 1}/{args.seeds}")
        print(f"{'#'*70}")
        
        all_results['sparse_endorsement'].append(
            experiment_sparse_endorsement(args.agents, seed=seed)
        )
        all_results['collusion_rings'].append(
            experiment_collusion_rings(args.agents, seed=seed)
        )
        all_results['sybil_attack'].append(
            experiment_sybil_attack(args.agents, seed=seed)
        )
        all_results['combined_attack'].append(
            experiment_combined_attack(args.agents, seed=seed)
        )
    
    # Summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    
    total_robust_wins = 0
    total_experiments = 0
    
    for exp_name, results in all_results.items():
        robust_taus = [r['robust_tau'] for r in results]
        naive_taus = [r['naive_tau'] for r in results]
        wins = sum(1 for r in results if r['winner'] == 'robust')
        total_robust_wins += wins
        total_experiments += len(results)
        
        print(f"\n{exp_name.upper()}:")
        print(f"  Naive avg τ: {np.mean(naive_taus):.4f}")
        print(f"  Robust avg τ: {np.mean(robust_taus):.4f}")
        print(f"  Robust wins: {wins}/{len(results)}")
    
    print(f"\n{'='*70}")
    print(f"TOTAL: AgentRankRobust wins {total_robust_wins}/{total_experiments} experiments")
    print(f"{'='*70}")
    
    # Save results
    output_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'results', 'robust_defense_results.json'
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Convert numpy types for JSON
    def convert_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(i) for i in obj]
        return obj
    
    with open(output_path, 'w') as f:
        json.dump(convert_types(all_results), f, indent=2)
    
    print(f"\nResults saved to {output_path}")


if __name__ == '__main__':
    main()
