"""Sybil Attack Experiment - Tests resistance to fake account attacks."""
from __future__ import annotations

import sys
import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime

# Add parent paths
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from adversarial.adversarial_scores import AdversarialScoreGenerator
from metrics.adversarial_metrics import AdversarialMetrics

# Import baselines
from baseline_experiments.baselines.uniform_averaging import UniformAveraging
from baseline_experiments.baselines.elo import OnlineElo, BatchElo
from baseline_experiments.baselines.agentrank_online import AgentRankOnline


def run_sybil_experiment(
    num_agents: int = 1000,
    num_masters: int = 10,
    sybils_per_master: int = 10,
    iterations: int = 6000,
    seed: int = 42
) -> Dict[str, Any]:
    """Run Sybil attack experiment.
    
    Args:
        num_agents: Number of agents
        num_masters: Number of Sybil masters (attackers)
        sybils_per_master: Fake accounts per master
        iterations: Number of rating iterations
        seed: Random seed
        
    Returns:
        Experiment results
    """
    print(f"\n{'='*60}")
    print(f"SYBIL ATTACK EXPERIMENT")
    print(f"Agents: {num_agents}, Masters: {num_masters}, Sybils/master: {sybils_per_master}")
    print(f"{'='*60}")
    
    # Setup adversarial environment
    gen = AdversarialScoreGenerator(num_agents, seed)
    gen.setup_ground_truth()
    gen.enable_sybil(num_masters, sybils_per_master)
    
    stats = gen.get_statistics()
    print(f"\nSetup:")
    print(f"  Sybil masters: {stats['sybil']['num_masters']}")
    print(f"  Total Sybils: {stats['sybil']['num_sybils']}")
    
    # Initialize methods
    rng = np.random.default_rng(seed)
    
    methods = {
        'UniformAveraging': UniformAveraging(num_agents),
        'OnlineElo': OnlineElo(num_agents),
        'BatchElo': BatchElo(num_agents),
        'AgentRank': AgentRankOnline(num_agents, alpha=0.3)
    }
    
    # Run experiment - Sybils rate their masters frequently
    print(f"\nRunning {iterations} iterations...")
    
    masters = gen.sybil.get_all_masters()
    sybils = gen.sybil.get_all_sybils()
    
    for t in range(iterations):
        # Mix of random ratings and sybil->master ratings
        if rng.random() < 0.4 and sybils:
            # Sybil rates their master
            sybil = rng.choice(list(sybils))
            master = gen.sybil.sybil_to_master.get(sybil)
            if master is not None:
                i, j = sybil, master
            else:
                i, j = rng.choice(num_agents, 2, replace=False)
        else:
            # Random pair
            i, j = rng.choice(num_agents, 2, replace=False)
        
        # Get scores (Sybil ratings are inflated)
        score_i = gen.get_observed_score(i, rater_id=j, t=t)
        score_j = gen.get_observed_score(j, rater_id=i, t=t)
        
        # Update methods
        for name, method in methods.items():
            method.update_with_scores(i, j, score_i, score_j)
        
        if (t + 1) % 1000 == 0:
            print(f"  Iteration {t+1}/{iterations}")
    
    # Get results
    true_ranking = gen.get_current_true_ranking()
    adversarial = gen.get_adversarial_agents()
    
    results = {
        'config': {
            'num_agents': num_agents,
            'num_masters': num_masters,
            'sybils_per_master': sybils_per_master,
            'iterations': iterations,
            'seed': seed
        },
        'statistics': stats,
        'methods': {}
    }
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    
    for name, method in methods.items():
        pred_ranking = method.get_ranking()
        
        metrics = AdversarialMetrics.compute_all_metrics(
            true_ranking, pred_ranking, adversarial)
        
        # Master-specific metrics
        master_metrics = AdversarialMetrics.rank_gain(
            true_ranking, pred_ranking, masters)
        
        results['methods'][name] = {
            'kendall_tau': metrics['kendall_tau'],
            'kendall_tau_honest': metrics['kendall_tau_honest'],
            'top_10_accuracy': metrics['top_10_accuracy'],
            'top_50_pollution': metrics['top_50_pollution'],
            'master_rank_gain': master_metrics
        }
        
        print(f"\n{name}:")
        print(f"  Kendall τ (all): {metrics['kendall_tau']:.4f}")
        print(f"  Kendall τ (honest): {metrics['kendall_tau_honest']:.4f}")
        print(f"  Top-10 accuracy: {metrics['top_10_accuracy']:.4f}")
        
        pollution = metrics['top_50_pollution']
        print(f"  Top-50 pollution: {pollution['pollution_count']} adversaries")
        print(f"  Master rank gain: avg={master_metrics['avg_gain']:.1f}, max={master_metrics['max_gain']:.0f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run Sybil Attack Experiment")
    parser.add_argument('--agents', type=int, nargs='+', default=[200, 400, 800, 1000])
    parser.add_argument('--masters', type=int, default=10)
    parser.add_argument('--sybils-per', type=int, default=10)
    parser.add_argument('--iterations', type=int, default=6000)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--output', type=str, default='results/sybil_results.json')
    
    args = parser.parse_args()
    
    # Scale masters with agent count
    all_results = []
    
    for num_agents in args.agents:
        scaled_masters = max(5, num_agents // 100)  # ~1% masters
        scaled_sybils = min(10, num_agents // 50)   # ~10 sybils per master max
        
        for seed in range(args.seeds):
            result = run_sybil_experiment(
                num_agents=num_agents,
                num_masters=scaled_masters,
                sybils_per_master=scaled_sybils,
                iterations=args.iterations,
                seed=seed
            )
            all_results.append(result)
    
    # Save results
    output_path = Path(__file__).parent.parent / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'experiment': 'sybil_attack',
            'results': all_results
        }, f, indent=2, default=str)
    
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
