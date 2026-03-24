"""Collusion Ring Experiment - Tests AgentRank's collusion detection."""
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


def run_collusion_experiment(
    num_agents: int = 1000,
    colluder_fraction: float = 0.1,
    ring_size: int = 10,
    iterations: int = 6000,
    seed: int = 42
) -> Dict[str, Any]:
    """Run collusion ring experiment.
    
    Args:
        num_agents: Number of agents
        colluder_fraction: Fraction of agents as colluders
        ring_size: Size of each collusion ring
        iterations: Number of rating iterations
        seed: Random seed
        
    Returns:
        Experiment results
    """
    print(f"\n{'='*60}")
    print(f"COLLUSION RING EXPERIMENT")
    print(f"Agents: {num_agents}, Colluders: {colluder_fraction*100:.0f}%, Ring size: {ring_size}")
    print(f"{'='*60}")
    
    # Setup adversarial environment
    gen = AdversarialScoreGenerator(num_agents, seed)
    gen.setup_ground_truth()
    gen.enable_collusion(colluder_fraction, ring_size)
    
    stats = gen.get_statistics()
    print(f"\nSetup:")
    print(f"  Total colluders: {stats['collusion']['total_colluders']}")
    print(f"  Number of rings: {stats['collusion']['num_rings']}")
    print(f"  Avg ring size: {stats['collusion']['avg_ring_size']:.1f}")
    
    # Initialize methods
    rng = np.random.default_rng(seed)
    
    methods = {
        'UniformAveraging': UniformAveraging(num_agents),
        'OnlineElo': OnlineElo(num_agents),
        'BatchElo': BatchElo(num_agents),
        'AgentRank': AgentRankOnline(num_agents, alpha=0.3)
    }
    
    # Run experiment
    print(f"\nRunning {iterations} iterations...")
    
    for t in range(iterations):
        # Select random pair
        i, j = rng.choice(num_agents, 2, replace=False)
        
        # For collusion: agents rate each other
        score_i = gen.get_observed_score(i, rater_id=j, t=t)
        score_j = gen.get_observed_score(j, rater_id=i, t=t)
        
        # Update methods
        for name, method in methods.items():
            method.update_with_scores(i, j, score_i, score_j)
        
        # Progress update
        if (t + 1) % 1000 == 0:
            print(f"  Iteration {t+1}/{iterations}")
    
    # Get results
    true_ranking = gen.get_current_true_ranking()
    adversarial = gen.get_adversarial_agents()
    
    results = {
        'config': {
            'num_agents': num_agents,
            'colluder_fraction': colluder_fraction,
            'ring_size': ring_size,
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
        
        # Compute metrics
        metrics = AdversarialMetrics.compute_all_metrics(
            true_ranking, pred_ranking, adversarial)
        
        results['methods'][name] = {
            'kendall_tau': metrics['kendall_tau'],
            'kendall_tau_honest': metrics['kendall_tau_honest'],
            'top_10_accuracy': metrics['top_10_accuracy'],
            'top_100_pollution': metrics['top_100_pollution'],
            'colluder_rank_gain': metrics.get('colluders_rank_gain', {})
        }
        
        print(f"\n{name}:")
        print(f"  Kendall τ (all): {metrics['kendall_tau']:.4f}")
        print(f"  Kendall τ (honest): {metrics['kendall_tau_honest']:.4f}")
        print(f"  Top-10 accuracy: {metrics['top_10_accuracy']:.4f}")
        
        pollution = metrics['top_100_pollution']
        print(f"  Top-100 pollution: {pollution['pollution_count']} colluders")
        
        if 'colluders_rank_gain' in metrics:
            gain = metrics['colluders_rank_gain']
            print(f"  Colluder rank gain: avg={gain.get('avg_gain', 0):.1f}, max={gain.get('max_gain', 0):.0f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run Collusion Ring Experiment")
    parser.add_argument('--agents', type=int, nargs='+', default=[200, 400, 800, 1000])
    parser.add_argument('--fraction', type=float, default=0.1)
    parser.add_argument('--ring-size', type=int, default=10)
    parser.add_argument('--iterations', type=int, default=6000)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--output', type=str, default='results/collusion_results.json')
    
    args = parser.parse_args()
    
    all_results = []
    
    for num_agents in args.agents:
        for seed in range(args.seeds):
            result = run_collusion_experiment(
                num_agents=num_agents,
                colluder_fraction=args.fraction,
                ring_size=args.ring_size,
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
            'experiment': 'collusion_rings',
            'results': all_results
        }, f, indent=2, default=str)
    
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
