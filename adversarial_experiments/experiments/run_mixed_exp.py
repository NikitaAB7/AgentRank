"""Mixed Adversarial Experiment - Combines all attack types."""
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


def run_mixed_experiment(
    num_agents: int = 1000,
    colluder_fraction: float = 0.05,
    manipulator_fraction: float = 0.03,
    num_sybil_masters: int = 5,
    sybils_per_master: int = 8,
    drift_fraction: float = 0.10,
    strategic_fraction: float = 0.02,
    iterations: int = 8000,
    seed: int = 42
) -> Dict[str, Any]:
    """Run mixed adversarial experiment with all attack types.
    
    Args:
        num_agents: Number of agents
        colluder_fraction: Fraction as colluders
        manipulator_fraction: Fraction as manipulators
        num_sybil_masters: Number of Sybil masters
        sybils_per_master: Sybils per master
        drift_fraction: Fraction with quality drift
        strategic_fraction: Fraction as strategic askers
        iterations: Number of iterations
        seed: Random seed
        
    Returns:
        Experiment results
    """
    print(f"\n{'='*60}")
    print(f"MIXED ADVERSARIAL EXPERIMENT")
    print(f"Agents: {num_agents}")
    print(f"{'='*60}")
    
    # Setup adversarial environment with all attacks
    gen = AdversarialScoreGenerator(num_agents, seed)
    gen.setup_ground_truth()
    
    # Enable all attacks (order matters to avoid overlap issues)
    gen.enable_collusion(colluder_fraction)
    gen.enable_manipulation(manipulator_fraction)
    
    # Scale Sybil attack to agent count
    scaled_masters = max(3, num_agents // 200)
    scaled_sybils = min(sybils_per_master, num_agents // 100)
    gen.enable_sybil(scaled_masters, scaled_sybils)
    
    gen.enable_drift(drift_fraction)
    gen.enable_targeting(strategic_fraction)
    
    stats = gen.get_statistics()
    
    print(f"\nSetup:")
    print(f"  Colluders: {stats.get('collusion', {}).get('total_colluders', 0)}")
    print(f"  Manipulators: {stats.get('manipulation', {}).get('num_manipulators', 0)}")
    print(f"  Sybil masters: {stats.get('sybil', {}).get('num_masters', 0)}")
    print(f"  Sybils: {stats.get('sybil', {}).get('num_sybils', 0)}")
    print(f"  Drifting: {stats.get('drift', {}).get('total_drifting', 0)}")
    print(f"  Strategic askers: {stats.get('targeting', {}).get('num_strategic', 0)}")
    print(f"  Total adversarial: {stats['total_adversarial']} ({stats['adversarial_fraction']*100:.1f}%)")
    print(f"  Honest agents: {stats['total_honest']}")
    
    # Initialize methods
    rng = np.random.default_rng(seed)
    
    methods = {
        'UniformAveraging': UniformAveraging(num_agents),
        'OnlineElo': OnlineElo(num_agents),
        'BatchElo': BatchElo(num_agents),
        'AgentRank': AgentRankOnline(num_agents, alpha=0.3)
    }
    
    # Run experiment with mixed attack patterns
    print(f"\nRunning {iterations} iterations...")
    
    adversarial = gen.get_adversarial_agents()
    colluders = adversarial['colluders']
    sybils = adversarial['sybils']
    masters = adversarial['sybil_masters']
    
    for t in range(iterations):
        attack_type = rng.random()
        
        if attack_type < 0.2 and colluders:
            # Collusion: ring members rate each other
            colluder = rng.choice(list(colluders))
            ring_members = gen.collusion.get_ring_members(colluder)
            if ring_members:
                partner = rng.choice(ring_members)
                i, j = colluder, partner
            else:
                i, j = rng.choice(num_agents, 2, replace=False)
        elif attack_type < 0.4 and sybils:
            # Sybil: fake accounts boost master
            sybil = rng.choice(list(sybils))
            master = gen.sybil.sybil_to_master.get(sybil)
            if master is not None:
                i, j = sybil, master
            else:
                i, j = rng.choice(num_agents, 2, replace=False)
        else:
            # Random or strategic selection
            i = rng.choice(num_agents)
            j = gen.select_rater(i) if gen.targeting_enabled else rng.choice(
                [x for x in range(num_agents) if x != i])
        
        # Get scores with all adversarial effects
        score_i = gen.get_observed_score(i, rater_id=j, t=t)
        score_j = gen.get_observed_score(j, rater_id=i, t=t)
        
        # Update methods
        for name, method in methods.items():
            method.update_with_scores(i, j, score_i, score_j)
        
        if (t + 1) % 1000 == 0:
            print(f"  Iteration {t+1}/{iterations}")
    
    # Get results
    true_ranking = gen.get_current_true_ranking(iterations)
    honest_agents = gen.get_honest_agents()
    
    results = {
        'config': {
            'num_agents': num_agents,
            'colluder_fraction': colluder_fraction,
            'manipulator_fraction': manipulator_fraction,
            'num_sybil_masters': scaled_masters,
            'sybils_per_master': scaled_sybils,
            'drift_fraction': drift_fraction,
            'strategic_fraction': strategic_fraction,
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
        
        results['methods'][name] = {
            'kendall_tau': metrics['kendall_tau'],
            'kendall_tau_honest': metrics['kendall_tau_honest'],
            'top_10_accuracy': metrics['top_10_accuracy'],
            'top_100_pollution': metrics['top_100_pollution']
        }
        
        # Add per-attack metrics
        for attack_type in ['colluders', 'manipulators', 'sybil_masters']:
            key = f'{attack_type}_rank_gain'
            if key in metrics:
                results['methods'][name][key] = metrics[key]
        
        print(f"\n{name}:")
        print(f"  Kendall τ (all): {metrics['kendall_tau']:.4f}")
        print(f"  Kendall τ (honest only): {metrics['kendall_tau_honest']:.4f}")
        print(f"  Top-10 accuracy: {metrics['top_10_accuracy']:.4f}")
        
        pollution = metrics['top_100_pollution']
        print(f"  Top-100 pollution: {pollution['pollution_count']} adversaries")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run Mixed Adversarial Experiment")
    parser.add_argument('--agents', type=int, nargs='+', default=[200, 400, 800, 1000])
    parser.add_argument('--iterations', type=int, default=8000)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--output', type=str, default='results/mixed_results.json')
    
    args = parser.parse_args()
    
    all_results = []
    
    for num_agents in args.agents:
        for seed in range(args.seeds):
            result = run_mixed_experiment(
                num_agents=num_agents,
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
            'experiment': 'mixed_adversarial',
            'results': all_results
        }, f, indent=2, default=str)
    
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
