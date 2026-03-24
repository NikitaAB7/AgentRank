"""Non-Stationary Drift Experiment - Tests temporal adaptation."""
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


def run_drift_experiment(
    num_agents: int = 1000,
    drift_fraction: float = 0.2,
    iterations: int = 10000,
    checkpoint_interval: int = 500,
    seed: int = 42
) -> Dict[str, Any]:
    """Run non-stationary drift experiment.
    
    Args:
        num_agents: Number of agents
        drift_fraction: Fraction of agents with quality drift
        iterations: Number of iterations
        checkpoint_interval: How often to measure ranking quality
        seed: Random seed
        
    Returns:
        Experiment results
    """
    print(f"\n{'='*60}")
    print(f"NON-STATIONARY DRIFT EXPERIMENT")
    print(f"Agents: {num_agents}, Drifting: {drift_fraction*100:.0f}%")
    print(f"{'='*60}")
    
    # Setup adversarial environment
    gen = AdversarialScoreGenerator(num_agents, seed)
    gen.setup_ground_truth()
    gen.enable_drift(drift_fraction)
    
    stats = gen.get_statistics()
    print(f"\nSetup:")
    print(f"  Drifting agents: {stats['drift']['total_drifting']}")
    print(f"  By type: {stats['drift']['by_type']}")
    
    # Initialize methods
    rng = np.random.default_rng(seed)
    
    methods = {
        'UniformAveraging': UniformAveraging(num_agents),
        'OnlineElo': OnlineElo(num_agents),
        'AgentRank': AgentRankOnline(num_agents, alpha=0.3)
    }
    
    # Track performance over time
    checkpoints = list(range(checkpoint_interval, iterations + 1, checkpoint_interval))
    tau_curves = {name: [] for name in methods}
    
    print(f"\nRunning {iterations} iterations...")
    
    for t in range(iterations):
        # Random pair
        i, j = rng.choice(num_agents, 2, replace=False)
        
        # Get scores at time t (quality may have drifted)
        score_i = gen.get_observed_score(i, t=t)
        score_j = gen.get_observed_score(j, t=t)
        
        # Update methods
        for name, method in methods.items():
            method.update_with_scores(i, j, score_i, score_j)
        
        # Checkpoint
        if (t + 1) in checkpoints:
            true_ranking_now = gen.get_current_true_ranking(t)
            
            for name, method in methods.items():
                pred_ranking = method.get_ranking()
                tau = AdversarialMetrics.kendall_tau(true_ranking_now, pred_ranking)
                tau_curves[name].append(tau)
            
            if (t + 1) % 2000 == 0:
                print(f"  t={t+1}: τ = {tau_curves['AgentRank'][-1]:.4f} (AgentRank)")
    
    # Final results
    true_ranking_final = gen.get_current_true_ranking(iterations)
    true_ranking_initial = gen.get_current_true_ranking(0)
    
    results = {
        'config': {
            'num_agents': num_agents,
            'drift_fraction': drift_fraction,
            'iterations': iterations,
            'checkpoint_interval': checkpoint_interval,
            'seed': seed
        },
        'statistics': stats,
        'checkpoints': checkpoints,
        'methods': {}
    }
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    
    for name, method in methods.items():
        pred_ranking = method.get_ranking()
        
        # Accuracy vs current (drifted) truth
        tau_current = AdversarialMetrics.kendall_tau(true_ranking_final, pred_ranking)
        
        # Accuracy vs initial truth (to see if method "forgot" initial state)
        tau_initial = AdversarialMetrics.kendall_tau(true_ranking_initial, pred_ranking)
        
        # Adaptation metrics
        avg_tau = np.mean(tau_curves[name])
        min_tau = min(tau_curves[name])
        tau_stability = 1 - np.std(tau_curves[name])
        
        results['methods'][name] = {
            'tau_current': tau_current,
            'tau_initial': tau_initial,
            'tau_curve': tau_curves[name],
            'avg_tau': avg_tau,
            'min_tau': min_tau,
            'tau_stability': tau_stability
        }
        
        print(f"\n{name}:")
        print(f"  τ vs current truth: {tau_current:.4f}")
        print(f"  τ vs initial truth: {tau_initial:.4f}")
        print(f"  Average τ over time: {avg_tau:.4f}")
        print(f"  Minimum τ: {min_tau:.4f}")
        print(f"  Stability: {tau_stability:.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run Non-Stationary Drift Experiment")
    parser.add_argument('--agents', type=int, nargs='+', default=[200, 400, 800, 1000])
    parser.add_argument('--fraction', type=float, default=0.2)
    parser.add_argument('--iterations', type=int, default=10000)
    parser.add_argument('--checkpoint', type=int, default=500)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--output', type=str, default='results/drift_results.json')
    
    args = parser.parse_args()
    
    all_results = []
    
    for num_agents in args.agents:
        for seed in range(args.seeds):
            result = run_drift_experiment(
                num_agents=num_agents,
                drift_fraction=args.fraction,
                iterations=args.iterations,
                checkpoint_interval=args.checkpoint,
                seed=seed
            )
            all_results.append(result)
    
    # Save results
    output_path = Path(__file__).parent.parent / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'experiment': 'non_stationary_drift',
            'results': all_results
        }, f, indent=2, default=str)
    
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
