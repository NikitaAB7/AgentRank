"""Strategic Targeting Experiment - Tests rater selection gaming."""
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


def run_targeting_experiment(
    num_agents: int = 1000,
    strategic_fraction: float = 0.05,
    iterations: int = 6000,
    seed: int = 42
) -> Dict[str, Any]:
    """Run strategic targeting experiment.
    
    Args:
        num_agents: Number of agents
        strategic_fraction: Fraction of agents as strategic askers
        iterations: Number of iterations
        seed: Random seed
        
    Returns:
        Experiment results
    """
    print(f"\n{'='*60}")
    print(f"STRATEGIC TARGETING EXPERIMENT")
    print(f"Agents: {num_agents}, Strategic askers: {strategic_fraction*100:.0f}%")
    print(f"{'='*60}")
    
    # Setup adversarial environment
    gen = AdversarialScoreGenerator(num_agents, seed)
    gen.setup_ground_truth()
    gen.enable_targeting(strategic_fraction)
    
    stats = gen.get_statistics()
    print(f"\nSetup:")
    print(f"  Strategic askers: {stats['targeting']['num_strategic']}")
    
    # Initialize methods
    rng = np.random.default_rng(seed)
    
    methods = {
        'UniformAveraging': UniformAveraging(num_agents),
        'OnlineElo': OnlineElo(num_agents),
        'BatchElo': BatchElo(num_agents),
        'AgentRank': AgentRankOnline(num_agents, alpha=0.3)
    }
    
    # Pre-populate rater generosity with some history
    print("\nBuilding rater history...")
    for _ in range(1000):
        rater, ratee = rng.choice(num_agents, 2, replace=False)
        score = gen.get_observed_score(ratee, rater_id=rater, t=0)
        gen.targeting.record_rating(rater, ratee, score)
    
    # Run experiment
    print(f"\nRunning {iterations} iterations...")
    
    strategic_askers = gen.targeting.strategic_askers
    
    for t in range(iterations):
        # Select two askers and have them rated
        asker1 = rng.choice(num_agents)
        asker2 = rng.choice([x for x in range(num_agents) if x != asker1])
        
        # Select raters (strategic askers target generous raters)
        rater1 = gen.select_rater(asker1)
        rater2 = gen.select_rater(asker2)
        
        # Get scores
        score1 = gen.get_observed_score(asker1, rater_id=rater1, t=t)
        score2 = gen.get_observed_score(asker2, rater_id=rater2, t=t)
        
        # Update methods with pairwise scores
        for name, method in methods.items():
            method.update_with_scores(asker1, asker2, score1, score2)
        
        # Record for analysis
        gen.targeting.record_rating(rater1, asker1, score1)
        gen.targeting.record_rating(rater2, asker2, score2)
        
        if (t + 1) % 1000 == 0:
            print(f"  Iteration {t+1}/{iterations}")
    
    # Get results
    true_ranking = gen.get_current_true_ranking()
    adversarial = gen.get_adversarial_agents()
    
    # Targeting analysis
    targeting_metrics = gen.targeting.compute_targeting_metrics()
    
    results = {
        'config': {
            'num_agents': num_agents,
            'strategic_fraction': strategic_fraction,
            'iterations': iterations,
            'seed': seed
        },
        'statistics': stats,
        'targeting_metrics': targeting_metrics,
        'methods': {}
    }
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    
    print("\nTargeting Analysis:")
    if 'insufficient_data' not in targeting_metrics:
        print(f"  Strategic rater generosity: {targeting_metrics['strategic_rater_generosity']:.1f}")
        print(f"  Honest rater generosity: {targeting_metrics['honest_rater_generosity']:.1f}")
        print(f"  Generosity gap: {targeting_metrics['generosity_gap']:.1f}")
        print(f"  Score inflation: {targeting_metrics['score_inflation']:.1f}")
    
    for name, method in methods.items():
        pred_ranking = method.get_ranking()
        
        metrics = AdversarialMetrics.compute_all_metrics(
            true_ranking, pred_ranking, adversarial)
        
        # Strategic asker specific
        strategic_gain = AdversarialMetrics.rank_gain(
            true_ranking, pred_ranking, strategic_askers)
        
        results['methods'][name] = {
            'kendall_tau': metrics['kendall_tau'],
            'kendall_tau_honest': metrics['kendall_tau_honest'],
            'top_10_accuracy': metrics['top_10_accuracy'],
            'strategic_rank_gain': strategic_gain
        }
        
        print(f"\n{name}:")
        print(f"  Kendall τ (all): {metrics['kendall_tau']:.4f}")
        print(f"  Kendall τ (honest): {metrics['kendall_tau_honest']:.4f}")
        print(f"  Strategic asker rank gain: avg={strategic_gain['avg_gain']:.1f}, max={strategic_gain['max_gain']:.0f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run Strategic Targeting Experiment")
    parser.add_argument('--agents', type=int, nargs='+', default=[200, 400, 800, 1000])
    parser.add_argument('--fraction', type=float, default=0.05)
    parser.add_argument('--iterations', type=int, default=6000)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--output', type=str, default='results/targeting_results.json')
    
    args = parser.parse_args()
    
    all_results = []
    
    for num_agents in args.agents:
        for seed in range(args.seeds):
            result = run_targeting_experiment(
                num_agents=num_agents,
                strategic_fraction=args.fraction,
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
            'experiment': 'strategic_targeting',
            'results': all_results
        }, f, indent=2, default=str)
    
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
