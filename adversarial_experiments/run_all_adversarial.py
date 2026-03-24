"""Run All Adversarial Experiments - Master runner script."""
from __future__ import annotations

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any

# Add paths
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.run_collusion_exp import run_collusion_experiment
from experiments.run_manipulation_exp import run_manipulation_experiment
from experiments.run_sybil_exp import run_sybil_experiment
from experiments.run_drift_exp import run_drift_experiment
from experiments.run_targeting_exp import run_targeting_experiment
from experiments.run_mixed_exp import run_mixed_experiment


def run_all_experiments(
    agent_counts: List[int] = [200, 400, 800, 1000],
    seeds: int = 3,
    output_dir: str = 'results'
) -> Dict[str, Any]:
    """Run all adversarial experiments.
    
    Args:
        agent_counts: List of agent counts to test
        seeds: Number of random seeds per config
        output_dir: Directory for results
        
    Returns:
        Combined results
    """
    print("=" * 70)
    print("ADVERSARIAL EXPERIMENTS SUITE")
    print("=" * 70)
    print(f"Agent counts: {agent_counts}")
    print(f"Seeds per config: {seeds}")
    print(f"Total experiments: {len(agent_counts) * seeds * 6}")
    print("=" * 70)
    
    all_results = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'agent_counts': agent_counts,
            'seeds': seeds
        },
        'experiments': {}
    }
    
    # 1. Collusion Rings
    print("\n" + "=" * 70)
    print("EXPERIMENT 1/6: COLLUSION RINGS")
    print("=" * 70)
    
    collusion_results = []
    for num_agents in agent_counts:
        for seed in range(seeds):
            result = run_collusion_experiment(
                num_agents=num_agents,
                colluder_fraction=0.1,
                ring_size=10,
                iterations=6000,
                seed=seed
            )
            collusion_results.append(result)
    all_results['experiments']['collusion'] = collusion_results
    
    # 2. Score Manipulation
    print("\n" + "=" * 70)
    print("EXPERIMENT 2/6: SCORE MANIPULATION")
    print("=" * 70)
    
    manipulation_results = []
    for num_agents in agent_counts:
        for seed in range(seeds):
            result = run_manipulation_experiment(
                num_agents=num_agents,
                manipulator_fraction=0.05,
                accomplices_per=3,
                iterations=6000,
                seed=seed
            )
            manipulation_results.append(result)
    all_results['experiments']['manipulation'] = manipulation_results
    
    # 3. Sybil Attack
    print("\n" + "=" * 70)
    print("EXPERIMENT 3/6: SYBIL ATTACK")
    print("=" * 70)
    
    sybil_results = []
    for num_agents in agent_counts:
        scaled_masters = max(5, num_agents // 100)
        scaled_sybils = min(10, num_agents // 50)
        
        for seed in range(seeds):
            result = run_sybil_experiment(
                num_agents=num_agents,
                num_masters=scaled_masters,
                sybils_per_master=scaled_sybils,
                iterations=6000,
                seed=seed
            )
            sybil_results.append(result)
    all_results['experiments']['sybil'] = sybil_results
    
    # 4. Non-Stationary Drift
    print("\n" + "=" * 70)
    print("EXPERIMENT 4/6: NON-STATIONARY DRIFT")
    print("=" * 70)
    
    drift_results = []
    for num_agents in agent_counts:
        for seed in range(seeds):
            result = run_drift_experiment(
                num_agents=num_agents,
                drift_fraction=0.2,
                iterations=10000,
                checkpoint_interval=500,
                seed=seed
            )
            drift_results.append(result)
    all_results['experiments']['drift'] = drift_results
    
    # 5. Strategic Targeting
    print("\n" + "=" * 70)
    print("EXPERIMENT 5/6: STRATEGIC TARGETING")
    print("=" * 70)
    
    targeting_results = []
    for num_agents in agent_counts:
        for seed in range(seeds):
            result = run_targeting_experiment(
                num_agents=num_agents,
                strategic_fraction=0.05,
                iterations=6000,
                seed=seed
            )
            targeting_results.append(result)
    all_results['experiments']['targeting'] = targeting_results
    
    # 6. Mixed Adversarial
    print("\n" + "=" * 70)
    print("EXPERIMENT 6/6: MIXED ADVERSARIAL")
    print("=" * 70)
    
    mixed_results = []
    for num_agents in agent_counts:
        for seed in range(seeds):
            result = run_mixed_experiment(
                num_agents=num_agents,
                iterations=8000,
                seed=seed
            )
            mixed_results.append(result)
    all_results['experiments']['mixed'] = mixed_results
    
    # Save combined results
    output_path = Path(__file__).parent / output_dir / 'all_adversarial_results.json'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    for exp_name, results in all_results['experiments'].items():
        print(f"\n{exp_name.upper()}:")
        
        # Average across all runs
        method_taus = {}
        for result in results:
            for method, metrics in result['methods'].items():
                if method not in method_taus:
                    method_taus[method] = []
                method_taus[method].append(metrics.get('kendall_tau', 0))
        
        for method, taus in method_taus.items():
            avg_tau = sum(taus) / len(taus)
            print(f"  {method}: avg τ = {avg_tau:.4f}")
    
    print(f"\nResults saved to {output_path}")
    
    return all_results


def main():
    parser = argparse.ArgumentParser(description="Run All Adversarial Experiments")
    parser.add_argument('--agents', type=int, nargs='+', default=[200, 400, 800, 1000])
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--output', type=str, default='results')
    
    args = parser.parse_args()
    
    run_all_experiments(
        agent_counts=args.agents,
        seeds=args.seeds,
        output_dir=args.output
    )


if __name__ == "__main__":
    main()
