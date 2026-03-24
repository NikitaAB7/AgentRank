"""Master runner for all small-scale experiments."""
from __future__ import annotations

import sys
from pathlib import Path
import json
import argparse
from datetime import datetime

# Add paths
sys.path.insert(0, str(Path(__file__).parent))

from run_baseline_comparison import run_baseline_comparison
from run_adversarial_robustness import run_adversarial_robustness
from run_peer_rating import run_peer_rating_experiment


def run_all_small_experiments(
    num_agents: int = 100,
    num_interactions: int = 2000,
    num_seeds: int = 3,
    output_dir: str = 'results'
) -> dict:
    """Run all small-scale experiments.
    
    Args:
        num_agents: Number of agents
        num_interactions: Interactions per seed
        num_seeds: Number of random seeds
        output_dir: Output directory for results
        
    Returns:
        Combined results
    """
    print("\n" + "=" * 80)
    print("SMALL-SCALE AGENTRANK IMPROVEMENT EXPERIMENTS")
    print("=" * 80)
    print(f"Configuration:")
    print(f"  Agents: {num_agents}")
    print(f"  Interactions: {num_interactions}")
    print(f"  Seeds: {num_seeds}")
    print(f"  Output dir: {output_dir}")
    print("=" * 80)
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'num_agents': num_agents,
            'num_interactions': num_interactions,
            'num_seeds': num_seeds
        },
        'experiments': {}
    }
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 1. Baseline Comparison
    print("\n" + "=" * 80)
    print("EXPERIMENT 1/3: BASELINE COMPARISON")
    print("=" * 80)
    
    try:
        baseline_results = run_baseline_comparison(
            num_agents=num_agents,
            num_interactions=num_interactions,
            num_seeds=num_seeds
        )
        results['experiments']['baseline_comparison'] = baseline_results
        
        with open(output_path / 'baseline_comparison.json', 'w') as f:
            json.dump(baseline_results, f, indent=2)
        print("✓ Baseline comparison completed")
    except Exception as e:
        print(f"✗ Baseline comparison failed: {str(e)}")
        results['experiments']['baseline_comparison'] = {'error': str(e)}
    
    # 2. Adversarial Robustness
    print("\n" + "=" * 80)
    print("EXPERIMENT 2/3: ADVERSARIAL ROBUSTNESS")
    print("=" * 80)
    
    try:
        adversarial_results = run_adversarial_robustness(
            num_agents=num_agents,
            num_interactions=num_interactions,
            num_seeds=num_seeds
        )
        results['experiments']['adversarial_robustness'] = adversarial_results
        
        with open(output_path / 'adversarial_robustness.json', 'w') as f:
            json.dump(adversarial_results, f, indent=2)
        print("✓ Adversarial robustness completed")
    except Exception as e:
        print(f"✗ Adversarial robustness failed: {str(e)}")
        results['experiments']['adversarial_robustness'] = {'error': str(e)}
    
    # 3. Peer Rating
    print("\n" + "=" * 80)
    print("EXPERIMENT 3/3: PEER RATING")
    print("=" * 80)
    
    try:
        peer_results = run_peer_rating_experiment(
            num_agents=num_agents,
            num_interactions=num_interactions,
            num_seeds=num_seeds
        )
        results['experiments']['peer_rating'] = peer_results
        
        with open(output_path / 'peer_rating.json', 'w') as f:
            json.dump(peer_results, f, indent=2)
        print("✓ Peer rating experiment completed")
    except Exception as e:
        print(f"✗ Peer rating experiment failed: {str(e)}")
        results['experiments']['peer_rating'] = {'error': str(e)}
    
    # Save combined results
    with open(output_path / 'all_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Generate summary report
    print("\n" + "=" * 80)
    print("SUMMARY REPORT")
    print("=" * 80)
    
    summary = generate_summary_report(results)
    
    with open(output_path / 'summary.txt', 'w', encoding='utf-8') as f:
        f.write(summary)
    
    print(summary)
    
    return results


def generate_summary_report(results: dict) -> str:
    """Generate text summary of results.
    
    Args:
        results: Combined results from all experiments
        
    Returns:
        Formatted summary text
    """
    report = []
    report.append("=" * 80)
    report.append("IMPROVED AGENTRANK - SMALL-SCALE EXPERIMENTS SUMMARY")
    report.append("=" * 80)
    report.append("")
    
    report.append(f"Timestamp: {results['timestamp']}")
    report.append(f"Config: {results['config']['num_agents']} agents, "
                  f"{results['config']['num_interactions']} interactions, "
                  f"{results['config']['num_seeds']} seeds")
    report.append("")
    
    # Baseline Comparison Results
    if 'baseline_comparison' in results['experiments']:
        baseline = results['experiments']['baseline_comparison']
        if 'methods' in baseline:
            report.append("=" * 80)
            report.append("1. BASELINE COMPARISON - Kendall-τ Scores")
            report.append("=" * 80)
            
            for method in ['uniform_averaging_tau', 'elo_tau', 'alpha_rank_tau', 'agentrank_improved_tau']:
                if method in baseline['methods']:
                    data = baseline['methods'][method]
                    report.append(f"{method:.<50} {data['mean']:.4f} ± {data['std']:.4f}")
            
            report.append("")
            # Find best method
            best_method = max(
                [(m, baseline['methods'][m]['mean']) for m in baseline['methods']],
                key=lambda x: x[1]
            )
            report.append(f"BEST: {best_method[0]} ({best_method[1]:.4f})")
        else:
            report.append("Baseline comparison: ERROR")
            if 'error' in baseline:
                report.append(f"  {baseline['error']}")
        report.append("")
    
    # Adversarial Robustness Results
    if 'adversarial_robustness' in results['experiments']:
        adversarial = results['experiments']['adversarial_robustness']
        if 'collusion_kendall_tau' in adversarial:
            report.append("=" * 80)
            report.append("2. ADVERSARIAL ROBUSTNESS")
            report.append("=" * 80)
            
            for attack in ['collusion', 'sybil']:
                report.append(f"\n{attack.upper()} ATTACK:")
                for metric in ['kendall_tau', 'purity']:
                    key = f"{attack}_{metric}"
                    if key in adversarial:
                        data = adversarial[key]
                        report.append(f"  {metric:.<40} {data['mean']:.4f} ± {data['std']:.4f}")
        else:
            report.append("Adversarial robustness: ERROR")
            if 'error' in adversarial:
                report.append(f"  {adversarial['error']}")
        report.append("")
    
    # Peer Rating Results
    if 'peer_rating' in results['experiments']:
        peer = results['experiments']['peer_rating']
        if any(k.startswith('coverage_') and k.endswith('_tau') for k in peer):
            report.append("=" * 80)
            report.append("3. PEER RATING - Impact of Coverage")
            report.append("=" * 80)
            
            coverages = [0.0, 0.25, 0.5, 0.75, 1.0]
            for coverage in coverages:
                key = f"coverage_{coverage}_tau"
                if key in peer:
                    data = peer[key]
                    report.append(f"Coverage {coverage:.0%}:  τ = {data['mean']:.4f} ± {data['std']:.4f}")
        else:
            report.append("Peer rating: ERROR")
            if 'error' in peer:
                report.append(f"  {peer['error']}")
        report.append("")
    
    report.append("=" * 80)
    report.append("KEY IMPROVEMENTS TESTED:")
    report.append("=" * 80)
    report.append("1. Sparse Endorsement Graph + Rater Trust Weighting")
    report.append("   - Builds trust network among raters based on inter-rater agreement")
    report.append("   - Creates sparse endorsement graph (only strong agreements)")
    report.append("   - Computes PageRank on rater network")
    report.append("   - Weights agent ratings by rater credibility")
    report.append("   - Sybil-resistant: new agents have 0 initial trust")
    report.append("")
    report.append("2. Adaptive Weighting for Mutual Ratings")
    report.append("   - Dynamic weighting based on rating availability & rater trust")
    report.append("   - Higher trust → higher mutual rating weight (0.7 vs 0.5)")
    report.append("   - Separates answer quality (responder credibility) from question quality")
    report.append("   - Amplifies correctness signal (exponent=2.0)")
    report.append("   - Recency decay (newer ratings weighted higher)")
    report.append("")
    
    return "\n".join(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run small-scale AgentRank improvement experiments')
    parser.add_argument('--agents', type=int, default=100, help='Number of agents')
    parser.add_argument('--interactions', type=int, default=2000, help='Interactions per seed')
    parser.add_argument('--seeds', type=int, default=3, help='Number of seeds')
    parser.add_argument('--output', type=str, default='results', help='Output directory')
    
    args = parser.parse_args()
    
    results = run_all_small_experiments(
        num_agents=args.agents,
        num_interactions=args.interactions,
        num_seeds=args.seeds,
        output_dir=args.output
    )
    
    print("\n" + "=" * 80)
    print(f"All results saved to {args.output}/")
    print("=" * 80)
