"""
Main scalability experiment runner.

Compares AgentRank against baselines across agent scales:
- 200, 400, 800, 1000 agents
- Mallows model with φ ∈ {0.1, 0.3, 0.6}
- Iterations: 2000, 6000, 10000

Usage:
    python run_scalability_suite.py
    python run_scalability_suite.py --agents 200 400 --iterations 2000 6000
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

# Local imports
from baselines.uniform_averaging import UniformAveraging
from baselines.basic_ucb import BasicUCB
from baselines.elo import OnlineElo, BatchElo
from baselines.batch_sco import BatchSCO
from baselines.copeland_dueling import CopelandDuelingBandits
from baselines.mean_model_maxlot import MeanModelMaxLot
from baselines.agentrank_online import AgentRankOnline

from synthetic.mallows_model import generate_task_rankings
from synthetic.score_generator import generate_scores

from metrics.kendall_tau import normalized_kendall_tau
from metrics.top_k_error import top_k_accuracy
from metrics.gre_agre import compute_gre, compute_agre


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment run."""
    num_agents: int
    num_tasks: int
    max_iterations: int
    mallows_phi: float
    noise_std: float
    seed: int
    checkpoint_interval: int = 100


def create_methods(num_agents: int) -> Dict:
    """Initialize all ranking methods."""
    return {
        'uniform_avg': UniformAveraging(num_agents),
        'basic_ucb': BasicUCB(num_agents, c=2.0),
        'online_elo': OnlineElo(num_agents, k=32),
        'batch_elo': BatchElo(num_agents, k=32),
        'copeland': CopelandDuelingBandits(num_agents),
        'mean_maxlot': MeanModelMaxLot(num_agents),
        'agentrank': AgentRankOnline(num_agents, alpha=0.3),
    }


def run_single_experiment(config: ExperimentConfig) -> Dict:
    """Run a single experiment configuration."""
    np.random.seed(config.seed)
    
    # Generate ground truth ranking
    true_ranking = list(range(config.num_agents))
    np.random.shuffle(true_ranking)
    
    # Generate task rankings via Mallows model
    task_rankings = generate_task_rankings(
        true_ranking, 
        config.num_tasks, 
        config.mallows_phi,
        seed=config.seed
    )
    
    # Initialize methods
    methods = create_methods(config.num_agents)
    
    # Track results
    results = {
        'config': asdict(config),
        'true_ranking': true_ranking[:20],  # Store top 20 only
        'checkpoints': [],
        'methods': {name: {'tau_curve': [], 'top3_curve': [], 'top10_curve': []} 
                   for name in methods}
    }
    
    batch_matches = []
    
    start_time = time.time()
    
    for t in range(config.max_iterations):
        # Select task (round-robin)
        task_idx = t % config.num_tasks
        task_ranking = task_rankings[task_idx]
        
        # Generate scores for this task
        scores = generate_scores(
            task_ranking, 
            config.num_agents,
            noise_std=config.noise_std,
            seed=config.seed + t
        )
        
        # Sample pair of agents
        available = list(scores.keys())
        if len(available) < 2:
            continue
        
        i, j = np.random.choice(available, 2, replace=False)
        i_wins = scores[i] > scores[j]
        
        # Update all methods
        methods['uniform_avg'].update(i, scores[i])
        methods['uniform_avg'].update(j, scores[j])
        
        methods['basic_ucb'].update(i, scores[i] / 100)
        methods['basic_ucb'].update(j, scores[j] / 100)
        
        if i_wins:
            methods['online_elo'].update_match(i, j)
        else:
            methods['online_elo'].update_match(j, i)
        
        batch_matches.append((i, j) if i_wins else (j, i))
        
        methods['copeland'].update(i, j, i_wins)
        
        methods['mean_maxlot'].add_task_scores({i: scores[i], j: scores[j]})
        
        methods['agentrank'].update_with_scores(i, j, scores[i], scores[j])
        
        # Checkpoint
        if (t + 1) % config.checkpoint_interval == 0:
            results['checkpoints'].append(t + 1)
            
            # Update batch methods
            if batch_matches:
                methods['batch_elo'].update_batch(batch_matches)
                batch_matches = []
            
            # Record metrics for each method
            for name, method in methods.items():
                pred_ranking = method.get_ranking()
                
                tau = normalized_kendall_tau(true_ranking, pred_ranking)
                top3 = top_k_accuracy(true_ranking, pred_ranking, 3)
                top10 = top_k_accuracy(true_ranking, pred_ranking, 10)
                
                results['methods'][name]['tau_curve'].append(tau)
                results['methods'][name]['top3_curve'].append(top3)
                results['methods'][name]['top10_curve'].append(top10)
    
    results['runtime_seconds'] = time.time() - start_time
    
    # Compute final metrics
    for name in methods:
        tau_curve = results['methods'][name]['tau_curve']
        checkpoints = results['checkpoints']
        
        if tau_curve and checkpoints:
            results['methods'][name]['gre'] = compute_gre(tau_curve, checkpoints)
            results['methods'][name]['final_tau'] = tau_curve[-1]
            results['methods'][name]['final_top3'] = results['methods'][name]['top3_curve'][-1]
            results['methods'][name]['final_top10'] = results['methods'][name]['top10_curve'][-1]
    
    # Compute AGRE relative to uniform baseline
    baseline_gre = results['methods']['uniform_avg'].get('gre', 0.001)
    for name in methods:
        method_gre = results['methods'][name].get('gre', 0)
        results['methods'][name]['agre'] = compute_agre(method_gre, baseline_gre)
    
    return results


def run_experiment_wrapper(args):
    """Wrapper for parallel execution."""
    config, exp_id = args
    print(f"Starting experiment {exp_id}: {config.num_agents} agents, phi={config.mallows_phi}")
    try:
        result = run_single_experiment(config)
        print(f"Completed experiment {exp_id}")
        return exp_id, result
    except Exception as e:
        print(f"Error in experiment {exp_id}: {e}")
        return exp_id, {'error': str(e)}


def main():
    parser = argparse.ArgumentParser(description='Run scalability experiments')
    parser.add_argument('--agents', type=int, nargs='+', default=[200, 400, 800, 1000],
                       help='Number of agents to test')
    parser.add_argument('--iterations', type=int, nargs='+', default=[2000, 6000, 10000],
                       help='Iteration counts')
    parser.add_argument('--phi', type=float, nargs='+', default=[0.1, 0.3, 0.6],
                       help='Mallows phi values')
    parser.add_argument('--tasks', type=int, default=50, help='Number of tasks')
    parser.add_argument('--seeds', type=int, default=3, help='Number of seeds')
    parser.add_argument('--noise', type=float, default=20.0, help='Score noise std')
    parser.add_argument('--checkpoint', type=int, default=100, help='Checkpoint interval')
    parser.add_argument('--parallel', type=int, default=1, help='Parallel workers')
    parser.add_argument('--output', type=str, default='results/scalability_results.json',
                       help='Output file')
    
    args = parser.parse_args()
    
    # Build experiment configs
    configs = []
    exp_id = 0
    
    for num_agents in args.agents:
        for max_iter in args.iterations:
            for phi in args.phi:
                for seed in range(args.seeds):
                    config = ExperimentConfig(
                        num_agents=num_agents,
                        num_tasks=args.tasks,
                        max_iterations=max_iter,
                        mallows_phi=phi,
                        noise_std=args.noise,
                        seed=seed,
                        checkpoint_interval=args.checkpoint
                    )
                    configs.append((config, exp_id))
                    exp_id += 1
    
    print(f"Running {len(configs)} experiments...")
    print(f"Agent scales: {args.agents}")
    print(f"Iterations: {args.iterations}")
    print(f"Phi values: {args.phi}")
    
    all_results = {}
    
    if args.parallel > 1:
        with ProcessPoolExecutor(max_workers=args.parallel) as executor:
            futures = {executor.submit(run_experiment_wrapper, cfg): cfg[1] 
                      for cfg in configs}
            
            for future in as_completed(futures):
                exp_id, result = future.result()
                all_results[str(exp_id)] = result
    else:
        for config, exp_id in configs:
            _, result = run_experiment_wrapper((config, exp_id))
            all_results[str(exp_id)] = result
    
    # Save results
    output_path = Path(__file__).parent / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    # Aggregate by (num_agents, max_iter)
    summary = {}
    for exp_id, result in all_results.items():
        if 'error' in result:
            continue
        
        cfg = result['config']
        key = (cfg['num_agents'], cfg['max_iterations'])
        
        if key not in summary:
            summary[key] = {name: [] for name in result['methods']}
        
        for name, metrics in result['methods'].items():
            if 'final_tau' in metrics:
                summary[key][name].append(metrics['final_tau'])
    
    print(f"\n{'Agents':<10} {'Iters':<10} {'UniformAvg':<12} {'UCB':<12} {'Elo':<12} {'AgentRank':<12}")
    print("-"*68)
    
    for (agents, iters), methods in sorted(summary.items()):
        row = f"{agents:<10} {iters:<10}"
        for name in ['uniform_avg', 'basic_ucb', 'online_elo', 'agentrank']:
            vals = methods.get(name, [])
            if vals:
                row += f" {np.mean(vals):.4f}      "
            else:
                row += " N/A         "
        print(row)


if __name__ == '__main__':
    main()
