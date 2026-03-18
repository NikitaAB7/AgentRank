"""Analyze and summarize scalability experiment results."""
from __future__ import annotations

import json
from pathlib import Path
from collections import defaultdict
import numpy as np


def load_results(filepath: str) -> dict:
    """Load results from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def analyze_results(results: dict) -> dict:
    """Aggregate results by configuration."""
    summary = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    
    for exp_id, result in results.items():
        if 'error' in result:
            continue
        
        cfg = result['config']
        agents = cfg['num_agents']
        iters = cfg['max_iterations']
        phi = cfg['mallows_phi']
        
        for method, metrics in result['methods'].items():
            if 'final_tau' in metrics:
                summary[(agents, iters, phi)][method]['tau'].append(metrics['final_tau'])
            if 'final_top3' in metrics:
                summary[(agents, iters, phi)][method]['top3'].append(metrics['final_top3'])
            if 'gre' in metrics:
                summary[(agents, iters, phi)][method]['gre'].append(metrics['gre'])
    
    return summary


def print_summary_table(summary: dict):
    """Print formatted summary table."""
    print("\n" + "="*100)
    print("SCALABILITY EXPERIMENT RESULTS")
    print("="*100)
    
    methods = ['uniform_avg', 'basic_ucb', 'online_elo', 'batch_elo', 'copeland', 'agentrank']
    
    # Group by (agents, iters)
    by_scale = defaultdict(list)
    for (agents, iters, phi), data in summary.items():
        by_scale[(agents, iters)].append((phi, data))
    
    for (agents, iters), phi_data in sorted(by_scale.items()):
        print(f"\n{'='*100}")
        print(f"AGENTS: {agents}, ITERATIONS: {iters}")
        print(f"{'='*100}")
        
        print(f"\n{'Phi':<8}", end='')
        for method in methods:
            print(f"{method[:10]:<12}", end='')
        print()
        print("-"*80)
        
        for phi, data in sorted(phi_data):
            print(f"{phi:<8.1f}", end='')
            for method in methods:
                if method in data and 'tau' in data[method]:
                    vals = data[method]['tau']
                    mean = np.mean(vals)
                    print(f"{mean:.4f}      ", end='')
                else:
                    print("N/A         ", end='')
            print()
    
    # Overall comparison
    print("\n" + "="*100)
    print("OVERALL COMPARISON (averaged across all configurations)")
    print("="*100)
    
    overall = defaultdict(lambda: defaultdict(list))
    for (agents, iters, phi), data in summary.items():
        for method, metrics in data.items():
            for metric, values in metrics.items():
                overall[method][metric].extend(values)
    
    print(f"\n{'Method':<15} {'Avg Tau':<12} {'Avg Top-3':<12} {'Avg GRE':<12}")
    print("-"*60)
    
    for method in methods:
        if method in overall:
            tau = np.mean(overall[method]['tau']) if overall[method]['tau'] else 0
            top3 = np.mean(overall[method]['top3']) if overall[method]['top3'] else 0
            gre = np.mean(overall[method]['gre']) if overall[method]['gre'] else 0
            print(f"{method:<15} {tau:<12.4f} {top3:<12.4f} {gre:<12.4f}")


def print_scalability_analysis(summary: dict):
    """Analyze how methods scale with agent count."""
    print("\n" + "="*100)
    print("SCALABILITY ANALYSIS")
    print("="*100)
    
    # Group by agents
    by_agents = defaultdict(list)
    for (agents, iters, phi), data in summary.items():
        by_agents[agents].append(data)
    
    methods = ['uniform_avg', 'basic_ucb', 'online_elo', 'agentrank']
    
    print(f"\n{'Agents':<10}", end='')
    for method in methods:
        print(f"{method[:10]:<12}", end='')
    print()
    print("-"*60)
    
    for agents in sorted(by_agents.keys()):
        print(f"{agents:<10}", end='')
        for method in methods:
            vals = []
            for data in by_agents[agents]:
                if method in data and 'tau' in data[method]:
                    vals.extend(data[method]['tau'])
            if vals:
                print(f"{np.mean(vals):.4f}      ", end='')
            else:
                print("N/A         ", end='')
        print()
    
    print("\n" + "="*100)
    print("KEY INSIGHTS")
    print("="*100)
    
    # Find best method per scale
    for agents in sorted(by_agents.keys()):
        method_scores = {}
        for method in methods:
            vals = []
            for data in by_agents[agents]:
                if method in data and 'tau' in data[method]:
                    vals.extend(data[method]['tau'])
            if vals:
                method_scores[method] = np.mean(vals)
        
        if method_scores:
            best = max(method_scores.items(), key=lambda x: x[1])
            print(f"  {agents} agents: Best method = {best[0]} (τ = {best[1]:.4f})")


def main():
    results_path = Path(__file__).parent / "results" / "scalability_results.json"
    
    if not results_path.exists():
        print(f"Results file not found: {results_path}")
        return
    
    results = load_results(results_path)
    print(f"Loaded {len(results)} experiment results")
    
    summary = analyze_results(results)
    print_summary_table(summary)
    print_scalability_analysis(summary)


if __name__ == '__main__':
    main()
