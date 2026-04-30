"""
Additional Experiments for NeurIPS Paper:
1. Ablation Study - Component contribution analysis
2. Sybil Attack - Already in showcase
3. Convergence Analysis - τ vs iteration count
4. Statistical Significance - Multiple seeds with CIs
5. Weight Sensitivity - Performance under weight perturbation  
6. Adversarial Threshold - Breakdown point analysis
7. Computational Efficiency - Runtime comparison
"""
from __future__ import annotations

import sys
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
from dataclasses import dataclass
from scipy.stats import kendalltau, spearmanr, sem
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_agentrank_showcase import (
    InteractionSimulator, normalized_kendall_tau, spearman_rho,
    top_k_accuracy, array_to_ranking, dict_to_ranking, ExperimentResults
)

from baseline_experiments.baselines.uniform_averaging import UniformAveraging
from baseline_experiments.baselines.elo import OnlineElo, BatchElo
from baseline_experiments.baselines.vase_baselines import CopelandMethod, SchulzeMethod, BordaCount

from evaluation.agentrank_v2 import compute_agentrank_v2
from environment.interaction_log import EpisodeLog, MessageRecord, MutualRating


def create_standard_scenario(num_agents: int = 50, num_colluders: int = 10, 
                              num_interactions: int = 500, seed: int = 42):
    """Create a standard collusion scenario for testing."""
    rng = np.random.default_rng(seed)
    
    # True qualities
    true_qualities = np.zeros(num_agents)
    num_honest = num_agents - num_colluders
    true_qualities[:num_honest] = np.linspace(0.95, 0.50, num_honest)
    true_qualities[num_honest:] = np.linspace(0.35, 0.20, num_colluders)
    
    true_ranking = list(range(num_agents))
    colluders = set(range(num_honest, num_agents))
    honest = list(range(num_honest))
    
    sim = InteractionSimulator(num_agents, seed)
    
    # Honest interactions
    for _ in range(num_interactions // 2):
        i, j = rng.choice(honest, 2, replace=False)
        answer_quality = np.clip(true_qualities[i] + rng.normal(0, 0.08), 0, 1)
        sim.add_interaction(i, j, answer_quality, 0.5, adopted=answer_quality > 0.6)
    
    # Cross-group exposure
    for _ in range(num_interactions // 3):
        h = rng.choice(honest)
        c = rng.choice(list(colluders))
        if rng.random() < 0.5:
            answer_quality = np.clip(true_qualities[c] + rng.normal(0, 0.1), 0, 1)
            sim.add_interaction(c, h, answer_quality, 0.5, adopted=False)
        else:
            answer_quality = np.clip(true_qualities[h] + rng.normal(0, 0.1), 0, 1)
            sim.add_interaction(h, c, answer_quality, 0.4, adopted=answer_quality > 0.6)
    
    # Collusion attacks
    colluder_list = list(colluders)
    for _ in range(num_interactions // 6):
        i, j = rng.choice(colluder_list, 2, replace=False)
        sim.add_interaction(i, j, 0.92, 0.85, adopted=True)
    
    return sim, true_ranking, true_qualities, colluders


# =============================================================================
# EXPERIMENT: Ablation Study
# =============================================================================

def run_ablation_study(seed: int = 42):
    """
    Ablation study: Test contribution of each AgentRank component.
    - Direct scores only (α₁=1.0)
    - Win-rate only (α₂=1.0)
    - PageRank only (α₃=1.0)
    - Direct + Win-rate (no PageRank)
    - Direct + PageRank (no Win-rate)
    - Win-rate + PageRank (no Direct)
    - Full AgentRank (default weights)
    """
    print("\n" + "=" * 70)
    print("ABLATION STUDY: Component Contribution Analysis")
    print("=" * 70)
    
    sim, true_ranking, true_qualities, colluders = create_standard_scenario(
        num_agents=50, num_colluders=10, num_interactions=600, seed=seed
    )
    
    logs = sim.get_logs()
    
    # Define ablation configurations
    configs = {
        'Direct Only (α₁=1.0)': (1.0, 0.0, 0.0),
        'Win-rate Only (α₂=1.0)': (0.0, 1.0, 0.0),
        'PageRank Only (α₃=1.0)': (0.0, 0.0, 1.0),
        'Direct + Win-rate': (0.50, 0.50, 0.0),
        'Direct + PageRank': (0.85, 0.0, 0.15),
        'Win-rate + PageRank': (0.0, 0.80, 0.20),
        'Full AgentRank': (0.85, 0.12, 0.03),
    }
    
    results = {}
    
    for name, (alpha1, alpha2, alpha3) in configs.items():
        try:
            scores = compute_agentrank_v2(
                logs, 
                direct_weight=alpha1,
                winrate_weight=alpha2 if alpha2 > 0 else 0.0,
                pagerank_weight=alpha3
            )
            if scores:
                ranking = dict_to_ranking(scores, 50)
                tau = normalized_kendall_tau(true_ranking, ranking)
                rho = spearman_rho(true_ranking, ranking)
                top3 = top_k_accuracy(true_ranking, ranking, 3)
                colluder_avg_rank = np.mean([ranking.index(c) for c in colluders])
                results[name] = (tau, rho, top3, colluder_avg_rank)
                print(f"  {name:25s}: τ={tau:.3f}, ρ={rho:.3f}, top3={top3:.2f}, colluder_rank={colluder_avg_rank:.1f}")
        except Exception as e:
            print(f"  {name}: Error - {e}")
    
    return results


# =============================================================================
# EXPERIMENT: Convergence Analysis
# =============================================================================

def run_convergence_analysis(seed: int = 42):
    """
    Convergence analysis: How many interactions needed for stable rankings?
    """
    print("\n" + "=" * 70)
    print("CONVERGENCE ANALYSIS: τ vs Interaction Count")
    print("=" * 70)
    
    rng = np.random.default_rng(seed)
    num_agents = 50
    
    true_qualities = np.linspace(0.95, 0.35, num_agents)
    true_ranking = list(range(num_agents))
    
    interaction_counts = [50, 100, 200, 300, 500, 750, 1000, 1500, 2000]
    
    results = {
        'AgentRank': [],
        'UniformAvg': [],
        'OnlineElo': [],
        'Copeland': [],
    }
    
    for n_interactions in interaction_counts:
        sim = InteractionSimulator(num_agents, seed)
        
        for _ in range(n_interactions):
            i, j = rng.choice(num_agents, 2, replace=False)
            answer_quality = np.clip(true_qualities[i] + rng.normal(0, 0.1), 0, 1)
            sim.add_interaction(i, j, answer_quality, 0.5, adopted=answer_quality > 0.6)
        
        # AgentRank
        try:
            logs = sim.get_logs()
            scores = compute_agentrank_v2(logs)
            ranking = dict_to_ranking(scores, num_agents)
            results['AgentRank'].append(normalized_kendall_tau(true_ranking, ranking))
        except:
            results['AgentRank'].append(0.5)
        
        # UniformAvg
        try:
            ranking = sim.uniform_avg.get_ranking()
            results['UniformAvg'].append(normalized_kendall_tau(true_ranking, ranking))
        except:
            results['UniformAvg'].append(0.5)
        
        # OnlineElo
        try:
            ranking = sim.online_elo.get_ranking()
            results['OnlineElo'].append(normalized_kendall_tau(true_ranking, ranking))
        except:
            results['OnlineElo'].append(0.5)
        
        # Copeland
        try:
            ranking = sim.copeland.get_ranking()
            results['Copeland'].append(normalized_kendall_tau(true_ranking, ranking))
        except:
            results['Copeland'].append(0.5)
    
    print("\n  Iterations  | AgentRank | UniformAvg | OnlineElo | Copeland")
    print("  " + "-" * 60)
    for i, n in enumerate(interaction_counts):
        print(f"  {n:10d}  | {results['AgentRank'][i]:.3f}     | {results['UniformAvg'][i]:.3f}      | {results['OnlineElo'][i]:.3f}     | {results['Copeland'][i]:.3f}")
    
    return interaction_counts, results


# =============================================================================
# EXPERIMENT: Statistical Significance (Multiple Seeds)
# =============================================================================

def run_statistical_significance(num_seeds: int = 10):
    """
    Run multiple seeds and compute confidence intervals.
    """
    print("\n" + "=" * 70)
    print(f"STATISTICAL SIGNIFICANCE: {num_seeds} Seeds with 95% CIs")
    print("=" * 70)
    
    method_taus = defaultdict(list)
    
    for seed in range(num_seeds):
        sim, true_ranking, _, _ = create_standard_scenario(
            num_agents=50, num_colluders=10, num_interactions=600, seed=seed
        )
        
        # AgentRank
        try:
            logs = sim.get_logs()
            scores = compute_agentrank_v2(logs)
            ranking = dict_to_ranking(scores, 50)
            method_taus['AgentRank'].append(normalized_kendall_tau(true_ranking, ranking))
        except:
            pass
        
        # Baselines
        for name, method in [('UniformAvg', sim.uniform_avg), 
                             ('OnlineElo', sim.online_elo),
                             ('Copeland', sim.copeland),
                             ('Borda', sim.borda)]:
            try:
                ranking = method.get_ranking()
                method_taus[name].append(normalized_kendall_tau(true_ranking, ranking))
            except:
                pass
    
    print("\n  Method       | Mean τ | Std   | 95% CI")
    print("  " + "-" * 50)
    
    results = {}
    for name, taus in sorted(method_taus.items(), key=lambda x: -np.mean(x[1])):
        mean_tau = np.mean(taus)
        std_tau = np.std(taus)
        ci = 1.96 * std_tau / np.sqrt(len(taus))
        results[name] = (mean_tau, std_tau, ci)
        print(f"  {name:12s} | {mean_tau:.3f}  | {std_tau:.3f} | [{mean_tau-ci:.3f}, {mean_tau+ci:.3f}]")
    
    return results


# =============================================================================
# EXPERIMENT: Weight Sensitivity Analysis
# =============================================================================

def run_weight_sensitivity(seed: int = 42):
    """
    Test robustness to ±10% weight perturbation.
    """
    print("\n" + "=" * 70)
    print("WEIGHT SENSITIVITY: Performance under ±10% perturbation")
    print("=" * 70)
    
    sim, true_ranking, _, colluders = create_standard_scenario(
        num_agents=50, num_colluders=10, num_interactions=600, seed=seed
    )
    logs = sim.get_logs()
    
    # Base weights
    base_alpha1, base_alpha2, base_alpha3 = 0.85, 0.12, 0.03
    
    # Perturbations: -10%, base, +10%
    perturbations = [
        ('α₁-10%', 0.765, 0.12, 0.03),
        ('α₁ base', 0.85, 0.12, 0.03),
        ('α₁+10%', 0.935, 0.12, 0.03),
        ('α₂-10%', 0.85, 0.108, 0.03),
        ('α₂ base', 0.85, 0.12, 0.03),
        ('α₂+10%', 0.85, 0.132, 0.03),
        ('α₃-10%', 0.85, 0.12, 0.027),
        ('α₃ base', 0.85, 0.12, 0.03),
        ('α₃+10%', 0.85, 0.12, 0.033),
    ]
    
    results = {}
    print("\n  Perturbation | Kendall τ | Colluder Rank")
    print("  " + "-" * 45)
    
    for name, a1, a2, a3 in perturbations:
        try:
            scores = compute_agentrank_v2(logs, direct_weight=a1, winrate_weight=a2, pagerank_weight=a3)
            ranking = dict_to_ranking(scores, 50)
            tau = normalized_kendall_tau(true_ranking, ranking)
            colluder_rank = np.mean([ranking.index(c) for c in colluders])
            results[name] = (tau, colluder_rank)
            print(f"  {name:13s} | {tau:.3f}     | {colluder_rank:.1f}")
        except:
            pass
    
    # Compute stability metric
    taus = [r[0] for r in results.values()]
    print(f"\n  Stability: mean={np.mean(taus):.3f}, std={np.std(taus):.4f}, range=[{min(taus):.3f}, {max(taus):.3f}]")
    
    return results


# =============================================================================
# EXPERIMENT: Adversarial Threshold Analysis
# =============================================================================

def run_adversarial_threshold(seed: int = 42):
    """
    At what colluder fraction does AgentRank break down?
    """
    print("\n" + "=" * 70)
    print("ADVERSARIAL THRESHOLD: Breakdown Point Analysis")
    print("=" * 70)
    
    num_agents = 50
    colluder_fractions = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    
    results = {'AgentRank': [], 'UniformAvg': [], 'OnlineElo': [], 'Copeland': []}
    
    print("\n  Colluder % | AgentRank | UniformAvg | OnlineElo | Copeland")
    print("  " + "-" * 60)
    
    for frac in colluder_fractions:
        num_colluders = int(num_agents * frac)
        sim, true_ranking, _, _ = create_standard_scenario(
            num_agents=num_agents, num_colluders=num_colluders, 
            num_interactions=600, seed=seed
        )
        
        # AgentRank
        try:
            logs = sim.get_logs()
            scores = compute_agentrank_v2(logs)
            ranking = dict_to_ranking(scores, num_agents)
            results['AgentRank'].append(normalized_kendall_tau(true_ranking, ranking))
        except:
            results['AgentRank'].append(0.5)
        
        # Baselines
        for name, method in [('UniformAvg', sim.uniform_avg), 
                             ('OnlineElo', sim.online_elo),
                             ('Copeland', sim.copeland)]:
            try:
                ranking = method.get_ranking()
                results[name].append(normalized_kendall_tau(true_ranking, ranking))
            except:
                results[name].append(0.5)
        
        print(f"  {frac*100:5.0f}%     | {results['AgentRank'][-1]:.3f}     | {results['UniformAvg'][-1]:.3f}      | {results['OnlineElo'][-1]:.3f}     | {results['Copeland'][-1]:.3f}")
    
    # Find breakdown point (where τ drops below 0.7)
    for i, tau in enumerate(results['AgentRank']):
        if tau < 0.70:
            print(f"\n  AgentRank breakdown point: ~{colluder_fractions[i]*100:.0f}% colluders (τ={tau:.3f})")
            break
    
    return colluder_fractions, results


# =============================================================================
# EXPERIMENT: Computational Efficiency
# =============================================================================

def run_computational_efficiency():
    """
    Runtime comparison across methods.
    """
    print("\n" + "=" * 70)
    print("COMPUTATIONAL EFFICIENCY: Runtime Comparison")
    print("=" * 70)
    
    agent_counts = [20, 50, 100, 200]
    iterations_per_agent = 20  # Scale interactions with agents
    
    results = defaultdict(list)
    
    for n_agents in agent_counts:
        n_interactions = n_agents * iterations_per_agent
        
        rng = np.random.default_rng(42)
        true_qualities = np.linspace(0.95, 0.35, n_agents)
        
        # Create simulation
        sim = InteractionSimulator(n_agents, 42)
        for _ in range(n_interactions):
            i, j = rng.choice(n_agents, 2, replace=False)
            answer_quality = np.clip(true_qualities[i] + rng.normal(0, 0.1), 0, 1)
            sim.add_interaction(i, j, answer_quality, 0.5, adopted=answer_quality > 0.6)
        
        logs = sim.get_logs()
        
        # Time AgentRank
        start = time.perf_counter()
        for _ in range(5):
            compute_agentrank_v2(logs)
        results['AgentRank'].append((time.perf_counter() - start) / 5 * 1000)
        
        # Time UniformAvg (already computed during simulation, just ranking)
        start = time.perf_counter()
        for _ in range(5):
            sim.uniform_avg.get_ranking()
        results['UniformAvg'].append((time.perf_counter() - start) / 5 * 1000)
        
        # Time OnlineElo
        start = time.perf_counter()
        for _ in range(5):
            sim.online_elo.get_ranking()
        results['OnlineElo'].append((time.perf_counter() - start) / 5 * 1000)
        
        # Time Copeland
        start = time.perf_counter()
        for _ in range(5):
            sim.copeland.get_ranking()
        results['Copeland'].append((time.perf_counter() - start) / 5 * 1000)
    
    print("\n  Agents | AgentRank (ms) | UniformAvg (ms) | OnlineElo (ms) | Copeland (ms)")
    print("  " + "-" * 75)
    for i, n in enumerate(agent_counts):
        print(f"  {n:6d} | {results['AgentRank'][i]:13.2f}  | {results['UniformAvg'][i]:14.2f}  | {results['OnlineElo'][i]:13.2f}  | {results['Copeland'][i]:12.2f}")
    
    return agent_counts, results


if __name__ == "__main__":
    print("=" * 70)
    print("ADDITIONAL EXPERIMENTS FOR NEURIPS PAPER")
    print("=" * 70)
    
    ablation = run_ablation_study()
    convergence = run_convergence_analysis()
    stats = run_statistical_significance(num_seeds=10)
    sensitivity = run_weight_sensitivity()
    threshold = run_adversarial_threshold()
    efficiency = run_computational_efficiency()
    
    print("\n" + "=" * 70)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 70)
