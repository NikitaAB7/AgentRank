"""
Quick test script to verify all baselines work.
"""
from __future__ import annotations

import numpy as np
import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent))

from baselines.uniform_averaging import UniformAveraging
from baselines.basic_ucb import BasicUCB
from baselines.elo import OnlineElo, BatchElo
from baselines.batch_sco import BatchSCO
from baselines.alpha_rank_baseline import AlphaRankBaseline
from baselines.copeland_dueling import CopelandDuelingBandits
from baselines.mean_model_maxlot import MeanModelMaxLot
from baselines.agentrank_online import AgentRankOnline

from synthetic.mallows_model import sample_mallows_ranking, generate_task_rankings
from synthetic.plackett_luce import sample_plackett_luce, generate_skill_parameters
from synthetic.score_generator import generate_scores

from metrics.kendall_tau import normalized_kendall_tau, kendall_distance
from metrics.top_k_error import top_k_accuracy
from metrics.gre_agre import compute_gre

from tournament.alpha_rank_games import generate_rps_game, generate_random_tournament, run_alpha_rank_comparison
from tournament.btl_elo_regime import run_btl_experiment


def test_baselines():
    """Test all baseline implementations."""
    print("="*60)
    print("Testing Baseline Implementations")
    print("="*60)
    
    num_agents = 10
    
    # Test UniformAveraging
    print("\n1. UniformAveraging")
    ua = UniformAveraging(num_agents)
    for i in range(num_agents):
        ua.update(i, np.random.uniform(0, 100))
    ranking = ua.get_ranking()
    print(f"   Ranking: {ranking}")
    
    # Test BasicUCB
    print("\n2. BasicUCB")
    ucb = BasicUCB(num_agents)
    for _ in range(50):
        agent = ucb.select_agent()
        ucb.update(agent, np.random.random())
    ranking = ucb.get_ranking()
    print(f"   Ranking: {ranking}")
    
    # Test Elo
    print("\n3. OnlineElo")
    elo = OnlineElo(num_agents)
    for _ in range(50):
        i, j = np.random.choice(num_agents, 2, replace=False)
        elo.update_match(i, j)
    ranking = elo.get_ranking()
    print(f"   Ranking: {ranking}")
    
    # Test BatchElo
    print("\n4. BatchElo")
    batch_elo = BatchElo(num_agents)
    matches = [(np.random.choice(num_agents, 2, replace=False).tolist()) 
               for _ in range(50)]
    matches = [(m[0], m[1]) for m in matches]
    batch_elo.update_batch(matches)
    ranking = batch_elo.get_ranking()
    print(f"   Ranking: {ranking}")
    
    # Test Copeland
    print("\n5. CopelandDuelingBandits")
    copeland = CopelandDuelingBandits(num_agents)
    for _ in range(50):
        i, j = copeland.select_pair()
        copeland.update(i, j, np.random.random() > 0.5)
    ranking = copeland.get_ranking()
    print(f"   Ranking: {ranking}")
    
    # Test α-Rank
    print("\n6. AlphaRankBaseline")
    alpha = AlphaRankBaseline(alpha=0.1)
    payoff = np.random.randn(num_agents, num_agents)
    payoff = (payoff - payoff.T) / 2
    np.fill_diagonal(payoff, 0)
    alpha.set_payoff_matrix(payoff)
    ranking = alpha.get_ranking()
    print(f"   Ranking: {ranking}")
    print(f"   Cycles detected: {len(alpha.detect_cycles())}")
    
    # Test MeanModelMaxLot
    print("\n7. MeanModelMaxLot")
    maxlot = MeanModelMaxLot(num_agents)
    for _ in range(20):
        scores = {i: np.random.uniform(0, 100) for i in range(num_agents)}
        maxlot.add_task_scores(scores)
    ranking = maxlot.get_ranking()
    print(f"   Ranking: {ranking}")
    
    # Test AgentRankOnline
    print("\n8. AgentRankOnline")
    ar = AgentRankOnline(num_agents, alpha=0.3)
    for _ in range(100):
        i, j = np.random.choice(num_agents, 2, replace=False)
        ar.update_with_scores(i, j, np.random.uniform(0, 100), np.random.uniform(0, 100))
    ranking = ar.get_ranking()
    print(f"   Ranking: {ranking}")
    
    print("\n✓ All baselines working!")


def test_synthetic():
    """Test synthetic data generators."""
    print("\n" + "="*60)
    print("Testing Synthetic Data Generators")
    print("="*60)
    
    # Test Mallows
    print("\n1. Mallows Model")
    true_ranking = list(range(10))
    for phi in [0.1, 0.5, 0.9]:
        rankings = generate_task_rankings(true_ranking, 5, phi)
        dists = [kendall_distance(true_ranking, r) for r in rankings]
        print(f"   φ={phi}: avg Kendall distance = {np.mean(dists):.2f}")
    
    # Test Plackett-Luce
    print("\n2. Plackett-Luce")
    skills = generate_skill_parameters(10, 'spaced')
    rankings = [sample_plackett_luce(skills) for _ in range(5)]
    print(f"   Generated {len(rankings)} rankings from spaced skills")
    
    # Test Score Generator
    print("\n3. Score Generator")
    task_ranking = list(range(10))
    scores = generate_scores(task_ranking, 10, noise_std=20)
    print(f"   Scores: {[f'{v:.1f}' for v in list(scores.values())[:5]]}")
    
    print("\n✓ All generators working!")


def test_metrics():
    """Test metric implementations."""
    print("\n" + "="*60)
    print("Testing Metrics")
    print("="*60)
    
    true = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    pred = [0, 2, 1, 3, 4, 5, 6, 7, 9, 8]
    
    print(f"\n1. Kendall Tau")
    tau = normalized_kendall_tau(true, pred)
    print(f"   τ = {tau:.4f}")
    
    print(f"\n2. Top-k Accuracy")
    for k in [1, 3, 5]:
        acc = top_k_accuracy(true, pred, k)
        print(f"   Top-{k}: {acc:.2%}")
    
    print(f"\n3. GRE")
    tau_curve = [0.5, 0.6, 0.7, 0.8, 0.9]
    iterations = [100, 200, 300, 400, 500]
    gre = compute_gre(tau_curve, iterations)
    print(f"   GRE = {gre:.4f}")
    
    print("\n✓ All metrics working!")


def test_tournament():
    """Test tournament experiments."""
    print("\n" + "="*60)
    print("Testing Tournament Experiments")
    print("="*60)
    
    # Test RPS
    print("\n1. Rock-Paper-Scissors")
    rps = generate_rps_game()
    print(f"   Payoff matrix:\n{rps}")
    
    # Test random tournament
    print("\n2. Random Tournament (20 agents)")
    payoff = generate_random_tournament(20, cycle_density=0.3, seed=42)
    results = run_alpha_rank_comparison(payoff, num_samples=1000)
    print(f"   Elo vs α-Rank τ: {results['methods']['elo']['tau']:.4f}")
    print(f"   Copeland vs α-Rank τ: {results['methods']['copeland']['tau']:.4f}")
    
    # Test BTL
    print("\n3. BTL Experiment (16 agents)")
    btl_results = run_btl_experiment(16, 2000, 'spaced', checkpoint_interval=200, seed=42)
    print(f"   Online Elo final τ: {btl_results['online_elo']['tau_curve'][-1]:.4f}")
    print(f"   Batch Elo final τ: {btl_results['batch_elo']['tau_curve'][-1]:.4f}")
    
    print("\n✓ All tournament tests working!")


def run_quick_scalability():
    """Quick scalability test."""
    print("\n" + "="*60)
    print("Quick Scalability Test")
    print("="*60)
    
    for num_agents in [50, 100, 200]:
        print(f"\n{num_agents} agents, 500 iterations:")
        
        np.random.seed(42)
        true_ranking = list(range(num_agents))
        np.random.shuffle(true_ranking)
        
        task_rankings = generate_task_rankings(true_ranking, 50, 0.3)
        
        methods = {
            'uniform': UniformAveraging(num_agents),
            'ucb': BasicUCB(num_agents),
            'elo': OnlineElo(num_agents),
            'agentrank': AgentRankOnline(num_agents),
        }
        
        import time
        start = time.time()
        
        for t in range(500):
            task_ranking = task_rankings[t % 50]
            scores = generate_scores(task_ranking, num_agents, noise_std=20)
            
            available = list(scores.keys())
            if len(available) >= 2:
                i, j = np.random.choice(available, 2, replace=False)
                
                methods['uniform'].update(i, scores[i])
                methods['ucb'].update(i, scores[i] / 100)
                
                if scores[i] > scores[j]:
                    methods['elo'].update_match(i, j)
                else:
                    methods['elo'].update_match(j, i)
                
                methods['agentrank'].update_with_scores(i, j, scores[i], scores[j])
        
        elapsed = time.time() - start
        
        for name, method in methods.items():
            pred = method.get_ranking()
            tau = normalized_kendall_tau(true_ranking, pred)
            print(f"   {name:12s}: τ = {tau:.4f}")
        
        print(f"   Time: {elapsed:.2f}s")


if __name__ == '__main__':
    test_baselines()
    test_synthetic()
    test_metrics()
    test_tournament()
    run_quick_scalability()
    
    print("\n" + "="*60)
    print("ALL TESTS PASSED!")
    print("="*60)
