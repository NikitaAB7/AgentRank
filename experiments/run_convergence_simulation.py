#!/usr/bin/env python3
"""
Offline Pairwise Simulation: Convergence Analysis on LMSYS Chatbot Arena

This experiment tests sample efficiency of ranking algorithms on real human
preference data from the LMSYS Chatbot Arena dataset.

Setup:
- Filter to top 5 models: vicuna-13b > koala-13b > oasst-pythia-12b > alpaca-13b > chatglm-6b
- Use existing winner_model judgments as match outcomes
- Shuffle pairs and add sequentially
- Measure matches until ranking stabilizes to ground truth (Kendall tau = 1)
- Average over N shuffles and plot convergence curves

Algorithms:
- Win Count: Simple +1 win per victory
- Elo: Standard Elo with K=32
- Bradley-Terry: MLE fit on win probabilities
- AgentRank: Our method with win-rate + direct score components
"""

import argparse
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple
from scipy.optimize import minimize
from scipy.stats import kendalltau
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


# Top 5 models in ground truth order (best to worst)
TOP5_MODELS = ["vicuna-13b", "koala-13b", "oasst-pythia-12b", "alpaca-13b", "chatglm-6b"]
GT_RANKING = list(range(5))  # [0, 1, 2, 3, 4] = vicuna > koala > oasst > alpaca > chatglm


def load_top5_battles(hf_token: str = None) -> pd.DataFrame:
    """Load Chatbot Arena data filtered to top 5 models."""
    from datasets import load_dataset
    
    print("Loading LMSYS Chatbot Arena dataset...")
    ds = load_dataset("lmsys/chatbot_arena_conversations", split="train", token=hf_token)
    df = pd.DataFrame(ds)
    
    # Filter to pairs among top 5
    mask = df['model_a'].isin(TOP5_MODELS) & df['model_b'].isin(TOP5_MODELS)
    df_top = df[mask].reset_index(drop=True)
    
    # Map to indices
    model_to_idx = {m: i for i, m in enumerate(TOP5_MODELS)}
    df_top['a_idx'] = df_top['model_a'].map(model_to_idx)
    df_top['b_idx'] = df_top['model_b'].map(model_to_idx)
    
    # Map winner: model_a -> a_idx, model_b -> b_idx, tie -> -1
    def get_winner_idx(row):
        if row['winner'] == 'model_a':
            return row['a_idx']
        elif row['winner'] == 'model_b':
            return row['b_idx']
        else:  # tie or tie (bothbad)
            return -1
    
    df_top['winner_idx'] = df_top.apply(get_winner_idx, axis=1)
    
    print(f"Filtered to {len(df_top)} battles among top 5 models")
    print(f"Winner distribution: model_a={sum(df_top['winner']=='model_a')}, "
          f"model_b={sum(df_top['winner']=='model_b')}, "
          f"tie={sum(df_top['winner_idx']==-1)}")
    
    return df_top


def compute_kendall_tau(pred_scores: Dict[int, float], gt_ranking: List[int]) -> float:
    """Compute Kendall tau between predicted ranking and ground truth."""
    # Sort by predicted scores (descending) to get predicted ranking
    pred_ranking = sorted(range(5), key=lambda x: pred_scores.get(x, 0), reverse=True)
    tau, _ = kendalltau(pred_ranking, gt_ranking)
    return tau


class WinCountRanker:
    """Simple win count ranking."""
    
    def __init__(self, n_models: int = 5):
        self.wins = defaultdict(int)
        self.n_models = n_models
    
    def update(self, a_idx: int, b_idx: int, winner_idx: int):
        if winner_idx == a_idx:
            self.wins[a_idx] += 1
        elif winner_idx == b_idx:
            self.wins[b_idx] += 1
        # Ties: no update
    
    def get_scores(self) -> Dict[int, float]:
        return dict(self.wins)
    
    def reset(self):
        self.wins = defaultdict(int)


class EloRanker:
    """Standard Elo rating system."""
    
    def __init__(self, n_models: int = 5, k: float = 32, initial: float = 1500):
        self.k = k
        self.initial = initial
        self.ratings = {i: initial for i in range(n_models)}
    
    def expected_score(self, rating_a: float, rating_b: float) -> float:
        return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))
    
    def update(self, a_idx: int, b_idx: int, winner_idx: int):
        ra, rb = self.ratings[a_idx], self.ratings[b_idx]
        ea = self.expected_score(ra, rb)
        eb = 1 - ea
        
        # Actual scores
        if winner_idx == a_idx:
            sa, sb = 1, 0
        elif winner_idx == b_idx:
            sa, sb = 0, 1
        else:  # tie
            sa, sb = 0.5, 0.5
        
        self.ratings[a_idx] = ra + self.k * (sa - ea)
        self.ratings[b_idx] = rb + self.k * (sb - eb)
    
    def get_scores(self) -> Dict[int, float]:
        return dict(self.ratings)
    
    def reset(self):
        self.ratings = {i: self.initial for i in range(5)}


class BradleyTerryRanker:
    """Bradley-Terry model with MLE fitting."""
    
    def __init__(self, n_models: int = 5):
        self.n_models = n_models
        self.wins = np.zeros((n_models, n_models))  # wins[i,j] = i beat j
        self.ties = np.zeros((n_models, n_models))
        self.strengths = np.ones(n_models)
    
    def update(self, a_idx: int, b_idx: int, winner_idx: int):
        if winner_idx == a_idx:
            self.wins[a_idx, b_idx] += 1
        elif winner_idx == b_idx:
            self.wins[b_idx, a_idx] += 1
        else:  # tie
            self.ties[a_idx, b_idx] += 0.5
            self.ties[b_idx, a_idx] += 0.5
        
        # Refit periodically (every 10 matches for efficiency)
        total = self.wins.sum() + self.ties.sum()
        if total > 0 and total % 10 == 0:
            self._fit()
    
    def _fit(self):
        """MLE fit for Bradley-Terry strengths."""
        def neg_log_likelihood(log_pi):
            pi = np.exp(log_pi)
            pi = pi / pi.sum()  # normalize
            ll = 0
            for i in range(self.n_models):
                for j in range(self.n_models):
                    if i != j and (self.wins[i,j] + self.ties[i,j]) > 0:
                        p_ij = pi[i] / (pi[i] + pi[j])
                        # Count wins + half ties
                        w = self.wins[i,j] + self.ties[i,j]
                        if p_ij > 0:
                            ll += w * np.log(p_ij + 1e-10)
            return -ll
        
        try:
            result = minimize(neg_log_likelihood, np.zeros(self.n_models), 
                            method='L-BFGS-B')
            self.strengths = np.exp(result.x)
            self.strengths = self.strengths / self.strengths.sum()
        except:
            pass  # Keep previous strengths on failure
    
    def get_scores(self) -> Dict[int, float]:
        return {i: self.strengths[i] for i in range(self.n_models)}
    
    def reset(self):
        self.wins = np.zeros((self.n_models, self.n_models))
        self.ties = np.zeros((self.n_models, self.n_models))
        self.strengths = np.ones(self.n_models)


class AgentRankRanker:
    """AgentRank with win-rate and opponent strength adjustment."""
    
    def __init__(self, n_models: int = 5, alpha1: float = 0.85, alpha2: float = 0.15):
        self.n_models = n_models
        self.alpha1 = alpha1  # direct score weight
        self.alpha2 = alpha2  # win-rate weight
        
        self.wins = defaultdict(int)
        self.losses = defaultdict(int)
        self.opponent_wins = defaultdict(list)  # track wins against each opponent
        self.scores = defaultdict(list)  # accumulated scores
    
    def update(self, a_idx: int, b_idx: int, winner_idx: int):
        if winner_idx == a_idx:
            self.wins[a_idx] += 1
            self.losses[b_idx] += 1
            self.opponent_wins[a_idx].append(b_idx)
            self.scores[a_idx].append(1.0)
            self.scores[b_idx].append(0.0)
        elif winner_idx == b_idx:
            self.wins[b_idx] += 1
            self.losses[a_idx] += 1
            self.opponent_wins[b_idx].append(a_idx)
            self.scores[a_idx].append(0.0)
            self.scores[b_idx].append(1.0)
        else:  # tie
            self.scores[a_idx].append(0.5)
            self.scores[b_idx].append(0.5)
    
    def get_scores(self) -> Dict[int, float]:
        """Compute AgentRank scores with opponent-strength weighting."""
        # First pass: compute raw win rates
        raw_winrates = {}
        for i in range(self.n_models):
            total = self.wins[i] + self.losses[i]
            raw_winrates[i] = self.wins[i] / total if total > 0 else 0.5
        
        # Second pass: opponent-adjusted win rate
        adj_winrates = {}
        for i in range(self.n_models):
            if not self.opponent_wins[i]:
                adj_winrates[i] = 0.5
            else:
                # Weight wins by opponent strength
                total_weight = 0
                weighted_wins = 0
                for opp in self.opponent_wins[i]:
                    opp_strength = raw_winrates.get(opp, 0.5)
                    weighted_wins += opp_strength
                    total_weight += 1
                # Also count losses with inverse weight
                for j in range(self.n_models):
                    if j in self.opponent_wins and i in self.opponent_wins[j]:
                        # i lost to j
                        total_weight += 1
                
                if total_weight > 0:
                    adj_winrates[i] = weighted_wins / total_weight
                else:
                    adj_winrates[i] = 0.5
        
        # Direct score component (mean of all scores)
        direct_scores = {}
        for i in range(self.n_models):
            if self.scores[i]:
                direct_scores[i] = np.mean(self.scores[i])
            else:
                direct_scores[i] = 0.5
        
        # Combine
        final_scores = {}
        for i in range(self.n_models):
            final_scores[i] = self.alpha1 * direct_scores[i] + self.alpha2 * adj_winrates[i]
        
        return final_scores
    
    def reset(self):
        self.wins = defaultdict(int)
        self.losses = defaultdict(int)
        self.opponent_wins = defaultdict(list)
        self.scores = defaultdict(list)


def simulate_convergence(pairs: np.ndarray, ranker, gt_ranking: List[int], 
                         check_interval: int = 10) -> List[float]:
    """
    Simulate sequential match arrival and track Kendall tau convergence.
    
    Returns list of tau values at each checkpoint.
    """
    ranker.reset()
    taus = []
    
    for i, (a_idx, b_idx, winner_idx) in enumerate(pairs):
        ranker.update(int(a_idx), int(b_idx), int(winner_idx))
        
        if (i + 1) % check_interval == 0 or i == len(pairs) - 1:
            scores = ranker.get_scores()
            tau = compute_kendall_tau(scores, gt_ranking)
            taus.append(tau)
    
    return taus


def run_convergence_experiment(df_top: pd.DataFrame, n_shuffles: int = 100,
                               check_interval: int = 10) -> Dict:
    """
    Run convergence experiment over multiple shuffles.
    
    Returns dict with convergence curves for each algorithm.
    """
    pairs = df_top[['a_idx', 'b_idx', 'winner_idx']].values
    n_pairs = len(pairs)
    n_checkpoints = (n_pairs // check_interval) + 1
    
    algorithms = {
        'Win Count': WinCountRanker(),
        'Elo': EloRanker(),
        'Bradley-Terry': BradleyTerryRanker(),
        'AgentRank': AgentRankRanker(),
    }
    
    # Store all tau curves
    all_curves = {name: [] for name in algorithms}
    
    print(f"\nRunning {n_shuffles} shuffled simulations...")
    for shuffle_idx in tqdm(range(n_shuffles)):
        # Shuffle pairs
        np.random.seed(shuffle_idx)
        shuffled_pairs = pairs.copy()
        np.random.shuffle(shuffled_pairs)
        
        for name, ranker in algorithms.items():
            taus = simulate_convergence(shuffled_pairs, ranker, GT_RANKING, check_interval)
            all_curves[name].append(taus)
    
    # Compute mean and std
    results = {}
    for name in algorithms:
        curves = all_curves[name]
        # Pad shorter curves (shouldn't happen, but safety)
        max_len = max(len(c) for c in curves)
        padded = [c + [c[-1]] * (max_len - len(c)) for c in curves]
        
        mean_curve = np.mean(padded, axis=0)
        std_curve = np.std(padded, axis=0)
        
        results[name] = {
            'mean': mean_curve,
            'std': std_curve,
            'all_curves': curves
        }
    
    return results, n_pairs, check_interval


def compute_convergence_metrics(results: Dict, n_pairs: int, check_interval: int,
                               tau_threshold: float = 0.9) -> pd.DataFrame:
    """Compute convergence speed and final accuracy metrics."""
    metrics = []
    
    for name, data in results.items():
        mean_curve = data['mean']
        
        # Find first checkpoint where tau >= threshold
        convergence_step = None
        for i, tau in enumerate(mean_curve):
            if tau >= tau_threshold:
                convergence_step = (i + 1) * check_interval
                break
        
        if convergence_step is None:
            convergence_step = n_pairs  # Never reached threshold
        
        metrics.append({
            'Algorithm': name,
            f'Steps to τ≥{tau_threshold}': convergence_step,
            'Final τ': mean_curve[-1],
            'τ at 100': mean_curve[min(100 // check_interval, len(mean_curve)-1)],
            'τ at 500': mean_curve[min(500 // check_interval, len(mean_curve)-1)],
            'Std (final)': data['std'][-1]
        })
    
    return pd.DataFrame(metrics)


def plot_convergence_curves(results: Dict, n_pairs: int, check_interval: int,
                           save_path: str = None):
    """Plot convergence curves for all algorithms."""
    plt.figure(figsize=(10, 6))
    
    x_axis = np.arange(check_interval, n_pairs + check_interval, check_interval)
    
    colors = {'Win Count': 'blue', 'Elo': 'orange', 
              'Bradley-Terry': 'green', 'AgentRank': 'red'}
    
    for name, data in results.items():
        mean_curve = data['mean']
        std_curve = data['std']
        
        x = x_axis[:len(mean_curve)]
        plt.plot(x, mean_curve, label=name, color=colors.get(name, 'gray'), linewidth=2)
        plt.fill_between(x, mean_curve - std_curve, mean_curve + std_curve, 
                        alpha=0.2, color=colors.get(name, 'gray'))
    
    plt.xlabel('Number of Matches', fontsize=12)
    plt.ylabel('Kendall τ (vs Ground Truth)', fontsize=12)
    plt.title('Ranking Algorithm Convergence on LMSYS Chatbot Arena (Top 5 Models)', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.axhline(y=1.0, color='black', linestyle='--', alpha=0.5, label='Perfect')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved convergence plot to {save_path}")
    
    plt.close()  # Close instead of show to avoid GUI blocking


def run_adversarial_ordering(df_top: pd.DataFrame, n_shuffles: int = 100,
                             check_interval: int = 10) -> Dict:
    """
    Adversarial ordering: sort pairs by model strength difference.
    Tests robustness when easy matches come first.
    """
    pairs = df_top[['a_idx', 'b_idx', 'winner_idx']].values
    
    # Sort by strength difference (larger differences first = easier matches)
    strength_diff = np.abs(pairs[:, 0] - pairs[:, 1])
    sorted_idx = np.argsort(-strength_diff)  # descending
    adversarial_pairs = pairs[sorted_idx]
    
    algorithms = {
        'Win Count': WinCountRanker(),
        'Elo': EloRanker(),
        'Bradley-Terry': BradleyTerryRanker(),
        'AgentRank': AgentRankRanker(),
    }
    
    print(f"\nRunning adversarial ordering simulation...")
    results = {}
    for name, ranker in algorithms.items():
        taus = simulate_convergence(adversarial_pairs, ranker, GT_RANKING, check_interval)
        results[name] = {'mean': np.array(taus), 'std': np.zeros(len(taus))}
    
    return results


def run_partial_data_experiment(df_top: pd.DataFrame, fractions: List[float] = [0.1, 0.25, 0.5, 1.0],
                                n_shuffles: int = 50) -> pd.DataFrame:
    """
    Test sample efficiency with partial data subsampling.
    """
    pairs = df_top[['a_idx', 'b_idx', 'winner_idx']].values
    n_total = len(pairs)
    
    algorithms = {
        'Win Count': WinCountRanker,
        'Elo': EloRanker,
        'Bradley-Terry': BradleyTerryRanker,
        'AgentRank': AgentRankRanker,
    }
    
    results = []
    
    print(f"\nRunning partial data experiment...")
    for frac in fractions:
        n_sample = int(n_total * frac)
        print(f"  Fraction {frac*100:.0f}%: {n_sample} pairs")
        
        for name, RankerClass in algorithms.items():
            taus = []
            for seed in range(n_shuffles):
                np.random.seed(seed)
                sample_idx = np.random.choice(n_total, n_sample, replace=False)
                sample_pairs = pairs[sample_idx]
                np.random.shuffle(sample_pairs)
                
                ranker = RankerClass()
                for a, b, w in sample_pairs:
                    ranker.update(int(a), int(b), int(w))
                
                scores = ranker.get_scores()
                tau = compute_kendall_tau(scores, GT_RANKING)
                taus.append(tau)
            
            results.append({
                'Algorithm': name,
                'Data Fraction': f'{frac*100:.0f}%',
                'N Pairs': n_sample,
                'Mean τ': np.mean(taus),
                'Std τ': np.std(taus)
            })
    
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description='Offline convergence simulation on Chatbot Arena')
    parser.add_argument('--hf-token', type=str, default=None, help='HuggingFace token')
    parser.add_argument('--n-shuffles', type=int, default=100, help='Number of shuffle iterations')
    parser.add_argument('--check-interval', type=int, default=10, help='Check tau every N matches')
    parser.add_argument('--save-plot', type=str, default='convergence_plot.png', help='Save plot path')
    args = parser.parse_args()
    
    # Load data
    df_top = load_top5_battles(args.hf_token)
    
    # Show ground truth
    print(f"\nGround Truth Ranking (from aggregated wins):")
    for i, model in enumerate(TOP5_MODELS):
        wins = sum((df_top['model_a'] == model) & (df_top['winner'] == 'model_a')) + \
               sum((df_top['model_b'] == model) & (df_top['winner'] == 'model_b'))
        total = sum((df_top['model_a'] == model) | (df_top['model_b'] == model))
        print(f"  {i+1}. {model}: {wins}/{total} wins ({wins/total*100:.1f}%)")
    
    # Main convergence experiment
    print("\n" + "="*60)
    print("EXPERIMENT 1: Convergence Analysis (Random Shuffle)")
    print("="*60)
    results, n_pairs, check_interval = run_convergence_experiment(
        df_top, n_shuffles=args.n_shuffles, check_interval=args.check_interval
    )
    
    # Metrics table
    metrics_df = compute_convergence_metrics(results, n_pairs, check_interval)
    print("\nConvergence Metrics:")
    print(metrics_df.to_string(index=False))
    
    # Plot
    plot_convergence_curves(results, n_pairs, check_interval, args.save_plot)
    
    # Adversarial ordering experiment
    print("\n" + "="*60)
    print("EXPERIMENT 2: Adversarial Ordering (Easy Matches First)")
    print("="*60)
    adv_results = run_adversarial_ordering(df_top, check_interval=args.check_interval)
    adv_metrics = compute_convergence_metrics(adv_results, n_pairs, check_interval)
    print("\nAdversarial Ordering Metrics:")
    print(adv_metrics.to_string(index=False))
    
    # Partial data experiment
    print("\n" + "="*60)
    print("EXPERIMENT 3: Sample Efficiency (Partial Data)")
    print("="*60)
    partial_df = run_partial_data_experiment(df_top, n_shuffles=50)
    print("\nPartial Data Results:")
    pivot = partial_df.pivot(index='Algorithm', columns='Data Fraction', values='Mean τ')
    print(pivot.to_string())
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Dataset: {len(df_top)} battles among top 5 models")
    print(f"Models: {' > '.join(TOP5_MODELS)}")
    print(f"\nBest Final τ: {metrics_df.loc[metrics_df['Final τ'].idxmax(), 'Algorithm']} "
          f"({metrics_df['Final τ'].max():.3f})")
    print(f"Fastest Convergence: {metrics_df.loc[metrics_df['Steps to τ≥0.9'].idxmin(), 'Algorithm']} "
          f"({metrics_df['Steps to τ≥0.9'].min()} steps)")


if __name__ == "__main__":
    main()
