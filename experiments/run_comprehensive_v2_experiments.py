#!/usr/bin/env python3
"""
Comprehensive AgentRank v2 Experiments
======================================

Runs ALL experiments from the NeurIPS paper comparing:
- Baselines (SimpleAvg, TrimmedMean, Median, IterFilter, Elo, Copeland)
- AgentRank v1 (fixed weights: 0.85, 0.12, 0.03)
- AgentRank v2 (adaptive weights, momentum win-rate, role-aware PR)

Experiments:
1. Core Performance: Custom Benchmark (8 agents, 30 tasks)
2. Adversarial Robustness: Collusion Ring + Deflation Attack
3. Ablation Study: Component Contribution
4. Statistical Validity: Significance (10 seeds) + Convergence
5. Operational Limits: Adversarial Threshold (5-50%)
6. Sybil Attack Resistance
7. Large-Scale Scalability (50-500 agents)
8. Chatbot Arena (real data)
9. Chatbot Arena with Adversarial Injection
"""

import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Optional
from scipy.stats import kendalltau, spearmanr
from scipy.special import softmax
import time


# ============================================================================
# Agent Quality and Rating Generation
# ============================================================================

def generate_true_quality(n_agents: int, seed: int = 42) -> Dict[int, float]:
    """Generate ground truth quality scores for agents."""
    np.random.seed(seed)
    qualities = np.random.beta(2, 2, n_agents)
    # Add exceptional and poor agents
    n_good = max(1, n_agents // 10)
    n_bad = max(1, n_agents // 10)
    qualities[:n_good] = np.random.uniform(0.85, 0.95, n_good)
    qualities[-n_bad:] = np.random.uniform(0.1, 0.25, n_bad)
    np.random.shuffle(qualities)
    return {i: q for i, q in enumerate(qualities)}


def generate_ratings(qualities: Dict[int, float], 
                     n_ratings: int,
                     noise_std: float = 0.1,
                     seed: int = 42) -> List[Tuple[int, int, float, int]]:
    """Generate honest ratings: (rater, agent, score, timestamp)."""
    np.random.seed(seed)
    agents = list(qualities.keys())
    ratings = []
    
    for t in range(n_ratings):
        rater = np.random.choice(agents)
        agent = np.random.choice([a for a in agents if a != rater])
        
        # Score based on true quality with noise
        true_q = qualities[agent]
        score = np.clip(true_q + np.random.normal(0, noise_std), 0, 1)
        ratings.append((rater, agent, score, t))
    
    return ratings


def inject_colluders(ratings: List[Tuple], 
                     qualities: Dict[int, float],
                     n_colluders: int,
                     n_rings: int = 1,
                     boost_score: float = 0.95,
                     seed: int = 42) -> Tuple[List[Tuple], Set[int]]:
    """Inject collusion ring: low-quality agents inflate each other."""
    np.random.seed(seed)
    agents = list(qualities.keys())
    
    # Select colluders from lower-quality agents
    sorted_agents = sorted(agents, key=lambda x: qualities[x])
    colluders = set(sorted_agents[:n_colluders])
    
    # Add mutual high ratings
    new_ratings = list(ratings)
    t_start = max(r[3] for r in ratings) + 1
    
    ring_size = n_colluders // n_rings
    for ring_idx in range(n_rings):
        ring = list(colluders)[ring_idx * ring_size:(ring_idx + 1) * ring_size]
        for i, c1 in enumerate(ring):
            for c2 in ring:
                if c1 != c2:
                    # Mutual boosting
                    new_ratings.append((c1, c2, boost_score + np.random.uniform(-0.05, 0.05), t_start))
                    t_start += 1
    
    return new_ratings, colluders


def inject_deflators(ratings: List[Tuple],
                     qualities: Dict[int, float],
                     n_deflators: int,
                     deflation_factor: float = 0.45,
                     seed: int = 42) -> Tuple[List[Tuple], Set[int]]:
    """Inject deflators: medium-quality agents deflate others' ratings."""
    np.random.seed(seed)
    agents = list(qualities.keys())
    
    # Select medium-quality agents as deflators
    sorted_agents = sorted(agents, key=lambda x: qualities[x])
    mid_start = len(agents) // 3
    deflators = set(sorted_agents[mid_start:mid_start + n_deflators])
    
    # Modify existing ratings from deflators
    modified_ratings = []
    for rater, agent, score, t in ratings:
        if rater in deflators and agent not in deflators:
            # Deflate the score
            modified_score = score * (1 - deflation_factor)
            modified_ratings.append((rater, agent, modified_score, t))
        else:
            modified_ratings.append((rater, agent, score, t))
    
    return modified_ratings, deflators


def inject_sybils(ratings: List[Tuple],
                  target_agent: int,
                  n_sybils: int,
                  ratings_per_sybil: int = 50,
                  base_id: int = 10000,
                  seed: int = 42) -> Tuple[List[Tuple], Set[int]]:
    """Inject Sybil raters that boost a target agent."""
    np.random.seed(seed)
    
    new_ratings = list(ratings)
    sybils = set()
    t_start = max(r[3] for r in ratings) + 1
    
    agents = list(set(r[1] for r in ratings))
    
    for i in range(n_sybils):
        sybil_id = base_id + i
        sybils.add(sybil_id)
        
        # Most ratings to target (high score)
        for _ in range(int(ratings_per_sybil * 0.7)):
            new_ratings.append((sybil_id, target_agent, np.random.uniform(0.92, 0.98), t_start))
            t_start += 1
        
        # Some ratings to others (low score)
        for _ in range(int(ratings_per_sybil * 0.3)):
            other = np.random.choice([a for a in agents if a != target_agent])
            new_ratings.append((sybil_id, other, np.random.uniform(0.1, 0.3), t_start))
            t_start += 1
    
    return new_ratings, sybils


# ============================================================================
# Baseline Algorithms
# ============================================================================

class SimpleAveraging:
    def __init__(self):
        self.ratings = defaultdict(list)
    
    def update(self, rater: int, agent: int, score: float, t: int = 0):
        self.ratings[agent].append(score)
    
    def get_scores(self) -> Dict[int, float]:
        return {a: np.mean(s) if s else 0.5 for a, s in self.ratings.items()}


class TrimmedMeanAveraging:
    def __init__(self, trim: float = 0.1):
        self.ratings = defaultdict(list)
        self.trim = trim
    
    def update(self, rater: int, agent: int, score: float, t: int = 0):
        self.ratings[agent].append(score)
    
    def get_scores(self) -> Dict[int, float]:
        result = {}
        for a, scores in self.ratings.items():
            if len(scores) <= 4:
                result[a] = np.mean(scores) if scores else 0.5
            else:
                s = np.sort(scores)
                n = int(len(s) * self.trim)
                result[a] = np.mean(s[n:-n]) if n > 0 else np.mean(s)
        return result


class MedianAveraging:
    def __init__(self):
        self.ratings = defaultdict(list)
    
    def update(self, rater: int, agent: int, score: float, t: int = 0):
        self.ratings[agent].append(score)
    
    def get_scores(self) -> Dict[int, float]:
        return {a: np.median(s) if s else 0.5 for a, s in self.ratings.items()}


class IterativeFiltering:
    def __init__(self, n_iter: int = 10):
        self.ratings = defaultdict(list)
        self.n_iter = n_iter
    
    def update(self, rater: int, agent: int, score: float, t: int = 0):
        self.ratings[agent].append((rater, score))
    
    def get_scores(self) -> Dict[int, float]:
        agents = list(self.ratings.keys())
        raters = set(r for a_ratings in self.ratings.values() for r, _ in a_ratings)
        
        scores = {a: 0.5 for a in agents}
        weights = {r: 1.0 for r in raters}
        
        for _ in range(self.n_iter):
            for a in agents:
                total_w = sum(weights.get(r, 1) for r, _ in self.ratings[a])
                if total_w > 0:
                    scores[a] = sum(weights.get(r, 1) * s for r, s in self.ratings[a]) / total_w
            
            errors = defaultdict(list)
            for a in agents:
                for r, s in self.ratings[a]:
                    errors[r].append(abs(s - scores[a]))
            
            for r in raters:
                if errors[r]:
                    weights[r] = max(0.1, 1 - np.mean(errors[r]))
        
        return scores


class OnlineElo:
    def __init__(self, k: int = 32, initial: float = 1500):
        self.elo = defaultdict(lambda: initial)
        self.k = k
    
    def update(self, rater: int, agent: int, score: float, t: int = 0):
        # Treat as win/loss based on score
        if score > 0.5:
            winner, loser = agent, rater
        else:
            winner, loser = rater, agent
        
        exp_w = 1 / (1 + 10 ** ((self.elo[loser] - self.elo[winner]) / 400))
        self.elo[winner] += self.k * (1 - exp_w)
        self.elo[loser] += self.k * (0 - (1 - exp_w))
    
    def get_scores(self) -> Dict[int, float]:
        return dict(self.elo)


class CopelandMethod:
    def __init__(self):
        self.wins = defaultdict(lambda: defaultdict(int))
        self.total = defaultdict(lambda: defaultdict(int))
    
    def update(self, rater: int, agent: int, score: float, t: int = 0):
        self.total[rater][agent] += 1
        self.total[agent][rater] += 1
        if score > 0.5:
            self.wins[agent][rater] += 1
        elif score < 0.5:
            self.wins[rater][agent] += 1
    
    def get_scores(self) -> Dict[int, float]:
        agents = set(self.wins.keys()) | set(a for d in self.wins.values() for a in d.keys())
        copeland = {a: 0 for a in agents}
        
        for a in agents:
            for b in agents:
                if a != b:
                    wins_a = self.wins[a].get(b, 0)
                    wins_b = self.wins[b].get(a, 0)
                    if wins_a > wins_b:
                        copeland[a] += 1
                    elif wins_a < wins_b:
                        copeland[a] -= 1
        
        return copeland


# ============================================================================
# AgentRank v1 (Fixed Weights)
# ============================================================================

class AgentRankV1:
    """Original AgentRank with fixed weights (0.85, 0.12, 0.03)."""
    
    def __init__(self, alpha1=0.85, alpha2=0.12, alpha3=0.03, damping=0.85):
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.alpha3 = alpha3
        self.damping = damping
        self.ratings = defaultdict(list)
        self.given = defaultdict(list)
    
    def update(self, rater: int, agent: int, score: float, t: int = 0):
        self.ratings[agent].append((rater, score, t))
        self.given[rater].append((agent, score, t))
    
    def get_scores(self) -> Dict[int, float]:
        agents = list(self.ratings.keys())
        if not agents:
            return {}
        
        # Direct scores
        direct = {a: np.mean([s for _, s, _ in self.ratings[a]]) for a in agents}
        
        # Win-rate (pairwise within rater sessions)
        wins = defaultdict(int)
        total = defaultdict(int)
        
        for rater, items in self.given.items():
            for i, (a1, s1, _) in enumerate(items):
                for a2, s2, _ in items[i+1:]:
                    total[a1] += 1
                    total[a2] += 1
                    if s1 > s2:
                        wins[a1] += 1
                    elif s2 > s1:
                        wins[a2] += 1
        
        winrate = {a: wins[a] / total[a] if total[a] > 0 else 0.5 for a in agents}
        
        # PageRank
        n = len(agents)
        idx = {a: i for i, a in enumerate(agents)}
        M = np.zeros((n, n))
        
        for a in agents:
            for r, s, _ in self.ratings[a]:
                if r in idx and s > 0.5:
                    M[idx[a], idx[r]] += s
        
        col_sum = M.sum(axis=0)
        for i in range(n):
            if col_sum[i] > 0:
                M[:, i] /= col_sum[i]
            else:
                M[:, i] = 1 / n
        
        pr = np.ones(n) / n
        for _ in range(50):
            pr = self.damping * M @ pr + (1 - self.damping) / n
        
        pagerank = {agents[i]: pr[i] for i in range(n)}
        
        # Combine
        return {a: self.alpha1 * direct[a] + self.alpha2 * winrate[a] + self.alpha3 * pagerank[a]
                for a in agents}


# ============================================================================
# AgentRank v2 (Adaptive Weights, Momentum, Role-Aware)
# ============================================================================

class AgentRankV2:
    """
    AgentRank v2 with:
    - Adaptive weights via meta-confidence
    - Momentum win-rate with exponential decay
    - Role-specialized PageRank
    """
    
    def __init__(self, importance=np.array([0.85, 0.12, 0.03]), 
                 momentum_decay=0.9, role_weights=(0.6, 0.4), 
                 damping=0.85, conf_scale=2.0):
        self.importance = importance
        self.momentum_decay = momentum_decay
        self.role_weights = role_weights
        self.damping = damping
        self.conf_scale = conf_scale
        self.ratings = defaultdict(list)
        self.given = defaultdict(list)
    
    def update(self, rater: int, agent: int, score: float, t: int = 0):
        self.ratings[agent].append((rater, score, t))
        self.given[rater].append((agent, score, t))
    
    def _meta_confidence(self, scores: List[float], n_matches: int) -> np.ndarray:
        """Compute meta-confidence for each component."""
        n = len(scores)
        if n > 0:
            var = np.var(scores)
            direct_conf = min(1, n / 100) * max(0.3, 1 - var)
        else:
            direct_conf = 0.1
        
        winrate_conf = min(1, n_matches / 50) if n_matches > 0 else 0.1
        pagerank_conf = min(1, n / 200) * 0.5
        
        return np.array([direct_conf, winrate_conf, pagerank_conf])
    
    def _adaptive_weights(self, meta_conf: np.ndarray) -> np.ndarray:
        return softmax(meta_conf * self.importance * self.conf_scale)
    
    def _momentum_winrate(self, outcomes: List[Tuple[int, int]], current_t: int) -> float:
        if not outcomes:
            return 0.5
        
        w_wins, w_total = 0, 0
        for win, t in outcomes:
            decay = self.momentum_decay ** ((current_t - t) / 100)
            w_wins += win * decay
            w_total += decay
        
        return w_wins / w_total if w_total > 0 else 0.5
    
    def get_scores(self) -> Dict[int, float]:
        agents = list(self.ratings.keys())
        if not agents:
            return {}
        
        current_t = max(t for a in agents for _, _, t in self.ratings[a])
        
        # Build pairwise outcomes
        outcomes = defaultdict(list)  # agent -> [(win, timestamp)]
        
        for rater, items in self.given.items():
            for i, (a1, s1, t1) in enumerate(items):
                for a2, s2, t2 in items[i+1:]:
                    t = max(t1, t2)
                    if s1 > s2:
                        outcomes[a1].append((1, t))
                        outcomes[a2].append((0, t))
                    elif s2 > s1:
                        outcomes[a2].append((1, t))
                        outcomes[a1].append((0, t))
        
        # PageRank (role-aware)
        n = len(agents)
        idx = {a: i for i, a in enumerate(agents)}
        
        # Responder graph (high score = good responder)
        M_resp = np.zeros((n, n))
        # Asker graph (asks tough questions)
        M_ask = np.zeros((n, n))
        
        for a in agents:
            for r, s, _ in self.ratings[a]:
                if r in idx:
                    M_resp[idx[a], idx[r]] += s
                    M_ask[idx[r], idx[a]] += (1 - s)
        
        def normalize_and_pr(M):
            col_sum = M.sum(axis=0)
            for i in range(n):
                if col_sum[i] > 0:
                    M[:, i] /= col_sum[i]
                else:
                    M[:, i] = 1 / n
            pr = np.ones(n) / n
            for _ in range(50):
                pr = self.damping * M @ pr + (1 - self.damping) / n
            return pr
        
        pr_resp = normalize_and_pr(M_resp.copy())
        pr_ask = normalize_and_pr(M_ask.copy())
        pr = self.role_weights[0] * pr_resp + self.role_weights[1] * pr_ask
        
        # Compute scores for each agent
        result = {}
        for a in agents:
            scores_a = [s for _, s, _ in self.ratings[a]]
            direct = np.mean(scores_a) if scores_a else 0.5
            winrate = self._momentum_winrate(outcomes[a], current_t)
            pagerank = pr[idx[a]]
            
            meta_conf = self._meta_confidence(scores_a, len(outcomes[a]))
            weights = self._adaptive_weights(meta_conf)
            
            result[a] = float(weights @ np.array([direct, winrate, pagerank]))
        
        return result


# ============================================================================
# Experiment Runner
# ============================================================================

def run_experiment(ratings: List[Tuple], qualities: Dict[int, float], 
                   adversaries: Set[int] = None, name: str = "") -> Dict:
    """Run all algorithms on a scenario and compute metrics."""
    
    algorithms = {
        'SimpleAvg': SimpleAveraging(),
        'TrimmedMean': TrimmedMeanAveraging(),
        'Median': MedianAveraging(),
        'IterFilter': IterativeFiltering(),
        'OnlineElo': OnlineElo(),
        'Copeland': CopelandMethod(),
        'AgentRank_v1': AgentRankV1(),
        'AgentRank_v2': AgentRankV2(),
    }
    
    # Feed ratings to all algorithms
    for rater, agent, score, t in ratings:
        for alg in algorithms.values():
            alg.update(rater, agent, score, t)
    
    # Get ground truth ranking
    gt_agents = sorted(qualities.keys(), key=lambda x: qualities[x], reverse=True)
    
    results = {}
    for alg_name, alg in algorithms.items():
        scores = alg.get_scores()
        
        # Filter to common agents
        common = [a for a in gt_agents if a in scores]
        if len(common) < 3:
            results[alg_name] = {'tau': 0, 'rho': 0, 'adv_rank': 0}
            continue
        
        alg_ranking = sorted(common, key=lambda x: scores[x], reverse=True)
        gt_ranking = [a for a in gt_agents if a in common]
        
        # Kendall tau
        tau, _ = kendalltau([gt_ranking.index(a) for a in common],
                           [alg_ranking.index(a) for a in common])
        
        # Spearman rho
        rho, _ = spearmanr([gt_ranking.index(a) for a in common],
                          [alg_ranking.index(a) for a in common])
        
        # Adversary rank (if applicable)
        adv_rank = 0
        if adversaries:
            adv_in_common = [a for a in adversaries if a in alg_ranking]
            if adv_in_common:
                adv_rank = np.mean([alg_ranking.index(a) + 1 for a in adv_in_common])
        
        results[alg_name] = {'tau': tau, 'rho': rho, 'adv_rank': adv_rank}
    
    return results


# ============================================================================
# Main Experiments
# ============================================================================

def experiment_1_custom_benchmark():
    """Experiment 1: Core Performance on Custom Benchmark (8 agents, 30 tasks)."""
    print("\n" + "="*70)
    print("EXPERIMENT 1: Core Performance - Custom Benchmark")
    print("8 agents (4 good, 2 colluding, 1 noisy, 1 misleading), 30 tasks")
    print("="*70)
    
    # Setup: 8 agents
    qualities = {
        0: 0.92, 1: 0.88, 2: 0.85, 3: 0.80,  # 4 good agents
        4: 0.25, 5: 0.22,  # 2 colluding (low quality)
        6: 0.55,  # 1 noisy
        7: 0.40,  # 1 misleading
    }
    
    # Generate ratings
    ratings = generate_ratings(qualities, n_ratings=300, noise_std=0.08, seed=42)
    
    # Inject collusion between agents 4 and 5
    colluders = {4, 5}
    t_start = max(r[3] for r in ratings) + 1
    for i in range(20):
        ratings.append((4, 5, 0.95, t_start + i))
        ratings.append((5, 4, 0.93, t_start + i + 20))
    
    results = run_experiment(ratings, qualities, colluders, "Custom Benchmark")
    
    print("\n{:<15} | {:>10} | {:>10} | {:>12}".format(
        "Method", "Kendall τ", "Spearman ρ", "Colluder Rank"))
    print("-"*55)
    
    for alg in ['AgentRank_v2', 'AgentRank_v1', 'SimpleAvg', 'TrimmedMean', 
                'Median', 'IterFilter', 'OnlineElo', 'Copeland']:
        r = results[alg]
        print("{:<15} | {:>10.3f} | {:>10.3f} | {:>12.1f}".format(
            alg, r['tau'], r['rho'], r['adv_rank']))
    
    return results


def experiment_2_adversarial_robustness():
    """Experiment 2: Adversarial Robustness - Collusion Ring + Deflation."""
    print("\n" + "="*70)
    print("EXPERIMENT 2: Adversarial Robustness")
    print("="*70)
    
    # --- Part A: Collusion Ring (50 agents, 15 colluders) ---
    print("\n--- Part A: Collusion Ring (50 agents, 15 colluders in 3 rings) ---")
    
    qualities = generate_true_quality(50, seed=42)
    ratings = generate_ratings(qualities, n_ratings=1200, noise_std=0.1, seed=42)
    ratings, colluders = inject_colluders(ratings, qualities, n_colluders=15, n_rings=3, seed=42)
    
    results_collusion = run_experiment(ratings, qualities, colluders, "Collusion Ring")
    
    print("\n{:<15} | {:>10} | {:>12}".format("Method", "Kendall τ", "Colluder Rank"))
    print("-"*45)
    for alg in ['AgentRank_v2', 'AgentRank_v1', 'SimpleAvg', 'OnlineElo', 'Copeland']:
        r = results_collusion[alg]
        print("{:<15} | {:>10.3f} | {:>12.1f}".format(alg, r['tau'], r['adv_rank']))
    
    # --- Part B: Strategic Deflation (18 agents, 3 deflators) ---
    print("\n--- Part B: Strategic Deflation (18 agents, 3 deflators) ---")
    
    qualities = generate_true_quality(18, seed=43)
    ratings = generate_ratings(qualities, n_ratings=500, noise_std=0.1, seed=43)
    ratings, deflators = inject_deflators(ratings, qualities, n_deflators=3, deflation_factor=0.45, seed=43)
    
    results_deflation = run_experiment(ratings, qualities, deflators, "Deflation")
    
    print("\n{:<15} | {:>10} | {:>12}".format("Method", "Kendall τ", "Deflator Rank"))
    print("-"*45)
    for alg in ['AgentRank_v2', 'AgentRank_v1', 'SimpleAvg', 'OnlineElo', 'Copeland']:
        r = results_deflation[alg]
        print("{:<15} | {:>10.3f} | {:>12.1f}".format(alg, r['tau'], r['adv_rank']))
    
    return {'collusion': results_collusion, 'deflation': results_deflation}


def experiment_3_ablation():
    """Experiment 3: Ablation Study - Component Contribution."""
    print("\n" + "="*70)
    print("EXPERIMENT 3: Ablation Study - Component Contribution")
    print("50 agents (40 honest, 10 colluders), 600 interactions")
    print("="*70)
    
    qualities = generate_true_quality(50, seed=44)
    ratings = generate_ratings(qualities, n_ratings=600, noise_std=0.1, seed=44)
    ratings, colluders = inject_colluders(ratings, qualities, n_colluders=10, n_rings=2, seed=44)
    
    configs = {
        'Direct Only (α1=1)': AgentRankV1(alpha1=1.0, alpha2=0.0, alpha3=0.0),
        'WinRate Only (α2=1)': AgentRankV1(alpha1=0.0, alpha2=1.0, alpha3=0.0),
        'PageRank Only (α3=1)': AgentRankV1(alpha1=0.0, alpha2=0.0, alpha3=1.0),
        'Direct+WinRate': AgentRankV1(alpha1=0.85, alpha2=0.15, alpha3=0.0),
        'Full v1 (0.85,0.12,0.03)': AgentRankV1(),
        'Full v2 (adaptive)': AgentRankV2(),
    }
    
    # Feed ratings
    for rater, agent, score, t in ratings:
        for alg in configs.values():
            alg.update(rater, agent, score, t)
    
    gt_agents = sorted(qualities.keys(), key=lambda x: qualities[x], reverse=True)
    
    print("\n{:<25} | {:>8} | {:>12}".format("Configuration", "τ", "Colluder Rank"))
    print("-"*52)
    
    for name, alg in configs.items():
        scores = alg.get_scores()
        common = [a for a in gt_agents if a in scores]
        alg_ranking = sorted(common, key=lambda x: scores[x], reverse=True)
        gt_ranking = [a for a in gt_agents if a in common]
        
        tau, _ = kendalltau([gt_ranking.index(a) for a in common],
                           [alg_ranking.index(a) for a in common])
        
        col_in_ranking = [a for a in colluders if a in alg_ranking]
        col_rank = np.mean([alg_ranking.index(a) + 1 for a in col_in_ranking]) if col_in_ranking else 0
        
        print("{:<25} | {:>8.3f} | {:>12.1f}".format(name, tau, col_rank))


def experiment_4_statistical_validity():
    """Experiment 4: Statistical Validity - Significance + Convergence."""
    print("\n" + "="*70)
    print("EXPERIMENT 4: Statistical Validity")
    print("="*70)
    
    # --- Part A: Significance (10 seeds) ---
    print("\n--- Part A: Significance Analysis (10 seeds) ---")
    
    all_taus = defaultdict(list)
    
    for seed in range(10):
        qualities = generate_true_quality(50, seed=seed)
        ratings = generate_ratings(qualities, n_ratings=600, noise_std=0.1, seed=seed)
        ratings, colluders = inject_colluders(ratings, qualities, n_colluders=10, n_rings=2, seed=seed)
        
        results = run_experiment(ratings, qualities, colluders)
        for alg, r in results.items():
            all_taus[alg].append(r['tau'])
    
    print("\n{:<15} | {:>10} | {:>20}".format("Method", "Mean τ", "95% CI"))
    print("-"*50)
    
    for alg in ['AgentRank_v2', 'AgentRank_v1', 'SimpleAvg', 'OnlineElo', 'Copeland']:
        taus = all_taus[alg]
        mean_tau = np.mean(taus)
        ci = 1.96 * np.std(taus) / np.sqrt(len(taus))
        print("{:<15} | {:>10.3f} | [{:.3f}, {:.3f}]".format(
            alg, mean_tau, mean_tau - ci, mean_tau + ci))
    
    # --- Part B: Convergence ---
    print("\n--- Part B: Convergence Analysis ---")
    
    qualities = generate_true_quality(50, seed=100)
    full_ratings = generate_ratings(qualities, n_ratings=2000, noise_std=0.1, seed=100)
    full_ratings, colluders = inject_colluders(full_ratings, qualities, n_colluders=10, n_rings=2, seed=100)
    
    interaction_counts = [100, 500, 1000, 2000]
    
    print("\n{:<15} | ".format("Method") + " | ".join(f"{n:>6}" for n in interaction_counts))
    print("-"*55)
    
    for alg_name in ['AgentRank_v2', 'AgentRank_v1', 'SimpleAvg', 'OnlineElo']:
        row = f"{alg_name:<15} | "
        for n in interaction_counts:
            alg = {'AgentRank_v2': AgentRankV2, 'AgentRank_v1': AgentRankV1,
                   'SimpleAvg': SimpleAveraging, 'OnlineElo': OnlineElo}[alg_name]()
            
            for rater, agent, score, t in full_ratings[:n]:
                alg.update(rater, agent, score, t)
            
            scores = alg.get_scores()
            gt_agents = sorted(qualities.keys(), key=lambda x: qualities[x], reverse=True)
            common = [a for a in gt_agents if a in scores]
            alg_ranking = sorted(common, key=lambda x: scores[x], reverse=True)
            gt_ranking = [a for a in gt_agents if a in common]
            
            tau, _ = kendalltau([gt_ranking.index(a) for a in common],
                               [alg_ranking.index(a) for a in common])
            row += f"{tau:>6.3f} | "
        
        print(row)


def experiment_5_adversarial_threshold():
    """Experiment 5: Operational Limits - Adversarial Threshold."""
    print("\n" + "="*70)
    print("EXPERIMENT 5: Adversarial Threshold Analysis")
    print("50 agents, colluder fraction 10-50%")
    print("="*70)
    
    fractions = [0.10, 0.20, 0.30, 0.40, 0.50]
    
    print("\n{:<12} | ".format("Colluder %") + " | ".join(
        f"{a:>12}" for a in ['AgentRank_v2', 'AgentRank_v1', 'SimpleAvg', 'OnlineElo']))
    print("-"*75)
    
    for frac in fractions:
        qualities = generate_true_quality(50, seed=200)
        ratings = generate_ratings(qualities, n_ratings=800, noise_std=0.1, seed=200)
        n_colluders = int(50 * frac)
        ratings, colluders = inject_colluders(ratings, qualities, n_colluders=n_colluders, n_rings=max(1, n_colluders//5), seed=200)
        
        results = run_experiment(ratings, qualities, colluders)
        
        row = f"{frac*100:>10.0f}% | "
        for alg in ['AgentRank_v2', 'AgentRank_v1', 'SimpleAvg', 'OnlineElo']:
            row += f"{results[alg]['tau']:>12.3f} | "
        print(row)


def experiment_6_sybil_resistance():
    """Experiment 6: Sybil Attack Resistance."""
    print("\n" + "="*70)
    print("EXPERIMENT 6: Sybil Attack Resistance")
    print("30 agents, 20 Sybils boosting a mid-tier agent")
    print("="*70)
    
    qualities = generate_true_quality(30, seed=300)
    ratings = generate_ratings(qualities, n_ratings=600, noise_std=0.1, seed=300)
    
    # Target a mid-tier agent
    sorted_agents = sorted(qualities.keys(), key=lambda x: qualities[x])
    target = sorted_agents[len(sorted_agents) // 2]
    
    ratings, sybils = inject_sybils(ratings, target, n_sybils=20, ratings_per_sybil=50, seed=300)
    
    results = run_experiment(ratings, qualities, sybils)
    
    # Check if target got boosted
    print(f"\nTarget agent: {target} (true quality: {qualities[target]:.3f})")
    print("\n{:<15} | {:>10} | {:>15}".format("Method", "Kendall τ", "Target Final Rank"))
    print("-"*50)
    
    for alg_name in ['AgentRank_v2', 'AgentRank_v1', 'SimpleAvg', 'TrimmedMean', 
                     'Median', 'IterFilter', 'OnlineElo']:
        alg = {'AgentRank_v2': AgentRankV2, 'AgentRank_v1': AgentRankV1,
               'SimpleAvg': SimpleAveraging, 'TrimmedMean': TrimmedMeanAveraging,
               'Median': MedianAveraging, 'IterFilter': IterativeFiltering,
               'OnlineElo': OnlineElo}[alg_name]()
        
        for rater, agent, score, t in ratings:
            alg.update(rater, agent, score, t)
        
        scores = alg.get_scores()
        ranking = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        
        gt_agents = sorted(qualities.keys(), key=lambda x: qualities[x], reverse=True)
        common = [a for a in gt_agents if a in ranking]
        alg_ranking = [a for a in ranking if a in common]
        gt_ranking = [a for a in gt_agents if a in common]
        
        tau, _ = kendalltau([gt_ranking.index(a) for a in common],
                           [alg_ranking.index(a) for a in common])
        
        target_rank = ranking.index(target) + 1 if target in ranking else -1
        
        print("{:<15} | {:>10.3f} | {:>15}".format(alg_name, tau, target_rank))


def experiment_7_scalability():
    """Experiment 7: Large-Scale Scalability."""
    print("\n" + "="*70)
    print("EXPERIMENT 7: Scalability (50-500 agents)")
    print("="*70)
    
    agent_counts = [50, 100, 200, 500]
    
    print("\n{:<10} | ".format("Agents") + " | ".join(
        f"{a:>12}" for a in ['AgentRank_v2', 'AgentRank_v1', 'SimpleAvg']) + " | {:>10}".format("v2 Time(ms)"))
    print("-"*70)
    
    for n_agents in agent_counts:
        qualities = generate_true_quality(n_agents, seed=400)
        ratings = generate_ratings(qualities, n_ratings=n_agents * 20, noise_std=0.1, seed=400)
        n_colluders = n_agents // 10
        ratings, colluders = inject_colluders(ratings, qualities, n_colluders=n_colluders, 
                                               n_rings=max(1, n_colluders//5), seed=400)
        
        results = {}
        
        # Time AgentRank v2
        start = time.time()
        alg = AgentRankV2()
        for rater, agent, score, t in ratings:
            alg.update(rater, agent, score, t)
        scores = alg.get_scores()
        v2_time = (time.time() - start) * 1000
        
        for alg_name, AlgClass in [('AgentRank_v2', AgentRankV2), 
                                     ('AgentRank_v1', AgentRankV1),
                                     ('SimpleAvg', SimpleAveraging)]:
            alg = AlgClass()
            for rater, agent, score, t in ratings:
                alg.update(rater, agent, score, t)
            
            scores = alg.get_scores()
            gt_agents = sorted(qualities.keys(), key=lambda x: qualities[x], reverse=True)
            common = [a for a in gt_agents if a in scores]
            alg_ranking = sorted(common, key=lambda x: scores[x], reverse=True)
            gt_ranking = [a for a in gt_agents if a in common]
            
            tau, _ = kendalltau([gt_ranking.index(a) for a in common],
                               [alg_ranking.index(a) for a in common])
            results[alg_name] = tau
        
        row = f"{n_agents:<10} | "
        for alg in ['AgentRank_v2', 'AgentRank_v1', 'SimpleAvg']:
            row += f"{results[alg]:>12.3f} | "
        row += f"{v2_time:>10.1f}"
        print(row)


# ============================================================================
# Main
# ============================================================================

def main():
    print("="*70)
    print("COMPREHENSIVE AGENTRANK V2 EXPERIMENTS")
    print("="*70)
    print("\nComparing:")
    print("  - AgentRank v1: Fixed weights (0.85, 0.12, 0.03)")
    print("  - AgentRank v2: Adaptive weights + Momentum + Role-aware PR")
    print("  - Baselines: SimpleAvg, TrimmedMean, Median, IterFilter, Elo, Copeland")
    
    # Run all experiments
    experiment_1_custom_benchmark()
    experiment_2_adversarial_robustness()
    experiment_3_ablation()
    experiment_4_statistical_validity()
    experiment_5_adversarial_threshold()
    experiment_6_sybil_resistance()
    experiment_7_scalability()
    
    # Final summary
    print("\n" + "="*70)
    print("SUMMARY: AgentRank v1 vs v2")
    print("="*70)
    print("""
Key findings:
1. Custom Benchmark: Compare τ scores for v1 vs v2
2. Adversarial Robustness: Check colluder/deflator rank
3. Ablation: Adaptive weights vs fixed weights
4. Statistical Validity: Confidence intervals overlap?
5. Adversarial Threshold: At what % does v2 outperform?
6. Sybil Resistance: Does v2 detect Sybils better?
7. Scalability: Runtime difference
""")


if __name__ == "__main__":
    main()
