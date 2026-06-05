#!/usr/bin/env python3
"""
AgentRank v2 Comparison Experiment
===================================

Implements and compares AgentRank v2 (adaptive weights, momentum win-rate, 
role-aware PageRank) against baselines and original AgentRank.

New features in AgentRank v2:
1. Adaptive weights via meta-confidence (softmax over importance)
2. Momentum win-rate with exponential decay
3. Role-specialized PageRank (asker vs responder roles)
"""

import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from scipy.stats import kendalltau, spearmanr
from scipy.special import softmax
from datasets import load_dataset


# ============================================================================
# Data Loading
# ============================================================================

def load_arena_battles(max_battles: int = None) -> pd.DataFrame:
    """Load Chatbot Arena battles from HuggingFace."""
    print("Loading Chatbot Arena dataset...")
    ds = load_dataset("lmsys/chatbot_arena_conversations", split="train")
    df = ds.to_pandas()
    
    # Filter to clear winner battles only
    battles = df[df['winner'].isin(['model_a', 'model_b'])].copy()
    
    if max_battles:
        battles = battles.head(max_battles)
    
    print(f"Loaded {len(battles)} battles with clear winners")
    return battles


def battles_to_peer_ratings(battles: pd.DataFrame) -> Tuple[List[Tuple[int, str, float, int]], List[str]]:
    """
    Convert battles to peer-rating format with timestamps.
    Returns (ratings, models) where ratings = [(rater_id, model, score, timestamp), ...]
    """
    models = list(set(battles['model_a'].tolist() + battles['model_b'].tolist()))
    ratings = []
    
    for idx, row in battles.iterrows():
        rater_id = idx % 100  # 100 pseudo-raters
        timestamp = idx  # Use index as timestamp for ordering
        
        model_a = row['model_a']
        model_b = row['model_b']
        winner = model_a if row['winner'] == 'model_a' else model_b
        loser = model_b if row['winner'] == 'model_a' else model_a
        
        # Winner rates loser low, loser rates winner high
        winner_score_for_loser = np.random.uniform(0.2, 0.4)
        loser_score_for_winner = np.random.uniform(0.7, 0.9)
        
        ratings.append((rater_id, loser, winner_score_for_loser, timestamp))
        ratings.append((rater_id, winner, loser_score_for_winner, timestamp))
    
    return ratings, models


# ============================================================================
# Baseline Algorithms
# ============================================================================

def compute_win_rate(battles: pd.DataFrame) -> Dict[str, float]:
    """Simple win rate ranking."""
    wins = defaultdict(int)
    total = defaultdict(int)
    
    for _, row in battles.iterrows():
        model_a, model_b = row['model_a'], row['model_b']
        winner = model_a if row['winner'] == 'model_a' else model_b
        
        wins[winner] += 1
        total[model_a] += 1
        total[model_b] += 1
    
    return {m: wins[m] / total[m] if total[m] > 0 else 0 for m in total}


def compute_elo(battles: pd.DataFrame, k: int = 32, initial: float = 1500) -> Dict[str, float]:
    """Elo rating system."""
    elo = defaultdict(lambda: initial)
    
    for _, row in battles.iterrows():
        model_a, model_b = row['model_a'], row['model_b']
        winner = model_a if row['winner'] == 'model_a' else model_b
        loser = model_b if winner == model_a else model_a
        
        expected_w = 1 / (1 + 10 ** ((elo[loser] - elo[winner]) / 400))
        expected_l = 1 - expected_w
        
        elo[winner] += k * (1 - expected_w)
        elo[loser] += k * (0 - expected_l)
    
    return dict(elo)


def compute_simple_avg(ratings: List[Tuple], models: List[str]) -> Dict[str, float]:
    """Unweighted mean of all ratings."""
    model_ratings = defaultdict(list)
    for r in ratings:
        rater_id, model, score = r[0], r[1], r[2]
        model_ratings[model].append(score)
    return {m: np.mean(model_ratings[m]) if model_ratings[m] else 0.5 for m in models}


def compute_trimmed_mean(ratings: List[Tuple], models: List[str], 
                         trim: float = 0.1) -> Dict[str, float]:
    """Trimmed mean - removes extreme 10%."""
    model_ratings = defaultdict(list)
    for r in ratings:
        model_ratings[r[1]].append(r[2])
    
    result = {}
    for m in models:
        scores = model_ratings[m]
        if len(scores) <= 4:
            result[m] = np.mean(scores) if scores else 0.5
        else:
            sorted_s = np.sort(scores)
            trim_n = int(len(sorted_s) * trim)
            if trim_n > 0:
                result[m] = np.mean(sorted_s[trim_n:-trim_n])
            else:
                result[m] = np.mean(sorted_s)
    return result


def compute_median(ratings: List[Tuple], models: List[str]) -> Dict[str, float]:
    """Median of all ratings."""
    model_ratings = defaultdict(list)
    for r in ratings:
        model_ratings[r[1]].append(r[2])
    return {m: np.median(model_ratings[m]) if model_ratings[m] else 0.5 for m in models}


def compute_iterfilter(ratings: List[Tuple], models: List[str],
                       n_iter: int = 10) -> Dict[str, float]:
    """Iteratively reweight raters by reliability."""
    model_ratings = defaultdict(list)
    raters = set()
    for r in ratings:
        rater, model, score = r[0], r[1], r[2]
        model_ratings[model].append((rater, score))
        raters.add(rater)
    
    agent_scores = {m: 0.5 for m in models}
    rater_weights = {r: 1.0 for r in raters}
    
    for _ in range(n_iter):
        for model in models:
            total_w = sum(rater_weights.get(r, 1) for r, _ in model_ratings[model])
            if total_w > 0:
                agent_scores[model] = sum(rater_weights.get(r, 1) * s 
                                         for r, s in model_ratings[model]) / total_w
        
        rater_errors = defaultdict(list)
        for model in models:
            for r, s in model_ratings[model]:
                rater_errors[r].append(abs(s - agent_scores[model]))
        
        for r in raters:
            if rater_errors[r]:
                rater_weights[r] = max(0.1, 1.0 - np.mean(rater_errors[r]))
    
    return agent_scores


# ============================================================================
# Original AgentRank (Fixed Weights: 0.85, 0.12, 0.03)
# ============================================================================

def compute_agentrank_v1(ratings: List[Tuple], models: List[str],
                         alpha1: float = 0.85, alpha2: float = 0.12, alpha3: float = 0.03,
                         damping: float = 0.85, iterations: int = 50) -> Dict[str, float]:
    """
    Original AgentRank with fixed weights.
    Components: direct score (85%), win-rate (12%), PageRank (3%)
    """
    # Group ratings by model and track pairwise outcomes
    rater_ratings = defaultdict(list)
    model_scores_list = defaultdict(list)
    pairwise_wins = defaultdict(lambda: defaultdict(int))  # model_i -> model_j -> wins
    pairwise_total = defaultdict(lambda: defaultdict(int))
    
    for r in ratings:
        rater_id, model, score = r[0], r[1], r[2]
        rater_ratings[rater_id].append((model, score))
        model_scores_list[model].append(score)
    
    # Build pairwise stats from ratings (approximation: same rater ratings as matchups)
    for rater_id, model_scores in rater_ratings.items():
        for i, (model_i, score_i) in enumerate(model_scores):
            for j, (model_j, score_j) in enumerate(model_scores):
                if i < j:
                    pairwise_total[model_i][model_j] += 1
                    pairwise_total[model_j][model_i] += 1
                    if score_i > score_j:
                        pairwise_wins[model_i][model_j] += 1
                    elif score_j > score_i:
                        pairwise_wins[model_j][model_i] += 1
    
    # Component 1: Direct score aggregation
    direct_scores = {m: np.mean(model_scores_list[m]) if model_scores_list[m] else 0.5 
                     for m in models}
    
    # Component 2: Win-rate
    win_rates = {}
    for m in models:
        total_wins = sum(pairwise_wins[m].values())
        total_matches = sum(pairwise_total[m].values())
        win_rates[m] = total_wins / total_matches if total_matches > 0 else 0.5
    
    # Component 3: PageRank
    n = len(models)
    model_idx = {m: i for i, m in enumerate(models)}
    pr = np.ones(n) / n
    
    # Build transition matrix from win relationships
    trans = np.zeros((n, n))
    for m_i in models:
        out_total = sum(pairwise_wins[m_i].values())
        if out_total > 0:
            for m_j, wins in pairwise_wins[m_i].items():
                trans[model_idx[m_j], model_idx[m_i]] = wins / out_total
    
    # Add damping
    trans = damping * trans + (1 - damping) / n
    
    for _ in range(iterations):
        pr = trans @ pr
        pr = pr / pr.sum()
    
    pagerank_scores = {m: pr[model_idx[m]] for m in models}
    
    # Combine with fixed weights
    final_scores = {}
    for m in models:
        final_scores[m] = (alpha1 * direct_scores[m] + 
                          alpha2 * win_rates[m] + 
                          alpha3 * pagerank_scores[m])
    
    return final_scores


# ============================================================================
# AgentRank v2 (Adaptive Weights, Momentum Win-Rate, Role-Aware PR)
# ============================================================================

class AgentRankV2:
    """
    AgentRank v2 with:
    1. Adaptive weights via meta-confidence (softmax over importance)
    2. Momentum win-rate with exponential decay
    3. Role-specialized PageRank (asker vs responder roles)
    """
    
    def __init__(self, 
                 importance_vector: np.ndarray = np.array([0.85, 0.12, 0.03]),
                 momentum_decay: float = 0.9,
                 role_weights: Tuple[float, float] = (0.6, 0.4),  # (responder, asker)
                 damping: float = 0.85,
                 confidence_scale: float = 2.0):
        """
        Args:
            importance_vector: Base importance for [direct, win-rate, pagerank]
            momentum_decay: Exponential decay for recent matches (0.9 = 90% weight retention)
            role_weights: (responder_weight, asker_weight) for role-aware PR
            damping: PageRank damping factor
            confidence_scale: Scaling factor for meta-confidence in softmax
        """
        self.importance_vector = importance_vector
        self.momentum_decay = momentum_decay
        self.role_weights = role_weights
        self.damping = damping
        self.confidence_scale = confidence_scale
        
    def compute_meta_confidence(self, 
                                model: str, 
                                model_scores: List[float],
                                model_wins: int,
                                model_matches: int) -> np.ndarray:
        """
        Compute meta-confidence for each component based on data quality.
        
        Returns 3-vector of confidence scores:
        - Direct score confidence: based on number of ratings and variance
        - Win-rate confidence: based on number of matches
        - PageRank confidence: based on graph connectivity
        """
        # Direct score confidence: more ratings + lower variance = higher confidence
        n_ratings = len(model_scores)
        if n_ratings > 0:
            variance = np.var(model_scores)
            direct_conf = min(1.0, n_ratings / 100) * max(0.3, 1 - variance)
        else:
            direct_conf = 0.1
        
        # Win-rate confidence: more matches = higher confidence
        winrate_conf = min(1.0, model_matches / 50) if model_matches > 0 else 0.1
        
        # PageRank confidence: lower for sparse data
        pagerank_conf = min(1.0, n_ratings / 200) * 0.5
        
        return np.array([direct_conf, winrate_conf, pagerank_conf])
    
    def compute_adaptive_weights(self, meta_conf: np.ndarray) -> np.ndarray:
        """
        Compute adaptive weights using softmax over meta-confidence scaled importance.
        
        weights = softmax(meta_conf * importance_vector * scale)
        """
        scaled_importance = meta_conf * self.importance_vector * self.confidence_scale
        weights = softmax(scaled_importance)
        return weights
    
    def momentum_winrate(self, 
                         pairwise_outcomes: List[Tuple[str, float, int]],
                         current_time: int) -> float:
        """
        Compute momentum win-rate with exponential decay.
        
        More recent wins count more than older wins.
        
        Args:
            pairwise_outcomes: List of (opponent, win_flag, timestamp)
            current_time: Current timestamp for decay calculation
        """
        if not pairwise_outcomes:
            return 0.5
        
        weighted_wins = 0.0
        weight_total = 0.0
        
        for opponent, win_flag, timestamp in pairwise_outcomes:
            # Exponential decay: more recent = higher weight
            time_diff = current_time - timestamp
            decay_weight = self.momentum_decay ** (time_diff / 100)  # Normalize by 100 steps
            
            weighted_wins += win_flag * decay_weight
            weight_total += decay_weight
        
        return weighted_wins / weight_total if weight_total > 0 else 0.5
    
    def role_aware_pagerank(self, 
                            models: List[str],
                            asker_graph: Dict[str, Dict[str, float]],
                            responder_graph: Dict[str, Dict[str, float]],
                            iterations: int = 50) -> Dict[str, float]:
        """
        Compute role-specialized PageRank.
        
        Separate PageRank for:
        - Responder role: edges from asker → responder (weighted by response quality)
        - Asker role: edges from responder → asker (weighted by question quality)
        
        Final PR = role_weights[0] * PR_responder + role_weights[1] * PR_asker
        """
        n = len(models)
        model_idx = {m: i for i, m in enumerate(models)}
        
        def build_transition_matrix(graph: Dict[str, Dict[str, float]]) -> np.ndarray:
            trans = np.zeros((n, n))
            for m_from, targets in graph.items():
                total = sum(targets.values())
                if total > 0:
                    for m_to, weight in targets.items():
                        if m_to in model_idx and m_from in model_idx:
                            trans[model_idx[m_to], model_idx[m_from]] = weight / total
            return trans
        
        def compute_pr(trans: np.ndarray) -> np.ndarray:
            trans = self.damping * trans + (1 - self.damping) / n
            pr = np.ones(n) / n
            for _ in range(iterations):
                pr = trans @ pr
                pr = pr / pr.sum()
            return pr
        
        # Compute separate PRs
        pr_responder = compute_pr(build_transition_matrix(responder_graph))
        pr_asker = compute_pr(build_transition_matrix(asker_graph))
        
        # Combine with role weights
        pr_combined = self.role_weights[0] * pr_responder + self.role_weights[1] * pr_asker
        
        return {m: pr_combined[model_idx[m]] for m in models}
    
    def compute_scores(self, 
                       ratings: List[Tuple[int, str, float, int]], 
                       models: List[str]) -> Dict[str, float]:
        """
        Compute AgentRank v2 scores for all models.
        """
        # Organize data
        model_scores = defaultdict(list)
        model_timestamps = defaultdict(list)
        rater_ratings = defaultdict(list)
        
        for rater_id, model, score, timestamp in ratings:
            model_scores[model].append(score)
            model_timestamps[model].append(timestamp)
            rater_ratings[rater_id].append((model, score, timestamp))
        
        current_time = max(r[3] for r in ratings) if ratings else 0
        
        # Build pairwise outcomes and role graphs
        pairwise_outcomes = defaultdict(list)  # model -> [(opponent, win_flag, timestamp)]
        responder_graph = defaultdict(lambda: defaultdict(float))  # for responder PR
        asker_graph = defaultdict(lambda: defaultdict(float))  # for asker PR
        
        for rater_id, rater_items in rater_ratings.items():
            for i, (model_i, score_i, ts_i) in enumerate(rater_items):
                for j, (model_j, score_j, ts_j) in enumerate(rater_items):
                    if i < j:
                        # Pairwise outcome
                        win_i = 1.0 if score_i > score_j else 0.0
                        win_j = 1.0 if score_j > score_i else 0.0
                        ts = max(ts_i, ts_j)
                        pairwise_outcomes[model_i].append((model_j, win_i, ts))
                        pairwise_outcomes[model_j].append((model_i, win_j, ts))
                        
                        # Build role graphs (simulate asker/responder)
                        # Higher score = better responder
                        responder_graph[model_i][model_j] += score_i
                        responder_graph[model_j][model_i] += score_j
                        # Lower score = asked harder question = better asker
                        asker_graph[model_j][model_i] += (1 - score_i)
                        asker_graph[model_i][model_j] += (1 - score_j)
        
        # Compute role-aware PageRank
        pagerank_scores = self.role_aware_pagerank(models, asker_graph, responder_graph)
        
        # Compute scores for each model with adaptive weights
        final_scores = {}
        
        for m in models:
            scores_m = model_scores[m]
            outcomes_m = pairwise_outcomes[m]
            
            # Component 1: Direct score
            direct_score = np.mean(scores_m) if scores_m else 0.5
            
            # Component 2: Momentum win-rate
            win_rate = self.momentum_winrate(outcomes_m, current_time)
            
            # Component 3: Role-aware PageRank
            pr_score = pagerank_scores.get(m, 1.0 / len(models))
            
            # Compute meta-confidence
            n_matches = len(outcomes_m)
            n_wins = sum(1 for _, w, _ in outcomes_m if w > 0.5)
            meta_conf = self.compute_meta_confidence(m, scores_m, n_wins, n_matches)
            
            # Adaptive weights
            weights = self.compute_adaptive_weights(meta_conf)
            
            # Final score
            components = np.array([direct_score, win_rate, pr_score])
            final_scores[m] = float(weights @ components)
        
        return final_scores


def compute_agentrank_v2(ratings: List[Tuple], models: List[str]) -> Dict[str, float]:
    """Wrapper for AgentRank v2."""
    # Convert ratings to include timestamps if not present
    if len(ratings[0]) == 3:
        ratings = [(r[0], r[1], r[2], i) for i, r in enumerate(ratings)]
    
    ar_v2 = AgentRankV2()
    return ar_v2.compute_scores(ratings, models)


# ============================================================================
# Experiments
# ============================================================================

ALL_ALGORITHMS = ['WinRate', 'Elo', 'SimpleAvg', 'TrimmedMean', 'Median', 
                  'IterFilter', 'AgentRank_v1', 'AgentRank_v2']

def compute_all_rankings(battles: pd.DataFrame, ratings: List[Tuple], 
                         models: List[str]) -> Dict[str, Dict[str, float]]:
    """Compute rankings for all algorithms."""
    return {
        'WinRate': compute_win_rate(battles),
        'Elo': compute_elo(battles),
        'SimpleAvg': compute_simple_avg(ratings, models),
        'TrimmedMean': compute_trimmed_mean(ratings, models),
        'Median': compute_median(ratings, models),
        'IterFilter': compute_iterfilter(ratings, models),
        'AgentRank_v1': compute_agentrank_v1(ratings, models),
        'AgentRank_v2': compute_agentrank_v2(ratings, models),
    }


def sparse_data_experiment(battles: pd.DataFrame) -> Dict:
    """Test ranking stability with progressively smaller data samples."""
    print("\n" + "="*70)
    print("EXPERIMENT 1: Sparse Data Robustness")
    print("="*70)
    
    ratings_full, models = battles_to_peer_ratings(battles)
    top_models = [m for m in models if battles['model_a'].value_counts().get(m, 0) + 
                  battles['model_b'].value_counts().get(m, 0) >= 100]
    
    gt_winrate = compute_win_rate(battles)
    gt_ranking = sorted(top_models, key=lambda x: gt_winrate.get(x, 0), reverse=True)
    
    print(f"Ground truth: {gt_ranking[:5]}...")
    
    sample_fracs = [1.0, 0.5, 0.25, 0.1, 0.05]
    results = {alg: [] for alg in ALL_ALGORITHMS}
    
    for frac in sample_fracs:
        n_samples = int(len(battles) * frac)
        sample = battles.sample(n=n_samples, random_state=42)
        ratings_sample, _ = battles_to_peer_ratings(sample)
        
        all_scores = compute_all_rankings(sample, ratings_sample, models)
        
        common = [m for m in top_models if all(m in all_scores[alg] for alg in ALL_ALGORITHMS)]
        if len(common) < 5:
            continue
        
        gt_common = [m for m in gt_ranking if m in common]
        
        print(f"\n{frac*100:.0f}% data ({n_samples} battles):")
        for alg in ALL_ALGORITHMS:
            alg_rank = sorted(common, key=lambda x: all_scores[alg].get(x, 0), reverse=True)
            tau, _ = kendalltau([gt_common.index(m) for m in common], 
                               [alg_rank.index(m) for m in common])
            results[alg].append(tau)
            print(f"  {alg:15s} τ = {tau:.3f}")
    
    print("\n" + "-"*70)
    print("SPARSE DATA SUMMARY")
    print("-"*70)
    for alg, taus in sorted(results.items(), key=lambda x: np.mean(x[1]) if x[1] else 0, reverse=True):
        if taus:
            print(f"  {alg:15s}: Mean τ = {np.mean(taus):.3f}")
    
    return results


def cross_validation_stability(battles: pd.DataFrame, n_folds: int = 5) -> Dict:
    """K-fold cross-validation stability test."""
    print("\n" + "="*70)
    print("EXPERIMENT 2: Cross-Validation Stability")
    print("="*70)
    
    battles_shuffled = battles.sample(frac=1, random_state=42).reset_index(drop=True)
    fold_size = len(battles_shuffled) // n_folds
    
    rankings = {alg: [] for alg in ALL_ALGORITHMS}
    
    _, models = battles_to_peer_ratings(battles)
    top_models = [m for m in models if battles['model_a'].value_counts().get(m, 0) + 
                  battles['model_b'].value_counts().get(m, 0) >= 100][:20]
    
    for fold in range(n_folds):
        start = fold * fold_size
        end = start + fold_size
        fold_battles = battles_shuffled.iloc[start:end]
        ratings_fold, _ = battles_to_peer_ratings(fold_battles)
        
        all_scores = compute_all_rankings(fold_battles, ratings_fold, models)
        
        common = [m for m in top_models if all(m in all_scores[alg] for alg in ALL_ALGORITHMS)]
        
        for alg in ALL_ALGORITHMS:
            rankings[alg].append(sorted(common, key=lambda x: all_scores[alg].get(x, 0), reverse=True))
    
    stability = {}
    for alg in ALL_ALGORITHMS:
        fold_rankings = rankings[alg]
        taus = []
        for i in range(len(fold_rankings)):
            for j in range(i+1, len(fold_rankings)):
                r1, r2 = fold_rankings[i], fold_rankings[j]
                common = list(set(r1) & set(r2))
                if len(common) >= 5:
                    tau, _ = kendalltau([r1.index(m) for m in common], 
                                       [r2.index(m) for m in common])
                    taus.append(tau)
        stability[alg] = np.mean(taus) if taus else 0
    
    print("\n" + "-"*70)
    print("CV STABILITY (Mean pairwise τ)")
    print("-"*70)
    for alg, tau in sorted(stability.items(), key=lambda x: x[1], reverse=True):
        print(f"  {alg:15s}: τ = {tau:.3f}")
    
    return stability


def leave_raters_out_experiment(battles: pd.DataFrame, n_trials: int = 10) -> Dict:
    """Sensitivity to removing raters."""
    print("\n" + "="*70)
    print("EXPERIMENT 3: Leave-Raters-Out Sensitivity")
    print("="*70)
    
    ratings, models = battles_to_peer_ratings(battles)
    top_models = [m for m in models if battles['model_a'].value_counts().get(m, 0) + 
                  battles['model_b'].value_counts().get(m, 0) >= 100][:20]
    
    # Baseline rankings
    all_baselines = compute_all_rankings(battles, ratings, models)
    baseline_rankings = {}
    for alg in ALL_ALGORITHMS:
        baseline_rankings[alg] = sorted([m for m in top_models if m in all_baselines[alg]], 
                                        key=lambda x: all_baselines[alg].get(x, 0), reverse=True)
    
    rater_ids = list(set(r[0] for r in ratings))
    n_remove = len(rater_ids) // 5
    
    print(f"Removing {n_remove} raters (20%) per trial...")
    
    all_taus = {alg: [] for alg in ALL_ALGORITHMS}
    
    for trial in range(n_trials):
        np.random.seed(trial)
        removed = set(np.random.choice(rater_ids, n_remove, replace=False))
        
        filtered_ratings = [r for r in ratings if r[0] not in removed]
        filtered_battles = battles[~(battles.index % 100).isin(removed)]
        
        all_scores = compute_all_rankings(filtered_battles, filtered_ratings, models)
        
        for alg in ALL_ALGORITHMS:
            alg_rank = sorted([m for m in top_models if m in all_scores[alg]], 
                             key=lambda x: all_scores[alg].get(x, 0), reverse=True)
            
            baseline = baseline_rankings[alg]
            common = list(set(baseline) & set(alg_rank))
            
            if len(common) >= 5:
                tau, _ = kendalltau([baseline.index(m) for m in common],
                                   [alg_rank.index(m) for m in common])
                all_taus[alg].append(tau)
    
    print("\n" + "-"*70)
    print("LEAVE-RATERS-OUT SENSITIVITY")
    print("-"*70)
    results = {}
    for alg, taus in sorted(all_taus.items(), key=lambda x: np.mean(x[1]) if x[1] else 0, reverse=True):
        if taus:
            results[alg] = {'mean': np.mean(taus), 'std': np.std(taus)}
            print(f"  {alg:15s}: τ = {np.mean(taus):.3f} ± {np.std(taus):.3f}")
    
    return results


# ============================================================================
# Main
# ============================================================================

def main():
    print("="*70)
    print("AGENTRANK v2 COMPARISON EXPERIMENT")
    print("="*70)
    print("\nAgentRank v1: Fixed weights (0.85, 0.12, 0.03)")
    print("AgentRank v2: Adaptive weights + Momentum win-rate + Role-aware PR")
    print("="*70)
    
    battles = load_arena_battles(max_battles=20000)
    
    results = {}
    results['sparse'] = sparse_data_experiment(battles)
    results['cv'] = cross_validation_stability(battles)
    results['leave_out'] = leave_raters_out_experiment(battles)
    
    # Final summary table
    print("\n" + "="*70)
    print("FINAL COMPARISON TABLE")
    print("="*70)
    
    print("\n{:<15} | {:^12} | {:^12} | {:^12}".format(
        "Algorithm", "Sparse Data", "CV Stability", "Leave-Out"))
    print("-"*58)
    
    for alg in ALL_ALGORITHMS:
        sparse_val = np.mean(results['sparse'].get(alg, [0])) if results['sparse'].get(alg) else 0
        cv_val = results['cv'].get(alg, 0)
        leave_val = results['leave_out'].get(alg, {}).get('mean', 0)
        
        marker = " *" if alg in ['AgentRank_v1', 'AgentRank_v2'] else ""
        print("{:<15} | {:^12.3f} | {:^12.3f} | {:^12.3f}{}".format(
            alg, sparse_val, cv_val, leave_val, marker))
    
    # Head-to-head comparison
    print("\n" + "-"*58)
    print("HEAD-TO-HEAD: AgentRank v1 vs v2")
    print("-"*58)
    
    v1_sparse = np.mean(results['sparse'].get('AgentRank_v1', [0]))
    v2_sparse = np.mean(results['sparse'].get('AgentRank_v2', [0]))
    v1_cv = results['cv'].get('AgentRank_v1', 0)
    v2_cv = results['cv'].get('AgentRank_v2', 0)
    v1_leave = results['leave_out'].get('AgentRank_v1', {}).get('mean', 0)
    v2_leave = results['leave_out'].get('AgentRank_v2', {}).get('mean', 0)
    
    print(f"  Sparse Data:      v1={v1_sparse:.3f}, v2={v2_sparse:.3f}, diff={v2_sparse-v1_sparse:+.3f}")
    print(f"  CV Stability:     v1={v1_cv:.3f}, v2={v2_cv:.3f}, diff={v2_cv-v1_cv:+.3f}")
    print(f"  Leave-Raters-Out: v1={v1_leave:.3f}, v2={v2_leave:.3f}, diff={v2_leave-v1_leave:+.3f}")
    
    v2_wins = sum([v2_sparse > v1_sparse, v2_cv > v1_cv, v2_leave > v1_leave])
    print(f"\n  AgentRank v2 wins {v2_wins}/3 experiments")


if __name__ == "__main__":
    main()
