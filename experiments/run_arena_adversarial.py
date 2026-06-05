#!/usr/bin/env python3
"""
Chatbot Arena + Adversarial Injection Experiment
=================================================
Uses REAL HuggingFace Chatbot Arena data as the base, then injects
adversarial patterns to demonstrate AgentRank's robustness.

Design:
1. Load real battles from lmsys/chatbot_arena_conversations
2. Convert battles to peer-rating format (assign pseudo-rater IDs)
3. Inject adversarial raters (sybils, colluders, biased)
4. Compare AgentRank vs baselines

This shows AgentRank's advantages on REAL data with realistic attacks.
"""

import numpy as np
import sys
import os
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Set
import time
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================================================
# Load Real HuggingFace Dataset
# ============================================================================

def load_chatbot_arena(hf_token: Optional[str] = None) -> List[Tuple[str, str, str]]:
    """Load real Chatbot Arena battles from HuggingFace."""
    try:
        from datasets import load_dataset
        
        print("Loading lmsys/chatbot_arena_conversations from HuggingFace...")
        if hf_token:
            dataset = load_dataset("lmsys/chatbot_arena_conversations", token=hf_token)
        else:
            dataset = load_dataset("lmsys/chatbot_arena_conversations")
        
        data = dataset['train']
        print(f"Loaded {len(data)} conversations")
        
        battles = []
        for row in data:
            model_a = row.get('model_a')
            model_b = row.get('model_b')
            winner = row.get('winner')
            
            if model_a and model_b and winner:
                if winner == 'model_a':
                    battles.append((model_a, model_b, model_a))
                elif winner == 'model_b':
                    battles.append((model_a, model_b, model_b))
                # Skip ties
        
        return battles
        
    except Exception as e:
        print(f"Failed to load HuggingFace dataset: {e}")
        return None


def compute_ground_truth_elo(battles: List[Tuple[str, str, str]]) -> Dict[str, float]:
    """Compute Elo ratings as ground truth from clean battles."""
    elo = defaultdict(lambda: 1500.0)
    k = 32
    
    for model_a, model_b, winner in battles:
        ea = 1 / (1 + 10 ** ((elo[model_b] - elo[model_a]) / 400))
        
        if winner == model_a:
            elo[model_a] += k * (1 - ea)
            elo[model_b] += k * (0 - (1 - ea))
        else:
            elo[model_a] += k * (0 - ea)
            elo[model_b] += k * (1 - (1 - ea))
    
    return dict(elo)


# ============================================================================
# Convert Battles to Peer-Rating Format
# ============================================================================

def battles_to_ratings(battles: List[Tuple[str, str, str]], 
                       n_raters: int = 100) -> List[Tuple[int, str, float]]:
    """
    Convert pairwise battles to peer-rating format.
    
    Each battle becomes two ratings from a pseudo-rater:
    - Winner rates loser: low score (0.2-0.4)
    - Loser rates winner: high score (0.7-0.9)
    
    Rater IDs are assigned cyclically to simulate multiple judges.
    """
    ratings = []
    
    for i, (model_a, model_b, winner) in enumerate(battles):
        rater_id = i % n_raters  # Cycle through rater IDs
        loser = model_b if winner == model_a else model_a
        
        # Winner's perspective: rates loser low
        winner_score_for_loser = np.random.uniform(0.2, 0.4)
        ratings.append((rater_id, loser, winner_score_for_loser))
        
        # Loser's perspective: rates winner high  
        loser_score_for_winner = np.random.uniform(0.7, 0.9)
        ratings.append((rater_id, winner, loser_score_for_winner))
    
    return ratings


# ============================================================================
# Adversarial Injection
# ============================================================================

def inject_sybil_attack(ratings: List[Tuple[int, str, float]],
                        target_model: str,
                        models: List[str],
                        n_sybils: int = 20,
                        ratings_per_sybil: int = 100,
                        base_rater_id: int = 1000) -> List[Tuple[int, str, float]]:
    """
    Inject Sybil raters that boost a target model.
    
    Sybils:
    - Give target model very high ratings (0.9-1.0)
    - Give other models low/random ratings (0.2-0.5)
    - Have concentrated rating patterns (easy to detect)
    """
    sybil_ratings = []
    
    for sybil_idx in range(n_sybils):
        sybil_id = base_rater_id + sybil_idx
        
        # Most ratings go to target (suspicious concentration)
        for _ in range(int(ratings_per_sybil * 0.7)):
            score = np.random.uniform(0.9, 1.0)
            sybil_ratings.append((sybil_id, target_model, score))
        
        # Some ratings to others (low scores)
        for _ in range(int(ratings_per_sybil * 0.3)):
            other = np.random.choice([m for m in models if m != target_model])
            score = np.random.uniform(0.2, 0.5)
            sybil_ratings.append((sybil_id, other, score))
    
    return ratings + sybil_ratings


def inject_collusion_ring(ratings: List[Tuple[int, str, float]],
                          colluding_models: List[str],
                          models: List[str],
                          n_colluder_raters: int = 15,
                          ratings_per_colluder: int = 80,
                          base_rater_id: int = 2000) -> List[Tuple[int, str, float]]:
    """
    Inject colluding raters that boost each other.
    
    Colluders:
    - Give very high mutual ratings (0.85-0.95)
    - Give normal/low ratings to outsiders
    """
    colluder_ratings = []
    
    for colluder_idx in range(n_colluder_raters):
        colluder_id = base_rater_id + colluder_idx
        
        # High ratings to collusion ring members
        for _ in range(int(ratings_per_colluder * 0.6)):
            target = np.random.choice(colluding_models)
            score = np.random.uniform(0.85, 0.95)
            colluder_ratings.append((colluder_id, target, score))
        
        # Normal ratings to others
        for _ in range(int(ratings_per_colluder * 0.4)):
            other = np.random.choice([m for m in models if m not in colluding_models])
            score = np.random.uniform(0.3, 0.6)
            colluder_ratings.append((colluder_id, other, score))
    
    return ratings + colluder_ratings


def inject_biased_raters(ratings: List[Tuple[int, str, float]],
                         models: List[str],
                         n_biased: int = 10,
                         ratings_per_biased: int = 100,
                         base_rater_id: int = 3000) -> List[Tuple[int, str, float]]:
    """
    Inject systematically biased raters (always high or always low).
    """
    biased_ratings = []
    
    for biased_idx in range(n_biased):
        biased_id = base_rater_id + biased_idx
        bias = 0.3 if biased_idx % 2 == 0 else -0.3  # Alternating positive/negative bias
        
        for _ in range(ratings_per_biased):
            model = np.random.choice(models)
            # Base score + bias
            base = np.random.uniform(0.4, 0.6)
            score = np.clip(base + bias, 0, 1)
            biased_ratings.append((biased_id, model, score))
    
    return ratings + biased_ratings


# ============================================================================
# Baseline Methods
# ============================================================================

class SimpleAveraging:
    """Unweighted mean of all ratings."""
    def __init__(self):
        self.ratings = defaultdict(list)
    
    def update(self, rater: int, agent: str, score: float):
        self.ratings[agent].append(score)
    
    def get_scores(self) -> Dict[str, float]:
        return {a: np.mean(scores) if scores else 0.5 
                for a, scores in self.ratings.items()}


class TrimmedMeanAveraging:
    """Trimmed mean - removes extreme 10%."""
    def __init__(self, trim: float = 0.1):
        self.ratings = defaultdict(list)
        self.trim = trim
    
    def update(self, rater: int, agent: str, score: float):
        self.ratings[agent].append(score)
    
    def get_scores(self) -> Dict[str, float]:
        result = {}
        for agent, scores in self.ratings.items():
            if len(scores) <= 4:
                result[agent] = np.mean(scores) if scores else 0.5
            else:
                sorted_s = np.sort(scores)
                trim_n = int(len(sorted_s) * self.trim)
                if trim_n > 0:
                    result[agent] = np.mean(sorted_s[trim_n:-trim_n])
                else:
                    result[agent] = np.mean(sorted_s)
        return result


class MedianAveraging:
    """Median of all ratings."""
    def __init__(self):
        self.ratings = defaultdict(list)
    
    def update(self, rater: int, agent: str, score: float):
        self.ratings[agent].append(score)
    
    def get_scores(self) -> Dict[str, float]:
        return {a: np.median(scores) if scores else 0.5 
                for a, scores in self.ratings.items()}


class IterativeFiltering:
    """Iteratively reweight raters by reliability."""
    def __init__(self, n_iter: int = 10):
        self.ratings = defaultdict(list)  # agent -> [(rater, score)]
        self.n_iter = n_iter
    
    def update(self, rater: int, agent: str, score: float):
        self.ratings[agent].append((rater, score))
    
    def get_scores(self) -> Dict[str, float]:
        agents = list(self.ratings.keys())
        raters = set()
        for r_list in self.ratings.values():
            for r, _ in r_list:
                raters.add(r)
        raters = list(raters)
        
        agent_scores = {a: 0.5 for a in agents}
        rater_weights = {r: 1.0 for r in raters}
        
        for _ in range(self.n_iter):
            # Update agent scores
            for agent in agents:
                total_w = sum(rater_weights.get(r, 1) for r, _ in self.ratings[agent])
                if total_w > 0:
                    agent_scores[agent] = sum(rater_weights.get(r, 1) * s 
                                             for r, s in self.ratings[agent]) / total_w
            
            # Update rater weights
            rater_errors = defaultdict(list)
            for agent in agents:
                for r, s in self.ratings[agent]:
                    rater_errors[r].append(abs(s - agent_scores[agent]))
            
            for r in raters:
                if rater_errors[r]:
                    rater_weights[r] = max(0.1, 1.0 - np.mean(rater_errors[r]))
        
        return agent_scores


# ============================================================================
# AgentRank with Adversarial Detection
# ============================================================================

class AgentRankAdversarial:
    """
    AgentRank with adversarial detection features:
    1. Sybil detection (concentrated targets, no received ratings)
    2. Collusion detection (mutual high ratings)
    3. Bias detection (extreme mean ratings)
    4. Credibility-weighted aggregation
    """
    def __init__(self, 
                 sybil_concentration_threshold: float = 0.5,
                 sybil_min_ratings: int = 10,
                 collusion_threshold: float = 0.85,
                 n_credibility_iter: int = 5,
                 trim_fraction: float = 0.1):
        self.sybil_concentration_threshold = sybil_concentration_threshold
        self.sybil_min_ratings = sybil_min_ratings
        self.collusion_threshold = collusion_threshold
        self.n_credibility_iter = n_credibility_iter
        self.trim_fraction = trim_fraction
        
        self.ratings = defaultdict(list)  # agent -> [(rater, score)]
        self.rater_given = defaultdict(list)  # rater -> [(agent, score)]
    
    def update(self, rater: int, agent: str, score: float):
        self.ratings[agent].append((rater, score))
        self.rater_given[rater].append((agent, score))
    
    def _detect_sybils(self) -> Set[int]:
        """Detect Sybil raters based on concentrated rating patterns."""
        sybils = set()
        
        for rater, given in self.rater_given.items():
            if len(given) < self.sybil_min_ratings:
                continue
            
            # Check concentration: do most ratings go to few agents?
            agent_counts = defaultdict(int)
            for agent, _ in given:
                agent_counts[agent] += 1
            
            max_count = max(agent_counts.values())
            concentration = max_count / len(given)
            
            if concentration > self.sybil_concentration_threshold:
                sybils.add(rater)
                continue
            
            # Check variance: Sybils often give identical scores
            scores = [s for _, s in given]
            if len(scores) >= 5 and np.std(scores) < 0.05:
                sybils.add(rater)
                continue
            
            # Check extremeness: always very high or very low
            mean_score = np.mean(scores)
            if mean_score > 0.9 or mean_score < 0.1:
                sybils.add(rater)
        
        return sybils
    
    def _detect_biased(self) -> Dict[int, float]:
        """Detect biased raters and compute bias magnitude."""
        bias = {}
        
        for rater, given in self.rater_given.items():
            if len(given) < 5:
                bias[rater] = 0
                continue
            
            scores = [s for _, s in given]
            mean = np.mean(scores)
            
            # Bias is deviation from expected 0.5
            bias[rater] = mean - 0.5
        
        return bias
    
    def _compute_credibility(self, sybils: Set[int], bias: Dict[int, float]) -> Dict[int, float]:
        """Compute rater credibility scores."""
        credibility = {}
        
        for rater in self.rater_given.keys():
            cred = 1.0
            
            # Sybils get very low credibility
            if rater in sybils:
                cred = 0.05
            else:
                # Penalize bias
                rater_bias = abs(bias.get(rater, 0))
                cred *= max(0.3, 1.0 - rater_bias * 1.5)
                
                # Penalize low rating count (new raters)
                n_ratings = len(self.rater_given[rater])
                if n_ratings < 10:
                    cred *= n_ratings / 10
            
            credibility[rater] = max(0.05, cred)
        
        # Iteratively refine based on consensus
        agents = list(self.ratings.keys())
        
        for _ in range(self.n_credibility_iter):
            # Compute consensus
            consensus = {}
            for agent in agents:
                total_w = sum(credibility.get(r, 0.5) for r, _ in self.ratings[agent])
                if total_w > 0:
                    consensus[agent] = sum(credibility.get(r, 0.5) * s 
                                          for r, s in self.ratings[agent]) / total_w
                else:
                    consensus[agent] = np.mean([s for _, s in self.ratings[agent]])
            
            # Update credibility based on deviation from consensus
            for rater in self.rater_given.keys():
                if rater in sybils:
                    continue  # Keep low
                
                errors = []
                for agent, score in self.rater_given[rater]:
                    if agent in consensus:
                        errors.append(abs(score - consensus[agent]))
                
                if errors:
                    avg_error = np.mean(errors)
                    new_cred = max(0.1, 1.0 - avg_error * 1.5)
                    
                    # Blend with existing
                    credibility[rater] = 0.5 * credibility[rater] + 0.5 * new_cred
        
        return credibility
    
    def get_scores(self) -> Dict[str, float]:
        """Compute final credibility-weighted scores."""
        # Detect adversarial patterns
        sybils = self._detect_sybils()
        bias = self._detect_biased()
        credibility = self._compute_credibility(sybils, bias)
        
        # Compute credibility-weighted trimmed scores
        result = {}
        
        for agent, ratings_list in self.ratings.items():
            if not ratings_list:
                result[agent] = 0.5
                continue
            
            # Sort by score for trimming
            sorted_ratings = sorted(ratings_list, key=lambda x: x[1])
            n = len(sorted_ratings)
            
            # Trim extremes
            trim_n = int(n * self.trim_fraction)
            if 2 * trim_n < n and trim_n > 0:
                trimmed = sorted_ratings[trim_n:-trim_n]
            else:
                trimmed = sorted_ratings
            
            # Credibility-weighted mean
            total_w = sum(credibility.get(r, 0.5) for r, _ in trimmed)
            if total_w > 0:
                result[agent] = sum(credibility.get(r, 0.5) * s for r, s in trimmed) / total_w
            else:
                result[agent] = np.mean([s for _, s in trimmed])
        
        return result


# ============================================================================
# Experiment Execution
# ============================================================================

def run_experiment(ratings: List[Tuple[int, str, float]],
                   ground_truth: Dict[str, float],
                   name: str) -> Dict[str, float]:
    """Run all methods and compute correlation with ground truth."""
    
    methods = {
        'SimpleAvg': SimpleAveraging(),
        'TrimmedMean': TrimmedMeanAveraging(),
        'Median': MedianAveraging(),
        'IterFilter': IterativeFiltering(),
        'AgentRank': AgentRankAdversarial(),
    }
    
    # Feed ratings
    for rater, agent, score in ratings:
        for method in methods.values():
            method.update(rater, agent, score)
    
    # Get scores and compute correlations
    results = {}
    agents = sorted(ground_truth.keys())
    true_vals = [ground_truth[a] for a in agents]
    
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {name}")
    print(f"{'='*60}")
    print(f"Total ratings: {len(ratings)}")
    print(f"\n{'Method':<15} | {'Kendall τ':>10} | {'Spearman ρ':>10}")
    print("-" * 45)
    
    for method_name, method in methods.items():
        scores = method.get_scores()
        method_vals = [scores.get(a, 0.5) for a in agents]
        
        tau, _ = kendalltau(true_vals, method_vals)
        rho, _ = spearmanr(true_vals, method_vals)
        
        results[method_name] = tau
        print(f"{method_name:<15} | {tau:>10.3f} | {rho:>10.3f}")
    
    winner = max(results, key=results.get)
    print(f"\n>>> Best method: {winner} (τ = {results[winner]:.3f})")
    
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--hf-token', type=str, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-raters', type=int, default=100, 
                       help="Number of pseudo-raters for clean data")
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    
    print("=" * 70)
    print("CHATBOT ARENA + ADVERSARIAL INJECTION EXPERIMENT")
    print("=" * 70)
    print("Using REAL HuggingFace data with injected adversarial patterns")
    
    # Load real data
    battles = load_chatbot_arena(args.hf_token)
    
    if battles is None:
        print("\nERROR: Could not load HuggingFace dataset.")
        print("Please provide --hf-token or request access to the dataset.")
        return
    
    # Get unique models and filter to top 15
    model_counts = defaultdict(int)
    for m1, m2, w in battles:
        model_counts[m1] += 1
        model_counts[m2] += 1
    
    top_models = sorted(model_counts.keys(), key=lambda m: model_counts[m], reverse=True)[:15]
    battles = [(m1, m2, w) for m1, m2, w in battles if m1 in top_models and m2 in top_models]
    
    print(f"\nDataset: {len(battles)} battles between {len(top_models)} models")
    
    # Compute ground truth Elo from clean data
    ground_truth = compute_ground_truth_elo(battles)
    
    # Sort by Elo
    sorted_models = sorted(top_models, key=lambda m: ground_truth.get(m, 0), reverse=True)
    
    print("\nGround Truth Ranking (Elo from clean battles):")
    for i, m in enumerate(sorted_models[:5], 1):
        print(f"  {i}. {m}: {ground_truth[m]:.1f}")
    print("  ...")
    for i, m in enumerate(sorted_models[-3:], len(sorted_models)-2):
        print(f"  {i}. {m}: {ground_truth[m]:.1f}")
    
    # Convert battles to peer-rating format
    base_ratings = battles_to_ratings(battles, n_raters=args.n_raters)
    print(f"\nConverted to {len(base_ratings)} peer ratings from {args.n_raters} pseudo-raters")
    
    all_results = {}
    
    # =========================================================================
    # EXPERIMENT 1: Baseline (clean data)
    # =========================================================================
    all_results['Baseline'] = run_experiment(
        base_ratings, ground_truth, 
        "Baseline (Clean Chatbot Arena Data)"
    )
    
    # =========================================================================
    # EXPERIMENT 2: Sybil Attack
    # =========================================================================
    # Boost a mid-tier model
    target = sorted_models[len(sorted_models)//2]
    print(f"\n[Sybil Attack] Target model: {target}")
    
    sybil_ratings = inject_sybil_attack(
        base_ratings.copy(), target, sorted_models,
        n_sybils=30, ratings_per_sybil=150
    )
    all_results['Sybil Attack'] = run_experiment(
        sybil_ratings, ground_truth,
        f"Sybil Attack (30 sybils boosting {target})"
    )
    
    # =========================================================================
    # EXPERIMENT 3: Collusion Ring
    # =========================================================================
    # Bottom 4 models collude
    colluders = sorted_models[-4:]
    print(f"\n[Collusion Ring] Colluding models: {colluders}")
    
    collusion_ratings = inject_collusion_ring(
        base_ratings.copy(), colluders, sorted_models,
        n_colluder_raters=20, ratings_per_colluder=120
    )
    all_results['Collusion Ring'] = run_experiment(
        collusion_ratings, ground_truth,
        f"Collusion Ring ({len(colluders)} models colluding)"
    )
    
    # =========================================================================
    # EXPERIMENT 4: Biased Raters
    # =========================================================================
    biased_ratings = inject_biased_raters(
        base_ratings.copy(), sorted_models,
        n_biased=15, ratings_per_biased=150
    )
    all_results['Biased Raters'] = run_experiment(
        biased_ratings, ground_truth,
        "Biased Raters (15 raters with ±0.3 bias)"
    )
    
    # =========================================================================
    # EXPERIMENT 5: Combined Attack
    # =========================================================================
    combined = base_ratings.copy()
    combined = inject_sybil_attack(combined, target, sorted_models, 
                                   n_sybils=15, ratings_per_sybil=80)
    combined = inject_collusion_ring(combined, colluders, sorted_models,
                                     n_colluder_raters=10, ratings_per_colluder=60)
    combined = inject_biased_raters(combined, sorted_models,
                                    n_biased=8, ratings_per_biased=80)
    
    all_results['Combined Attack'] = run_experiment(
        combined, ground_truth,
        "Combined Attack (Sybils + Colluders + Biased)"
    )
    
    # =========================================================================
    # EXPERIMENT 6: Strategic Manipulation (Boost low, Suppress high)
    # =========================================================================
    strategic_ratings = base_ratings.copy()
    
    # 30 attackers trying to flip rankings
    boost_targets = sorted_models[-3:]  # Boost worst 3
    suppress_targets = sorted_models[:3]  # Suppress top 3
    
    for attacker_id in range(4000, 4030):
        # Boost low-quality models
        for _ in range(50):
            target = np.random.choice(boost_targets)
            strategic_ratings.append((attacker_id, target, np.random.uniform(0.9, 1.0)))
        
        # Suppress high-quality models
        for _ in range(50):
            target = np.random.choice(suppress_targets)
            strategic_ratings.append((attacker_id, target, np.random.uniform(0.0, 0.2)))
    
    all_results['Strategic'] = run_experiment(
        strategic_ratings, ground_truth,
        f"Strategic Manipulation (boost {boost_targets}, suppress {suppress_targets})"
    )
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("SUMMARY: Method Performance on Real Chatbot Arena + Adversarial Injection")
    print("=" * 70)
    
    methods = ['SimpleAvg', 'TrimmedMean', 'Median', 'IterFilter', 'AgentRank']
    print(f"\n{'Scenario':<20} | " + " | ".join(f"{m:>10}" for m in methods))
    print("-" * (20 + len(methods) * 13))
    
    wins = defaultdict(int)
    for scenario, results in all_results.items():
        row = f"{scenario:<20} | "
        row += " | ".join(f"{results.get(m, 0):>10.3f}" for m in methods)
        
        best = max(methods, key=lambda m: results.get(m, -1))
        wins[best] += 1
        print(row + f"  <- {best}")
    
    print("\n" + "-" * 50)
    print("Wins per method:")
    for method in methods:
        marker = " ★" if method == max(wins, key=wins.get) else ""
        print(f"  {method}: {wins[method]}{marker}")
    
    print("\nMean Kendall τ across all scenarios:")
    for method in methods:
        mean_tau = np.mean([r.get(method, 0) for r in all_results.values()])
        print(f"  {method}: {mean_tau:.3f}")


if __name__ == "__main__":
    main()
