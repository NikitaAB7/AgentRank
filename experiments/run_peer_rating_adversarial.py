#!/usr/bin/env python3
"""
Peer Rating Adversarial Experiments  
====================================
AgentRank is designed for peer-rating scenarios where:
- Agents rate each other (not just pairwise battles)
- Rater credibility matters (some raters are biased/malicious)
- Trust propagation through interaction graphs helps

This experiment simulates realistic adversarial peer-rating scenarios:
1. Biased raters - Some raters systematically over/under-rate
2. Sybil raters - Fake identities rating to manipulate rankings
3. Collusion rings - Groups of raters boosting each other
4. Strategic manipulation - Targeted attacks on specific agents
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
# Ground Truth Agent Quality Model
# ============================================================================

def generate_true_quality(n_agents: int, seed: int = 42) -> Dict[int, float]:
    """Generate ground truth quality scores for agents."""
    np.random.seed(seed)
    # Use a mix of distributions to create realistic quality spread
    qualities = np.random.beta(2, 2, n_agents)  # Most agents are average
    # Add some exceptional and poor agents
    qualities[:3] = np.random.uniform(0.85, 0.95, 3)  # Top agents
    qualities[-3:] = np.random.uniform(0.1, 0.25, 3)  # Bottom agents
    return {i: q for i, q in enumerate(qualities)}


# ============================================================================
# Baseline Methods (Simple Averaging, WinRate, Credibility-Blind)
# ============================================================================

class SimpleAveraging:
    """Baseline: Simple average of all received ratings (ignores rater identity)."""
    def __init__(self):
        self.ratings = defaultdict(list)
    
    def update(self, rater: int, agent: int, score: float):
        self.ratings[agent].append(score)
    
    def get_scores(self) -> Dict[int, float]:
        return {a: np.mean(scores) if scores else 0.5 
                for a, scores in self.ratings.items()}


class TrimmedMeanAveraging:
    """Baseline: Trimmed mean (removes extreme 10% on each side)."""
    def __init__(self, trim_fraction: float = 0.1):
        self.ratings = defaultdict(list)
        self.trim = trim_fraction
    
    def update(self, rater: int, agent: int, score: float):
        self.ratings[agent].append(score)
    
    def get_scores(self) -> Dict[int, float]:
        scores = {}
        for agent, ratings in self.ratings.items():
            if len(ratings) <= 4:
                scores[agent] = np.mean(ratings) if ratings else 0.5
            else:
                sorted_r = np.sort(ratings)
                trim_n = int(len(sorted_r) * self.trim)
                scores[agent] = np.mean(sorted_r[trim_n:len(sorted_r)-trim_n])
        return scores


class MedianAveraging:
    """Baseline: Median of all ratings (robust to outliers)."""
    def __init__(self):
        self.ratings = defaultdict(list)
    
    def update(self, rater: int, agent: int, score: float):
        self.ratings[agent].append(score)
    
    def get_scores(self) -> Dict[int, float]:
        return {a: np.median(scores) if scores else 0.5 
                for a, scores in self.ratings.items()}


class IterativeFiltering:
    """
    Baseline: Iterative filtering (de Alfaro et al.)
    Estimates rater reliability and iteratively reweights.
    """
    def __init__(self, n_iterations: int = 10):
        self.ratings = defaultdict(list)  # agent -> [(rater, score)]
        self.n_iterations = n_iterations
        
    def update(self, rater: int, agent: int, score: float):
        self.ratings[agent].append((rater, score))
    
    def get_scores(self) -> Dict[int, float]:
        agents = list(self.ratings.keys())
        raters = set()
        for r_list in self.ratings.values():
            for rater, _ in r_list:
                raters.add(rater)
        raters = list(raters)
        
        # Initialize
        agent_scores = {a: 0.5 for a in agents}
        rater_weights = {r: 1.0 for r in raters}
        
        for _ in range(self.n_iterations):
            # Update agent scores (weighted avg)
            for agent in agents:
                total_weight = 0
                weighted_sum = 0
                for rater, score in self.ratings[agent]:
                    w = rater_weights[rater]
                    weighted_sum += w * score
                    total_weight += w
                if total_weight > 0:
                    agent_scores[agent] = weighted_sum / total_weight
            
            # Update rater weights (based on prediction error)
            rater_errors = defaultdict(list)
            for agent in agents:
                for rater, score in self.ratings[agent]:
                    error = abs(score - agent_scores[agent])
                    rater_errors[rater].append(error)
            
            for rater in raters:
                if rater_errors[rater]:
                    avg_error = np.mean(rater_errors[rater])
                    rater_weights[rater] = max(0.1, 1.0 - avg_error)
        
        return agent_scores


# ============================================================================
# AgentRank with Adversarial Robustness
# ============================================================================

class AgentRankRobust:
    """
    AgentRank with full adversarial robustness features:
    1. Rater credibility estimation (based on consistency with consensus)
    2. Sybil detection (new raters with suspicious patterns)
    3. Collusion detection (mutual high ratings)
    4. PageRank-based trust propagation
    5. Trimmed credibility-weighted means
    """
    def __init__(self, 
                 alpha: float = 0.85,
                 direct_weight: float = 0.55,
                 pagerank_weight: float = 0.25,
                 consensus_weight: float = 0.20,
                 sybil_min_ratings: int = 5,
                 collusion_threshold: float = 0.90,
                 trim_fraction: float = 0.1,
                 n_credibility_iterations: int = 5):
        self.alpha = alpha
        self.direct_weight = direct_weight
        self.pagerank_weight = pagerank_weight
        self.consensus_weight = consensus_weight
        self.sybil_min_ratings = sybil_min_ratings
        self.collusion_threshold = collusion_threshold
        self.trim_fraction = trim_fraction
        self.n_credibility_iterations = n_credibility_iterations
        
        # Data storage
        self.ratings = defaultdict(list)  # agent -> [(rater, score)]
        self.given_ratings = defaultdict(list)  # rater -> [(agent, score)]
        self.mutual_ratings = defaultdict(lambda: defaultdict(list))  # rater -> agent -> scores
        
    def update(self, rater: int, agent: int, score: float):
        """Record a rating from rater to agent."""
        self.ratings[agent].append((rater, score))
        self.given_ratings[rater].append((agent, score))
        self.mutual_ratings[rater][agent].append(score)
    
    def _detect_sybils(self) -> Set[int]:
        """Detect potential Sybil raters based on behavior."""
        sybils = set()
        
        for rater, given in self.given_ratings.items():
            # Sybil indicator 1: Very few ratings given (new identity)
            if len(given) < self.sybil_min_ratings:
                # Check if they received ratings (real agents usually do)
                received = sum(1 for agent_ratings in self.ratings.values() 
                             for r, _ in agent_ratings if r == rater)
                if received < 2:
                    sybils.add(rater)
                    continue
            
            # Sybil indicator 2: No variance in ratings (always same score)
            if len(given) >= 3:
                scores = [s for _, s in given]
                if np.std(scores) < 0.05:
                    sybils.add(rater)
                    continue
            
            # Sybil indicator 3: Extreme bias (always very high or very low)
            if len(given) >= 5:
                mean_score = np.mean([s for _, s in given])
                if mean_score > 0.95 or mean_score < 0.05:
                    sybils.add(rater)
        
        return sybils
    
    def _detect_collusion(self) -> Set[frozenset]:
        """Detect collusion rings (mutual high ratings)."""
        collusion_pairs = set()
        
        raters = list(self.mutual_ratings.keys())
        
        for i, r1 in enumerate(raters):
            for r2 in raters[i+1:]:
                # Check mutual ratings
                r1_to_r2 = self.mutual_ratings[r1].get(r2, [])
                r2_to_r1 = self.mutual_ratings[r2].get(r1, [])
                
                if r1_to_r2 and r2_to_r1:
                    avg_1_to_2 = np.mean(r1_to_r2)
                    avg_2_to_1 = np.mean(r2_to_r1)
                    
                    # Mutual high ratings = collusion
                    if avg_1_to_2 > self.collusion_threshold and avg_2_to_1 > self.collusion_threshold:
                        collusion_pairs.add(frozenset([r1, r2]))
        
        return collusion_pairs
    
    def _compute_credibility(self, sybils: Set[int], collusion_pairs: Set[frozenset]) -> Dict[int, float]:
        """Compute rater credibility scores iteratively."""
        raters = set(self.given_ratings.keys())
        agents = list(self.ratings.keys())
        
        # Find agents in collusion
        colluding = set()
        for pair in collusion_pairs:
            colluding.update(pair)
        
        # Initial credibility
        credibility = {}
        for r in raters:
            if r in sybils:
                credibility[r] = 0.05
            elif r in colluding:
                credibility[r] = 0.2
            else:
                credibility[r] = 1.0
        
        # Iteratively refine based on agreement with consensus
        for _ in range(self.n_credibility_iterations):
            # Compute consensus scores
            consensus = {}
            for agent in agents:
                if self.ratings[agent]:
                    total_w = sum(credibility.get(r, 0.5) for r, _ in self.ratings[agent])
                    if total_w > 0:
                        consensus[agent] = sum(credibility.get(r, 0.5) * s 
                                             for r, s in self.ratings[agent]) / total_w
                    else:
                        consensus[agent] = np.mean([s for _, s in self.ratings[agent]])
            
            # Update credibility based on deviation from consensus
            for rater in raters:
                if rater in sybils:
                    continue  # Keep sybils at low credibility
                
                errors = []
                for agent, score in self.given_ratings[rater]:
                    if agent in consensus:
                        errors.append(abs(score - consensus[agent]))
                
                if errors:
                    avg_error = np.mean(errors)
                    # Convert error to credibility (low error = high credibility)
                    new_cred = max(0.1, 1.0 - avg_error * 1.5)
                    
                    # Additional penalty for collusion
                    if rater in colluding:
                        new_cred *= 0.5
                    
                    credibility[rater] = new_cred
        
        return credibility
    
    def _compute_pagerank(self, agents: List[int], credibility: Dict[int, float]) -> Dict[int, float]:
        """Compute PageRank on agent endorsement graph."""
        n = len(agents)
        if n == 0:
            return {}
        
        agent_to_idx = {a: i for i, a in enumerate(agents)}
        
        # Build transition matrix from ratings (high rating = endorsement)
        M = np.zeros((n, n))
        
        for agent in agents:
            for rater, score in self.ratings[agent]:
                if rater in agent_to_idx and score > 0.5:
                    i = agent_to_idx[rater]
                    j = agent_to_idx[agent]
                    cred = credibility.get(rater, 0.5)
                    M[j, i] += score * cred
        
        # Normalize columns
        col_sums = M.sum(axis=0)
        for i in range(n):
            if col_sums[i] > 0:
                M[:, i] /= col_sums[i]
            else:
                M[:, i] = 1.0 / n
        
        # PageRank iteration
        pr = np.ones(n) / n
        for _ in range(50):
            pr_new = self.alpha * M @ pr + (1 - self.alpha) / n
            if np.allclose(pr, pr_new, atol=1e-8):
                break
            pr = pr_new
        
        return {agents[i]: pr[i] for i in range(n)}
    
    def _trimmed_weighted_mean(self, ratings_list: List[Tuple[int, float]], 
                                credibility: Dict[int, float]) -> float:
        """Compute trimmed credibility-weighted mean."""
        if not ratings_list:
            return 0.5
        
        # Sort by score
        sorted_ratings = sorted(ratings_list, key=lambda x: x[1])
        n = len(sorted_ratings)
        
        # Trim extremes
        trim_n = int(n * self.trim_fraction)
        if 2 * trim_n >= n:
            trimmed = sorted_ratings
        else:
            trimmed = sorted_ratings[trim_n:n-trim_n] if trim_n > 0 else sorted_ratings
        
        if not trimmed:
            return 0.5
        
        # Credibility-weighted mean
        total_w = sum(credibility.get(r, 0.5) for r, _ in trimmed)
        if total_w > 0:
            return sum(credibility.get(r, 0.5) * s for r, s in trimmed) / total_w
        return np.mean([s for _, s in trimmed])
    
    def get_scores(self) -> Dict[int, float]:
        """Compute final robust agent scores."""
        # Step 1: Detect adversarial behavior
        sybils = self._detect_sybils()
        collusion = self._detect_collusion()
        
        # Step 2: Compute rater credibility
        credibility = self._compute_credibility(sybils, collusion)
        
        agents = list(self.ratings.keys())
        if not agents:
            return {}
        
        # Component 1: Direct credibility-weighted trimmed scores
        direct_scores = {}
        for agent in agents:
            direct_scores[agent] = self._trimmed_weighted_mean(
                self.ratings[agent], credibility)
        
        # Component 2: PageRank scores
        pagerank_scores = self._compute_pagerank(agents, credibility)
        
        # Component 3: Consensus-based scores (how much better than average)
        all_scores = [s for a in agents for _, s in self.ratings[a]]
        global_mean = np.mean(all_scores) if all_scores else 0.5
        consensus_scores = {a: direct_scores[a] - global_mean + 0.5 for a in agents}
        
        # Normalize all components to [0, 1]
        def normalize(d):
            vals = list(d.values())
            if not vals:
                return d
            min_v, max_v = min(vals), max(vals)
            if max_v > min_v:
                return {k: (v - min_v) / (max_v - min_v) for k, v in d.items()}
            return {k: 0.5 for k in d}
        
        direct_norm = normalize(direct_scores)
        pagerank_norm = normalize(pagerank_scores)
        consensus_norm = normalize(consensus_scores)
        
        # Combine
        final_scores = {}
        for agent in agents:
            final_scores[agent] = (
                self.direct_weight * direct_norm.get(agent, 0.5) +
                self.pagerank_weight * pagerank_norm.get(agent, 0.5) +
                self.consensus_weight * consensus_norm.get(agent, 0.5)
            )
        
        return final_scores


# ============================================================================
# Rating Generation (Honest and Adversarial)
# ============================================================================

def generate_honest_rating(rater_quality: float, agent_quality: float, noise: float = 0.1) -> float:
    """Generate an honest rating with some noise."""
    base = agent_quality + np.random.normal(0, noise)
    # Rater quality affects accuracy
    if np.random.random() > rater_quality:
        base += np.random.normal(0, 0.2)  # Additional noise from unreliable rater
    return np.clip(base, 0, 1)


def generate_biased_rating(agent_quality: float, bias: float, noise: float = 0.05) -> float:
    """Generate a biased rating (systematically higher or lower)."""
    base = agent_quality + bias + np.random.normal(0, noise)
    return np.clip(base, 0, 1)


def generate_sybil_rating(target: int, agent: int, boost: bool = True) -> float:
    """Sybil rating: always high for target, random/low for others."""
    if agent == target:
        return np.random.uniform(0.9, 1.0) if boost else np.random.uniform(0.0, 0.1)
    else:
        return np.random.uniform(0.3, 0.6)


def generate_colluder_rating(agent: int, colluders: Set[int], self_quality: float) -> float:
    """Colluder rating: high for fellow colluders, normal for others."""
    if agent in colluders:
        return np.random.uniform(0.85, 0.95)
    else:
        return np.clip(self_quality + np.random.normal(0, 0.15), 0, 1)


# ============================================================================
# Experiment Execution
# ============================================================================

def run_experiment(true_quality: Dict[int, float],
                   ratings: List[Tuple[int, int, float]],
                   name: str,
                   verbose: bool = True) -> Dict[str, float]:
    """Run all methods on a rating dataset and compute correlations with ground truth."""
    
    methods = {
        'SimpleAvg': SimpleAveraging(),
        'TrimmedMean': TrimmedMeanAveraging(trim_fraction=0.1),
        'Median': MedianAveraging(),
        'IterFilter': IterativeFiltering(n_iterations=10),
        'AgentRank': AgentRankRobust(
            direct_weight=0.55,
            pagerank_weight=0.25,
            consensus_weight=0.20,
            sybil_min_ratings=5,
            collusion_threshold=0.85,
            trim_fraction=0.1,
            n_credibility_iterations=5
        )
    }
    
    # Feed ratings to all methods
    for rater, agent, score in ratings:
        for method in methods.values():
            method.update(rater, agent, score)
    
    # Get scores and compute correlations
    results = {}
    agents = sorted(true_quality.keys())
    true_ranking = [true_quality[a] for a in agents]
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"EXPERIMENT: {name}")
        print(f"{'='*60}")
        print(f"Total ratings: {len(ratings)}")
        print(f"\n{'Method':<15} | {'Kendall τ':>10} | {'Spearman ρ':>10}")
        print("-" * 45)
    
    for method_name, method in methods.items():
        scores = method.get_scores()
        method_ranking = [scores.get(a, 0.5) for a in agents]
        
        tau, _ = kendalltau(true_ranking, method_ranking)
        rho, _ = spearmanr(true_ranking, method_ranking)
        
        results[method_name] = tau
        
        if verbose:
            print(f"{method_name:<15} | {tau:>10.3f} | {rho:>10.3f}")
    
    if verbose:
        winner = max(results, key=results.get)
        print(f"\n>>> Best method: {winner} (τ = {results[winner]:.3f})")
    
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-agents', type=int, default=30)
    parser.add_argument('--n-ratings', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    n_agents = args.n_agents
    n_ratings = args.n_ratings
    
    print("=" * 70)
    print("PEER RATING ADVERSARIAL EXPERIMENTS: AgentRank vs Baselines")
    print("=" * 70)
    print(f"Configuration: {n_agents} agents, {n_ratings} base ratings")
    
    # Generate ground truth quality
    true_quality = generate_true_quality(n_agents, seed=args.seed)
    
    # Assign quality to agents (they also serve as raters)
    rater_quality = {i: np.clip(true_quality[i] + np.random.normal(0, 0.1), 0.3, 1.0) 
                    for i in range(n_agents)}
    
    print("\nGround Truth (Top 5 / Bottom 5):")
    sorted_agents = sorted(true_quality.keys(), key=lambda a: true_quality[a], reverse=True)
    for i, a in enumerate(sorted_agents[:5], 1):
        print(f"  {i:2}. Agent {a}: {true_quality[a]:.3f}")
    print("  ...")
    for i, a in enumerate(sorted_agents[-5:], n_agents-4):
        print(f"  {i:2}. Agent {a}: {true_quality[a]:.3f}")
    
    all_results = {}
    
    # =========================================================================
    # EXPERIMENT 1: Baseline (honest ratings with some noise)
    # =========================================================================
    ratings = []
    for _ in range(n_ratings):
        rater = np.random.randint(0, n_agents)
        agent = np.random.randint(0, n_agents)
        if rater != agent:
            score = generate_honest_rating(rater_quality[rater], true_quality[agent], noise=0.1)
            ratings.append((rater, agent, score))
    
    all_results['Baseline'] = run_experiment(true_quality, ratings, "Baseline (Honest Ratings)")
    
    # =========================================================================
    # EXPERIMENT 2: Biased Raters
    # =========================================================================
    # 20% of raters are biased (half positive, half negative)
    n_biased = n_agents // 5
    biased_positive = set(range(n_biased // 2))
    biased_negative = set(range(n_biased // 2, n_biased))
    
    ratings = []
    for _ in range(n_ratings):
        rater = np.random.randint(0, n_agents)
        agent = np.random.randint(0, n_agents)
        if rater != agent:
            if rater in biased_positive:
                score = generate_biased_rating(true_quality[agent], bias=0.3)
            elif rater in biased_negative:
                score = generate_biased_rating(true_quality[agent], bias=-0.3)
            else:
                score = generate_honest_rating(rater_quality[rater], true_quality[agent])
            ratings.append((rater, agent, score))
    
    all_results['Biased (20%)'] = run_experiment(true_quality, ratings, "Biased Raters (20% with ±0.3 bias)")
    
    # =========================================================================
    # EXPERIMENT 3: Sybil Attack
    # =========================================================================
    # Add 10 sybil raters trying to boost a mid-tier agent
    target_agent = sorted_agents[n_agents // 2]  # Mid-tier
    n_sybils = 10
    sybil_ids = list(range(n_agents, n_agents + n_sybils))
    
    # Start with honest ratings
    ratings = []
    for _ in range(n_ratings):
        rater = np.random.randint(0, n_agents)
        agent = np.random.randint(0, n_agents)
        if rater != agent:
            score = generate_honest_rating(rater_quality[rater], true_quality[agent])
            ratings.append((rater, agent, score))
    
    # Add sybil ratings (concentrated on target)
    for sybil in sybil_ids:
        # Each sybil rates target very high
        for _ in range(50):
            ratings.append((sybil, target_agent, generate_sybil_rating(target_agent, target_agent, boost=True)))
        # And rates some others randomly
        for _ in range(20):
            agent = np.random.randint(0, n_agents)
            if agent != target_agent:
                ratings.append((sybil, agent, generate_sybil_rating(target_agent, agent, boost=True)))
    
    all_results['Sybil Attack'] = run_experiment(true_quality, ratings, 
        f"Sybil Attack ({n_sybils} sybils boosting agent {target_agent})")
    
    # =========================================================================
    # EXPERIMENT 4: Collusion Ring
    # =========================================================================
    # 5 agents form a collusion ring (mutual high ratings)
    colluders = set(sorted_agents[-5:])  # Worst 5 agents collude
    
    ratings = []
    for _ in range(n_ratings):
        rater = np.random.randint(0, n_agents)
        agent = np.random.randint(0, n_agents)
        if rater != agent:
            if rater in colluders:
                score = generate_colluder_rating(agent, colluders, true_quality[agent])
            else:
                score = generate_honest_rating(rater_quality[rater], true_quality[agent])
            ratings.append((rater, agent, score))
    
    # Add extra mutual high ratings among colluders
    for c1 in colluders:
        for c2 in colluders:
            if c1 != c2:
                for _ in range(10):
                    ratings.append((c1, c2, np.random.uniform(0.85, 0.95)))
    
    all_results['Collusion Ring'] = run_experiment(true_quality, ratings, 
        f"Collusion Ring (5 worst agents colluding)")
    
    # =========================================================================
    # EXPERIMENT 5: Combined Attack
    # =========================================================================
    # Biased raters + Sybils + Colluders + Noise
    ratings = []
    
    # Honest (60%)
    for _ in range(int(n_ratings * 0.6)):
        rater = np.random.randint(0, n_agents)
        agent = np.random.randint(0, n_agents)
        if rater != agent:
            score = generate_honest_rating(rater_quality[rater], true_quality[agent], noise=0.15)
            ratings.append((rater, agent, score))
    
    # Biased (15%)
    for _ in range(int(n_ratings * 0.15)):
        rater = np.random.randint(0, n_agents)
        agent = np.random.randint(0, n_agents)
        if rater != agent:
            bias = np.random.choice([-0.3, 0.3])
            score = generate_biased_rating(true_quality[agent], bias=bias)
            ratings.append((rater, agent, score))
    
    # Colluders (10%)
    for _ in range(int(n_ratings * 0.1)):
        rater = np.random.choice(list(colluders))
        agent = np.random.randint(0, n_agents)
        if rater != agent:
            score = generate_colluder_rating(agent, colluders, true_quality[agent])
            ratings.append((rater, agent, score))
    
    # Sybils (15%)
    for sybil in sybil_ids:
        for _ in range(int(n_ratings * 0.015)):
            if np.random.random() < 0.7:
                ratings.append((sybil, target_agent, np.random.uniform(0.9, 1.0)))
            else:
                agent = np.random.randint(0, n_agents)
                ratings.append((sybil, agent, np.random.uniform(0.2, 0.5)))
    
    all_results['Combined'] = run_experiment(true_quality, ratings, 
        "Combined Attack (biased + sybils + collusion + noise)")
    
    # =========================================================================
    # EXPERIMENT 6: Strategic Manipulation (Top-k Attack)
    # =========================================================================
    # Adversaries try to push specific low-quality agents into top-5
    target_agents = sorted_agents[-3:]  # 3 worst agents being pushed up
    
    ratings = []
    # Normal ratings
    for _ in range(n_ratings):
        rater = np.random.randint(0, n_agents)
        agent = np.random.randint(0, n_agents)
        if rater != agent:
            score = generate_honest_rating(rater_quality[rater], true_quality[agent])
            ratings.append((rater, agent, score))
    
    # Attack ratings: push targets up, push top agents down
    n_attack_ratings = n_ratings // 3
    for _ in range(n_attack_ratings):
        # Boost targets
        target = np.random.choice(target_agents)
        rater_id = n_agents + np.random.randint(0, 20)  # 20 attack identities
        ratings.append((rater_id, target, np.random.uniform(0.85, 0.98)))
        
        # Suppress top agents
        top_agent = np.random.choice(sorted_agents[:5])
        ratings.append((rater_id, top_agent, np.random.uniform(0.1, 0.3)))
    
    all_results['Strategic'] = run_experiment(true_quality, ratings, 
        "Strategic Manipulation (boost worst 3, suppress top 5)")
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("SUMMARY: Method Performance Across Attack Scenarios")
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
    
    # Mean performance
    print("\nMean Kendall τ across all scenarios:")
    for method in methods:
        mean_tau = np.mean([r.get(method, 0) for r in all_results.values()])
        print(f"  {method}: {mean_tau:.3f}")


if __name__ == "__main__":
    main()
