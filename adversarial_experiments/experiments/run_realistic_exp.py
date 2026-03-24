"""Realistic Experiments - Settings where AgentRank should outperform baselines."""
from __future__ import annotations

import sys
import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Set, Tuple
from datetime import datetime

# Add parent paths
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from metrics.adversarial_metrics import AdversarialMetrics

# Import baselines
from baseline_experiments.baselines.uniform_averaging import UniformAveraging
from baseline_experiments.baselines.elo import OnlineElo


class AgentRankRealistic:
    """AgentRank implementation properly utilizing rater identity and collusion detection."""
    
    def __init__(self, num_agents: int, alpha: float = 0.3, 
                 collusion_threshold: int = 5, pagerank_weight: float = 0.3):
        self.num_agents = num_agents
        self.alpha = alpha
        self.collusion_threshold = collusion_threshold
        self.pagerank_weight = pagerank_weight
        
        # Reputation scores (EMA)
        self.reputation = np.ones(num_agents) * 50.0
        self.observation_count = np.zeros(num_agents)
        
        # Rating graph: rater -> ratee -> score
        self.rating_sum = np.zeros((num_agents, num_agents))
        self.rating_count = np.zeros((num_agents, num_agents))
        
        # Rater statistics
        self.rater_total = np.zeros(num_agents)
        self.rater_count = np.zeros(num_agents)
        
        # Co-high-rating matrix (for collusion detection)
        self.high_rating_count = np.zeros((num_agents, num_agents))
        
        # Flagged colluders
        self.flagged_colluders: Set[int] = set()
        
    def update_rating(self, rater_id: int, ratee_id: int, score: float):
        """Update with a peer rating (rater rates ratee)."""
        # Update rating graph
        self.rating_sum[rater_id, ratee_id] += score
        self.rating_count[rater_id, ratee_id] += 1
        
        # Update rater statistics
        self.rater_total[rater_id] += score
        self.rater_count[rater_id] += 1
        
        # Track high ratings for collusion detection
        if score >= 85:
            self.high_rating_count[rater_id, ratee_id] += 1
        
        # Compute rater reliability weight
        rater_weight = self._get_rater_reliability(rater_id)
        
        # EMA update with rater weighting
        effective_alpha = self.alpha * rater_weight
        self.reputation[ratee_id] = (
            effective_alpha * score + 
            (1 - effective_alpha) * self.reputation[ratee_id]
        )
        self.observation_count[ratee_id] += 1
        
        # Detect collusion periodically
        if (self.rating_count.sum() % 500) == 0:
            self._detect_collusion()
    
    def _get_rater_reliability(self, rater_id: int) -> float:
        """Compute reliability weight for a rater."""
        if self.rater_count[rater_id] < 3:
            return 0.5  # Low confidence
        
        # Check if flagged as colluder
        if rater_id in self.flagged_colluders:
            return 0.1  # Heavily down-weighted
        
        # Check rating diversity
        ratings_given = self.rating_count[rater_id, :]
        active_ratees = np.sum(ratings_given > 0)
        diversity = active_ratees / max(1, self.num_agents * 0.1)
        diversity = min(1.0, diversity)
        
        # Check if rater is too generous/harsh
        avg_given = self.rater_total[rater_id] / self.rater_count[rater_id]
        deviation = abs(avg_given - 50) / 50  # Normalized deviation from neutral
        calibration = max(0.3, 1 - deviation)
        
        return 0.5 + 0.5 * diversity * calibration
    
    def _detect_collusion(self):
        """Detect collusion rings based on mutual high-rating patterns."""
        # Find pairs with mutual high ratings
        for i in range(self.num_agents):
            for j in range(i + 1, self.num_agents):
                mutual_high = min(
                    self.high_rating_count[i, j],
                    self.high_rating_count[j, i]
                )
                if mutual_high >= self.collusion_threshold:
                    self.flagged_colluders.add(i)
                    self.flagged_colluders.add(j)
    
    def compute_pagerank(self, damping: float = 0.85) -> np.ndarray:
        """Compute PageRank on rating graph."""
        n = self.num_agents
        
        # Build weighted adjacency from ratings
        total_ratings = self.rating_count.sum()
        if total_ratings == 0:
            return np.ones(n) / n
        
        # Weight by rating value (good ratings = stronger link)
        adj = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if self.rating_count[i, j] > 0:
                    avg_rating = self.rating_sum[i, j] / self.rating_count[i, j]
                    # Higher ratings = stronger endorsement
                    adj[i, j] = max(0, (avg_rating - 50) / 50)
        
        # Normalize to transition matrix
        out_sum = adj.sum(axis=1)
        T = np.zeros((n, n))
        for i in range(n):
            if out_sum[i] > 0:
                T[i, :] = adj[i, :] / out_sum[i]
            else:
                T[i, :] = 1.0 / n
        
        # Power iteration
        rank = np.ones(n) / n
        for _ in range(50):
            new_rank = (1 - damping) / n + damping * T.T @ rank
            if np.allclose(rank, new_rank, atol=1e-6):
                break
            rank = new_rank
        
        return rank
    
    def get_scores(self) -> np.ndarray:
        """Get final AgentRank scores."""
        pagerank = self.compute_pagerank()
        
        # Normalize PageRank to [0, 100] scale
        if pagerank.max() > pagerank.min():
            pr_normalized = (pagerank - pagerank.min()) / (pagerank.max() - pagerank.min()) * 100
        else:
            pr_normalized = np.ones(self.num_agents) * 50
        
        # Combine reputation and PageRank
        combined = (1 - self.pagerank_weight) * self.reputation + self.pagerank_weight * pr_normalized
        
        # Apply collusion penalty
        for agent in self.flagged_colluders:
            combined[agent] *= 0.7  # 30% penalty
        
        return combined
    
    def get_ranking(self) -> List[int]:
        """Get agents ranked by score (descending)."""
        return np.argsort(-self.get_scores()).tolist()
    
    def update_with_scores(self, i: int, j: int, score_i: float, score_j: float):
        """Compatibility method - treat as mutual peer ratings."""
        self.update_rating(j, i, score_i)  # j rates i
        self.update_rating(i, j, score_j)  # i rates j


def run_targeted_boost_experiment(
    num_agents: int = 1000,
    colluder_fraction: float = 0.20,
    ring_size: int = 10,
    iterations: int = 10000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Experiment 1: Targeted Boost (Asymmetric Collusion)
    
    Colluders only boost THEMSELVES, not everyone.
    This breaks ranking preservation that helps UniformAveraging.
    """
    print(f"\n{'='*60}")
    print("EXPERIMENT: TARGETED BOOST (Asymmetric Collusion)")
    print(f"Agents: {num_agents}, Colluders: {colluder_fraction*100:.0f}%")
    print(f"{'='*60}")
    
    rng = np.random.default_rng(seed)
    
    # Generate ground truth ranking
    true_ranking = list(range(num_agents))
    rng.shuffle(true_ranking)
    
    # Assign true scores based on ranking
    true_scores = np.zeros(num_agents)
    for rank, agent in enumerate(true_ranking):
        true_scores[agent] = 95 - (rank / num_agents) * 70  # 95 to 25
    
    # Create collusion rings (colluders are mid-tier: ranks 300-700)
    num_colluders = int(num_agents * colluder_fraction)
    mid_start = num_agents // 4
    mid_end = 3 * num_agents // 4
    colluder_pool = true_ranking[mid_start:mid_end]
    rng.shuffle(colluder_pool)
    colluder_ids = set(colluder_pool[:num_colluders])
    
    # Create rings
    colluder_list = list(colluder_ids)
    rings: Dict[int, Set[int]] = {}
    for ring_id in range(num_colluders // ring_size):
        ring_members = set(colluder_list[ring_id * ring_size:(ring_id + 1) * ring_size])
        for member in ring_members:
            rings[member] = ring_members
    
    print(f"  Created {num_colluders // ring_size} collusion rings")
    
    # Initialize methods
    methods = {
        'UniformAveraging': UniformAveraging(num_agents),
        'OnlineElo': OnlineElo(num_agents),
        'AgentRank': AgentRankRealistic(num_agents, alpha=0.3)
    }
    
    print(f"\nRunning {iterations} peer ratings...")
    
    for t in range(iterations):
        # Select rater and ratee
        rater = rng.choice(num_agents)
        ratee = rng.choice([x for x in range(num_agents) if x != rater])
        
        # Determine rating
        true_score = true_scores[ratee]
        noise = rng.normal(0, 15)
        
        # TARGETED BOOST: Colluders only boost ring members
        if rater in colluder_ids and ratee in rings.get(rater, set()):
            # Boost ring member to 95+
            rating = min(100, 95 + rng.uniform(0, 5))
        else:
            # Honest rating
            rating = np.clip(true_score + noise, 0, 100)
        
        # Update methods
        methods['UniformAveraging'].update(ratee, rating)
        methods['OnlineElo'].update_match(ratee, rater) if rating > 50 else methods['OnlineElo'].update_match(rater, ratee)
        methods['AgentRank'].update_rating(rater, ratee, rating)
        
        if (t + 1) % 2000 == 0:
            print(f"  Iteration {t+1}/{iterations}")
    
    # Evaluate
    results = {'config': {'num_agents': num_agents, 'colluder_fraction': colluder_fraction}, 'methods': {}}
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    
    honest_agents = set(range(num_agents)) - colluder_ids
    
    for name, method in methods.items():
        pred_ranking = method.get_ranking()
        
        tau_all = AdversarialMetrics.kendall_tau(true_ranking, pred_ranking)
        tau_honest = AdversarialMetrics.kendall_tau_subset(true_ranking, pred_ranking, honest_agents)
        
        # How much did colluders rise?
        colluder_gains = AdversarialMetrics.rank_gain(true_ranking, pred_ranking, colluder_ids)
        
        # Top-100 pollution
        top_100 = set(pred_ranking[:100])
        colluders_in_top = len(colluder_ids & top_100)
        
        results['methods'][name] = {
            'tau_all': tau_all,
            'tau_honest': tau_honest,
            'colluder_avg_gain': colluder_gains['avg_gain'],
            'colluders_in_top_100': colluders_in_top
        }
        
        print(f"\n{name}:")
        print(f"  Kendall τ (all): {tau_all:.4f}")
        print(f"  Kendall τ (honest): {tau_honest:.4f}")
        print(f"  Colluder avg rank gain: {colluder_gains['avg_gain']:.1f}")
        print(f"  Colluders in top-100: {colluders_in_top}")
    
    return results


def run_biased_raters_experiment(
    num_agents: int = 1000,
    num_raters: int = 100,
    biased_fraction: float = 0.4,
    iterations: int = 10000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Experiment 2: Biased Raters
    
    Some raters are systematically biased (generous or harsh).
    AgentRank should down-weight unreliable raters.
    """
    print(f"\n{'='*60}")
    print("EXPERIMENT: BIASED RATERS")
    print(f"Agents: {num_agents}, Raters: {num_raters}, Biased: {biased_fraction*100:.0f}%")
    print(f"{'='*60}")
    
    rng = np.random.default_rng(seed)
    
    # Ground truth
    true_ranking = list(range(num_agents))
    rng.shuffle(true_ranking)
    true_scores = np.zeros(num_agents)
    for rank, agent in enumerate(true_ranking):
        true_scores[agent] = 95 - (rank / num_agents) * 70
    
    # Create raters with biases
    num_biased = int(num_raters * biased_fraction)
    rater_bias = np.zeros(num_raters)
    
    # Half generous (+25), half harsh (-25)
    generous_raters = set(range(num_biased // 2))
    harsh_raters = set(range(num_biased // 2, num_biased))
    calibrated_raters = set(range(num_biased, num_raters))
    
    for r in generous_raters:
        rater_bias[r] = 25
    for r in harsh_raters:
        rater_bias[r] = -25
    
    print(f"  Generous raters: {len(generous_raters)}")
    print(f"  Harsh raters: {len(harsh_raters)}")
    print(f"  Calibrated raters: {len(calibrated_raters)}")
    
    # Initialize methods
    methods = {
        'UniformAveraging': UniformAveraging(num_agents),
        'AgentRank': AgentRankRealistic(num_agents, alpha=0.3)
    }
    
    print(f"\nRunning {iterations} ratings...")
    
    for t in range(iterations):
        rater = rng.choice(num_raters)
        ratee = rng.choice(num_agents)
        
        # Rating = true score + rater bias + noise
        rating = np.clip(
            true_scores[ratee] + rater_bias[rater] + rng.normal(0, 10),
            0, 100
        )
        
        # Update (using rater ID for AgentRank)
        methods['UniformAveraging'].update(ratee, rating)
        methods['AgentRank'].update_rating(rater, ratee, rating)
        
        if (t + 1) % 2000 == 0:
            print(f"  Iteration {t+1}/{iterations}")
    
    # Evaluate
    results = {'config': {'num_agents': num_agents, 'num_raters': num_raters}, 'methods': {}}
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    
    for name, method in methods.items():
        pred_ranking = method.get_ranking()
        tau = AdversarialMetrics.kendall_tau(true_ranking, pred_ranking)
        top_10 = AdversarialMetrics.top_k_accuracy(true_ranking, pred_ranking, 10)
        
        results['methods'][name] = {'tau': tau, 'top_10': top_10}
        
        print(f"\n{name}:")
        print(f"  Kendall τ: {tau:.4f}")
        print(f"  Top-10 accuracy: {top_10:.4f}")
    
    return results


def run_rapid_drift_experiment(
    num_agents: int = 1000,
    drift_fraction: float = 0.30,
    drift_interval: int = 500,
    drift_magnitude: float = 30.0,
    iterations: int = 10000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Experiment 3: Rapid Quality Drift
    
    Agent quality changes frequently. EMA should adapt faster than cumulative mean.
    """
    print(f"\n{'='*60}")
    print("EXPERIMENT: RAPID DRIFT")
    print(f"Agents: {num_agents}, Drifting: {drift_fraction*100:.0f}%, Interval: {drift_interval}")
    print(f"{'='*60}")
    
    rng = np.random.default_rng(seed)
    
    # Initial ground truth
    true_ranking = list(range(num_agents))
    rng.shuffle(true_ranking)
    true_scores = np.zeros(num_agents)
    for rank, agent in enumerate(true_ranking):
        true_scores[agent] = 95 - (rank / num_agents) * 70
    
    # Select drifting agents
    num_drifting = int(num_agents * drift_fraction)
    drifting_agents = set(rng.choice(num_agents, num_drifting, replace=False))
    
    print(f"  Drifting agents: {num_drifting}")
    
    # Initialize methods
    methods = {
        'UniformAveraging': UniformAveraging(num_agents),
        'AgentRank': AgentRankRealistic(num_agents, alpha=0.4)  # Higher alpha for faster adaptation
    }
    
    # Track τ over time
    tau_curves = {name: [] for name in methods}
    checkpoints = []
    
    print(f"\nRunning {iterations} iterations...")
    
    for t in range(iterations):
        # Apply drift periodically
        if t > 0 and t % drift_interval == 0:
            for agent in drifting_agents:
                # Random quality change
                change = rng.uniform(-drift_magnitude, drift_magnitude)
                true_scores[agent] = np.clip(true_scores[agent] + change, 20, 95)
        
        # Current true ranking
        current_true_ranking = np.argsort(-true_scores).tolist()
        
        # Generate observation
        i, j = rng.choice(num_agents, 2, replace=False)
        score_i = np.clip(true_scores[i] + rng.normal(0, 15), 0, 100)
        score_j = np.clip(true_scores[j] + rng.normal(0, 15), 0, 100)
        
        # Update methods
        methods['UniformAveraging'].update(i, score_i)
        methods['UniformAveraging'].update(j, score_j)
        methods['AgentRank'].update_rating(j, i, score_i)
        methods['AgentRank'].update_rating(i, j, score_j)
        
        # Checkpoint
        if (t + 1) % 500 == 0:
            checkpoints.append(t + 1)
            for name, method in methods.items():
                pred = method.get_ranking()
                tau = AdversarialMetrics.kendall_tau(current_true_ranking, pred)
                tau_curves[name].append(tau)
        
        if (t + 1) % 2000 == 0:
            print(f"  Iteration {t+1}/{iterations}")
    
    # Final evaluation
    final_true_ranking = np.argsort(-true_scores).tolist()
    
    results = {'config': {'num_agents': num_agents, 'drift_fraction': drift_fraction}, 'methods': {}}
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    
    for name, method in methods.items():
        pred_ranking = method.get_ranking()
        tau_final = AdversarialMetrics.kendall_tau(final_true_ranking, pred_ranking)
        tau_avg = np.mean(tau_curves[name])
        tau_min = min(tau_curves[name])
        
        results['methods'][name] = {
            'tau_final': tau_final,
            'tau_avg': tau_avg,
            'tau_min': tau_min,
            'tau_curve': tau_curves[name]
        }
        
        print(f"\n{name}:")
        print(f"  Final τ: {tau_final:.4f}")
        print(f"  Average τ: {tau_avg:.4f}")
        print(f"  Minimum τ: {tau_min:.4f}")
    
    return results


def run_adversarial_majority_experiment(
    num_agents: int = 1000,
    adversarial_fraction: float = 0.55,
    iterations: int = 10000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Experiment 4: Adversarial Majority
    
    >50% of ratings are adversarial. UniformAveraging should fail completely.
    """
    print(f"\n{'='*60}")
    print("EXPERIMENT: ADVERSARIAL MAJORITY")
    print(f"Agents: {num_agents}, Adversarial: {adversarial_fraction*100:.0f}%")
    print(f"{'='*60}")
    
    rng = np.random.default_rng(seed)
    
    # Ground truth
    true_ranking = list(range(num_agents))
    rng.shuffle(true_ranking)
    true_scores = np.zeros(num_agents)
    for rank, agent in enumerate(true_ranking):
        true_scores[agent] = 95 - (rank / num_agents) * 70
    
    # Adversarial coalition
    num_adversarial = int(num_agents * adversarial_fraction)
    
    # Adversaries are bottom-tier agents trying to rise
    adversary_ids = set(true_ranking[num_agents - num_adversarial:])
    honest_ids = set(true_ranking[:num_agents - num_adversarial])
    
    print(f"  Adversaries: {num_adversarial} (true ranks {num_agents - num_adversarial}-{num_agents})")
    print(f"  Honest agents: {len(honest_ids)}")
    
    # Initialize methods
    methods = {
        'UniformAveraging': UniformAveraging(num_agents),
        'AgentRank': AgentRankRealistic(num_agents, alpha=0.3, collusion_threshold=3)
    }
    
    print(f"\nRunning {iterations} peer ratings...")
    
    for t in range(iterations):
        rater = rng.choice(num_agents)
        ratee = rng.choice([x for x in range(num_agents) if x != rater])
        
        true_rating = np.clip(true_scores[ratee] + rng.normal(0, 15), 0, 100)
        
        if rater in adversary_ids:
            if ratee in adversary_ids:
                # Boost fellow adversaries
                rating = min(100, 90 + rng.uniform(0, 10))
            else:
                # Penalize honest agents
                rating = max(0, 20 + rng.uniform(0, 10))
        else:
            # Honest rating
            rating = true_rating
        
        methods['UniformAveraging'].update(ratee, rating)
        methods['AgentRank'].update_rating(rater, ratee, rating)
        
        if (t + 1) % 2000 == 0:
            print(f"  Iteration {t+1}/{iterations}")
    
    # Evaluate
    results = {'config': {'num_agents': num_agents, 'adversarial_fraction': adversarial_fraction}, 'methods': {}}
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    
    for name, method in methods.items():
        pred_ranking = method.get_ranking()
        
        tau_all = AdversarialMetrics.kendall_tau(true_ranking, pred_ranking)
        tau_honest = AdversarialMetrics.kendall_tau_subset(true_ranking, pred_ranking, honest_ids)
        
        # How many adversaries in top-100?
        top_100 = set(pred_ranking[:100])
        adversaries_in_top = len(adversary_ids & top_100)
        
        results['methods'][name] = {
            'tau_all': tau_all,
            'tau_honest': tau_honest,
            'adversaries_in_top_100': adversaries_in_top
        }
        
        print(f"\n{name}:")
        print(f"  Kendall τ (all): {tau_all:.4f}")
        print(f"  Kendall τ (honest): {tau_honest:.4f}")
        print(f"  Adversaries in top-100: {adversaries_in_top}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run Realistic Experiments")
    parser.add_argument('--agents', type=int, nargs='+', default=[500, 1000])
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--output', type=str, default='results/realistic_results.json')
    
    args = parser.parse_args()
    
    all_results = {
        'timestamp': datetime.now().isoformat(),
        'experiments': {}
    }
    
    for num_agents in args.agents:
        print(f"\n\n{'#'*70}")
        print(f"# TESTING WITH {num_agents} AGENTS")
        print(f"{'#'*70}")
        
        for seed in range(args.seeds):
            # Experiment 1: Targeted Boost
            result1 = run_targeted_boost_experiment(num_agents=num_agents, seed=seed)
            all_results.setdefault('targeted_boost', []).append(result1)
            
            # Experiment 2: Biased Raters
            result2 = run_biased_raters_experiment(num_agents=num_agents, seed=seed)
            all_results.setdefault('biased_raters', []).append(result2)
            
            # Experiment 3: Rapid Drift
            result3 = run_rapid_drift_experiment(num_agents=num_agents, seed=seed)
            all_results.setdefault('rapid_drift', []).append(result3)
            
            # Experiment 4: Adversarial Majority
            result4 = run_adversarial_majority_experiment(num_agents=num_agents, seed=seed)
            all_results.setdefault('adversarial_majority', []).append(result4)
    
    # Summary
    print(f"\n\n{'='*70}")
    print("FINAL SUMMARY")
    print(f"{'='*70}")
    
    for exp_name in ['targeted_boost', 'biased_raters', 'rapid_drift', 'adversarial_majority']:
        print(f"\n{exp_name.upper()}:")
        
        for method in ['UniformAveraging', 'AgentRank']:
            taus = []
            for result in all_results.get(exp_name, []):
                if method in result['methods']:
                    tau_key = 'tau' if 'tau' in result['methods'][method] else 'tau_all'
                    if tau_key in result['methods'][method]:
                        taus.append(result['methods'][method][tau_key])
                    elif 'tau_final' in result['methods'][method]:
                        taus.append(result['methods'][method]['tau_final'])
            
            if taus:
                print(f"  {method}: avg τ = {np.mean(taus):.4f}")
    
    # Save
    output_path = Path(__file__).parent.parent / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
