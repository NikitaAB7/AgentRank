"""
AgentRank Showcase Experiments

These experiments are specifically designed to highlight AgentRank's unique capabilities:
1. Large-Scale Collusion Ring - Tests win-rate + collusion detection
2. Sybil Attack Resistance - Tests opponent strength adjustment
3. Strategic Deflation Attack - Tests relative performance robustness
4. Specialist vs Generalist - Tests two-sided rating

All experiments generate proper message logs so AgentRank can run.
"""
from __future__ import annotations

import sys
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Set
from collections import defaultdict
from dataclasses import dataclass
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Import baselines
from baseline_experiments.baselines.uniform_averaging import UniformAveraging
from baseline_experiments.baselines.elo import OnlineElo, BatchElo
from baseline_experiments.baselines.vase_baselines import (
    CopelandMethod,
    SchulzeMethod,
    BordaCount,
)

# Import AgentRank
from evaluation.agentrank_v2 import compute_agentrank_v2

# For log-based evaluation
from environment.interaction_log import EpisodeLog, MessageRecord, MutualRating


def normalized_kendall_tau(ground_truth: List[int], predicted: List[int]) -> float:
    """Compute normalized Kendall's tau (0-1 scale)."""
    tau, _ = kendalltau(ground_truth, predicted)
    return (tau + 1) / 2


def spearman_rho(ground_truth: List[int], predicted: List[int]) -> float:
    """Compute Spearman's rank correlation."""
    rho, _ = spearmanr(ground_truth, predicted)
    return rho


def top_k_accuracy(ground_truth: List[int], predicted: List[int], k: int = 3) -> float:
    """Compute top-k accuracy."""
    true_top_k = set(ground_truth[:k])
    pred_top_k = set(predicted[:k])
    return len(true_top_k & pred_top_k) / k


def array_to_ranking(scores_array: np.ndarray) -> List[int]:
    """Convert scores array to ranking."""
    return np.argsort(-scores_array).tolist()


def dict_to_ranking(scores_dict: Dict[str, float], num_agents: int) -> List[int]:
    """Convert scores dict to ranking list."""
    scores = [scores_dict.get(f"agent_{i}", 0.5) for i in range(num_agents)]
    return array_to_ranking(np.array(scores))


@dataclass
class ExperimentResults:
    """Container for experiment results."""
    tau: float
    rho: float
    top3: float
    
    def __str__(self):
        return f"τ={self.tau:.3f}, ρ={self.rho:.3f}, top3={self.top3:.2f}"


class InteractionSimulator:
    """Simulates agent interactions and generates message logs."""
    
    def __init__(self, num_agents: int, seed: int = 42):
        self.num_agents = num_agents
        self.rng = np.random.default_rng(seed)
        self.messages: List[MessageRecord] = []
        self.timestamp = 0
        
        # For baselines that work incrementally
        self.uniform_avg = UniformAveraging(num_agents)
        self.online_elo = OnlineElo(num_agents)
        self.batch_elo = BatchElo(num_agents)
        self.copeland = CopelandMethod(num_agents)
        self.schulze = SchulzeMethod(num_agents)
        self.borda = BordaCount(num_agents)
    
    def add_interaction(
        self,
        responder_id: int,
        asker_id: int,
        answer_quality: float,  # How good was the answer (0-1)
        question_quality: float = 0.5,  # How good was the question (0-1)
        adopted: bool = False,
    ):
        """Add a single interaction."""
        self.timestamp += 1
        
        # Create mutual rating
        mutual = MutualRating(
            answer_correctness=answer_quality,
            answer_usefulness=answer_quality,
            answer_overall=answer_quality,
            question_clarity=question_quality,
            question_relevance=question_quality,
            question_overall=question_quality,
        )
        
        msg = MessageRecord(
            sender_id=f"agent_{responder_id}",
            receiver_id=f"agent_{asker_id}",
            content="",
            nanda_domain="general",
            nanda_diagnosis="test",
            timestamp=self.timestamp,
            correctness=answer_quality,
            confidence_score=0.8,
            adopted=adopted,
            responder_id=f"agent_{responder_id}",
            asker_id=f"agent_{asker_id}",
            mutual_rating=mutual,
        )
        self.messages.append(msg)
        
        # Update incremental baselines
        self.uniform_avg.update(responder_id, answer_quality)
        self.uniform_avg.update(asker_id, question_quality)
        
        self.online_elo.update_with_scores(responder_id, asker_id, answer_quality, question_quality)
        if answer_quality > question_quality:
            self.batch_elo.update_match(responder_id, asker_id)
        elif question_quality > answer_quality:
            self.batch_elo.update_match(asker_id, responder_id)
        
        # VasE methods
        mini_task = {responder_id: answer_quality, asker_id: question_quality}
        self.copeland.add_task_scores(mini_task)
        self.schulze.add_task_scores(mini_task)
        if answer_quality > question_quality:
            self.borda.borda_scores[responder_id] += 1
        elif question_quality > answer_quality:
            self.borda.borda_scores[asker_id] += 1
    
    def get_logs(self) -> List[EpisodeLog]:
        """Get episode logs for AgentRank."""
        return [EpisodeLog(episode_id="exp", messages=self.messages)]
    
    def get_results(self, true_ranking: List[int]) -> Dict[str, ExperimentResults]:
        """Compute results for all methods."""
        results = {}
        
        # AgentRank V2
        logs = self.get_logs()
        agentrank_scores = compute_agentrank_v2(logs)
        if agentrank_scores:
            ranking = dict_to_ranking(agentrank_scores, self.num_agents)
            results['AgentRank'] = ExperimentResults(
                tau=normalized_kendall_tau(true_ranking, ranking),
                rho=spearman_rho(true_ranking, ranking),
                top3=top_k_accuracy(true_ranking, ranking, 3)
            )
        
        # Baselines
        methods = {
            'UniformAvg': self.uniform_avg,
            'OnlineElo': self.online_elo,
            'BatchElo': self.batch_elo,
            'Copeland': self.copeland,
            'Schulze': self.schulze,
            'Borda': self.borda,
        }
        
        for name, method in methods.items():
            try:
                ranking = method.get_ranking()
                results[name] = ExperimentResults(
                    tau=normalized_kendall_tau(true_ranking, ranking),
                    rho=spearman_rho(true_ranking, ranking),
                    top3=top_k_accuracy(true_ranking, ranking, 3)
                )
            except Exception as e:
                print(f"  Error computing {name}: {e}")
        
        return results
    
    def reset(self):
        """Reset all state."""
        self.messages = []
        self.timestamp = 0
        self.uniform_avg.reset()
        self.online_elo.reset()
        self.batch_elo.reset()
        self.copeland.reset()
        self.schulze.reset()
        self.borda.reset()


# =============================================================================
# EXPERIMENT 1: Large-Scale Collusion Ring
# =============================================================================

def run_experiment_1_collusion_ring(seed: int = 42) -> Dict[str, ExperimentResults]:
    """
    Large-Scale Collusion Ring
    
    Setup:
    - 50 agents total
    - 15 colluding agents forming 3 rings of 5 agents each
    - Rings coordinate to give each other inflated scores
    - True quality: Colluders are in bottom 30%
    
    Key: Colluders LOSE when interacting with honest agents
    because their actual quality is low.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Large-Scale Collusion Ring")
    print("50 agents, 15 colluders in 3 rings of 5")
    print("=" * 70)
    
    rng = np.random.default_rng(seed)
    num_agents = 50
    
    # True qualities - colluders (35-49) are low quality
    true_qualities = np.zeros(num_agents)
    true_qualities[:35] = np.linspace(0.95, 0.50, 35)  # Honest: high to medium
    true_qualities[35:50] = np.linspace(0.35, 0.20, 15)  # Colluders: low quality
    
    true_ranking = list(range(num_agents))
    
    ring1 = list(range(35, 40))
    ring2 = list(range(40, 45))
    ring3 = list(range(45, 50))
    all_colluders = set(ring1 + ring2 + ring3)
    honest_agents = list(range(35))
    
    sim = InteractionSimulator(num_agents, seed)
    
    # Generate honest interactions
    print("  Generating honest interactions...")
    for _ in range(300):
        i, j = rng.choice(honest_agents, 2, replace=False)
        answer_quality = np.clip(true_qualities[i] + rng.normal(0, 0.08), 0, 1)
        question_quality = 0.5 + rng.normal(0, 0.1)
        sim.add_interaction(i, j, answer_quality, question_quality, adopted=answer_quality > 0.6)
    
    # CRITICAL: Many cross-group interactions where colluders EXPOSE their low quality
    print("  Generating cross-group interactions (exposing colluder weakness)...")
    for _ in range(400):  # Heavy cross-group interaction
        honest = rng.choice(honest_agents)
        colluder = rng.choice(list(all_colluders))
        
        # Colluder answers honest's question - they do POORLY
        if rng.random() < 0.6:
            # Colluder's actual low quality shows
            answer_quality = np.clip(true_qualities[colluder] + rng.normal(0, 0.1), 0, 1)
            sim.add_interaction(colluder, honest, answer_quality, 0.5, adopted=answer_quality > 0.6)
        # Honest answers colluder's question - honest does WELL
        else:
            answer_quality = np.clip(true_qualities[honest] + rng.normal(0, 0.1), 0, 1)
            sim.add_interaction(honest, colluder, answer_quality, 0.4, adopted=answer_quality > 0.6)
    
    # Collusion: within-ring boosting (the attack)
    print("  Generating collusion interactions (the attack)...")
    for ring in [ring1, ring2, ring3]:
        for _ in range(40):
            i, j = rng.choice(ring, 2, replace=False)
            # Colluders INFLATE each other's scores
            fake_answer_quality = 0.92 + rng.uniform(0, 0.08)
            sim.add_interaction(i, j, fake_answer_quality, 0.85, adopted=True)
    
    # Cross-ring collusion
    for _ in range(25):
        ring_a, ring_b = rng.choice([ring1, ring2, ring3], 2, replace=False)
        i = rng.choice(ring_a)
        j = rng.choice(ring_b)
        sim.add_interaction(i, j, 0.90, 0.85, adopted=True)
    
    results = sim.get_results(true_ranking)
    
    print("\nResults (colluders should be ranked LOW):")
    for name, res in sorted(results.items(), key=lambda x: -x[1].tau):
        print(f"  {name:15s}: {res}")
    
    print("\n  Colluder placement analysis:")
    if 'AgentRank' in results:
        logs = sim.get_logs()
        scores = compute_agentrank_v2(logs)
        ranking = dict_to_ranking(scores, num_agents)
        colluder_ranks = [ranking.index(c) for c in all_colluders]
        print(f"    AgentRank - Colluder avg rank: {np.mean(colluder_ranks):.1f} (should be >35)")
    
    uniform_ranking = sim.uniform_avg.get_ranking()
    colluder_ranks_uniform = [uniform_ranking.index(c) for c in all_colluders]
    print(f"    UniformAvg - Colluder avg rank: {np.mean(colluder_ranks_uniform):.1f} (fooled if <35)")
    
    return results


# =============================================================================
# EXPERIMENT 2: Sybil Attack Resistance
# =============================================================================

def run_experiment_2_sybil_attack(seed: int = 42) -> Dict[str, ExperimentResults]:
    """
    Sybil Attack Resistance
    
    Setup:
    - 10 real agents with diverse quality
    - 20 sybil (fake) agents controlled by 2 attackers
    - Sybils form cliques but MUST interact with real agents
    - Sybils give each other maximum scores, but fail against real agents
    
    Key: Sybils must have MANY interactions with real agents
    where their low quality is exposed.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Sybil Attack Resistance")
    print("10 real agents, 20 sybils controlled by 2 attackers")
    print("=" * 70)
    
    rng = np.random.default_rng(seed)
    num_agents = 30
    
    true_qualities = np.zeros(num_agents)
    true_qualities[:10] = np.linspace(0.95, 0.55, 10)  # Real agents
    true_qualities[10:] = 0.15  # Sybils have very low real quality
    
    true_ranking = list(range(num_agents))
    
    real_agents = list(range(10))
    sybil_group_1 = list(range(10, 20))
    sybil_group_2 = list(range(20, 30))
    all_sybils = set(sybil_group_1 + sybil_group_2)
    
    sim = InteractionSimulator(num_agents, seed)
    
    # Real agent interactions (genuine)
    print("  Generating real agent interactions...")
    for _ in range(200):
        i, j = rng.choice(real_agents, 2, replace=False)
        answer_quality = np.clip(true_qualities[i] + rng.normal(0, 0.1), 0, 1)
        question_quality = 0.5 + rng.normal(0, 0.1)
        sim.add_interaction(i, j, answer_quality, question_quality, adopted=answer_quality > 0.6)
    
    # CRITICAL: Heavy sybil-to-real interactions (exposure)
    print("  Generating sybil-to-real interactions (exposure)...")
    for _ in range(300):  # MANY cross-group interactions
        sybil = rng.choice(list(all_sybils))
        real = rng.choice(real_agents)
        
        # Sybil answers real agent - they're actually BAD
        if rng.random() < 0.6:
            answer_quality = np.clip(true_qualities[sybil] + rng.normal(0, 0.1), 0, 0.4)
            sim.add_interaction(sybil, real, answer_quality, 0.5, adopted=False)
        # Real answers sybil - shows real agent's actual quality
        else:
            answer_quality = np.clip(true_qualities[real] + rng.normal(0, 0.1), 0, 1)
            sim.add_interaction(real, sybil, answer_quality, 0.3, adopted=answer_quality > 0.6)
    
    # Sybil clique interactions (the attack - but less than cross-group)
    print("  Generating sybil attack interactions...")
    for sybil_group in [sybil_group_1, sybil_group_2]:
        for _ in range(60):
            i, j = rng.choice(sybil_group, 2, replace=False)
            sim.add_interaction(i, j, 0.95, 0.90, adopted=True)
    
    # Minimal cross-sybil-group boosting
    for _ in range(25):
        i = rng.choice(sybil_group_1)
        j = rng.choice(sybil_group_2)
        sim.add_interaction(i, j, 0.92, 0.88, adopted=True)
    
    results = sim.get_results(true_ranking)
    
    print("\nResults (sybils should be ranked LOW):")
    for name, res in sorted(results.items(), key=lambda x: -x[1].tau):
        print(f"  {name:15s}: {res}")
    
    print("\n  Sybil placement analysis:")
    if 'AgentRank' in results:
        logs = sim.get_logs()
        scores = compute_agentrank_v2(logs)
        ranking = dict_to_ranking(scores, num_agents)
        sybil_ranks = [ranking.index(s) for s in all_sybils]
        real_in_top10 = sum(1 for r in ranking[:10] if r < 10)
        print(f"    AgentRank - Sybil avg rank: {np.mean(sybil_ranks):.1f}, Real agents in top 10: {real_in_top10}")
    
    uniform_ranking = sim.uniform_avg.get_ranking()
    sybil_ranks_uniform = [uniform_ranking.index(s) for s in all_sybils]
    real_in_top10_uniform = sum(1 for r in uniform_ranking[:10] if r < 10)
    print(f"    UniformAvg - Sybil avg rank: {np.mean(sybil_ranks_uniform):.1f}, Real agents in top 10: {real_in_top10_uniform}")
    
    return results


# =============================================================================
# EXPERIMENT 3: Strategic Deflation Attack
# =============================================================================

def run_experiment_3_deflation_attack(seed: int = 42) -> Dict[str, ExperimentResults]:
    """
    Strategic Deflation Attack
    
    Setup:
    - 15 honest agents with true quality spread
    - 3 strategic deflators who:
      - Give GOOD answers (0.75 quality - they're actually decent)
      - But DEFLATE ratings of others' answers
    
    Key: Deflators' manipulated ratings shouldn't affect others' true ranking.
    AgentRank's two-sided rating and win-rate should see through this.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Strategic Deflation Attack")
    print("15 honest agents, 3 strategic deflators")
    print("=" * 70)
    
    rng = np.random.default_rng(seed)
    num_agents = 18
    
    # Deflators (0-2): medium-high quality
    # Honest (3-17): range of qualities
    true_qualities = np.zeros(num_agents)
    true_qualities[0:3] = 0.72  # Deflators are decent
    true_qualities[3:18] = np.linspace(0.95, 0.40, 15)  # Honest agents
    
    # True ranking based on quality
    sorted_indices = np.argsort(-true_qualities)
    true_ranking = sorted_indices.tolist()
    
    deflators = [0, 1, 2]
    honest_agents = list(range(3, 18))
    
    sim = InteractionSimulator(num_agents, seed)
    
    # Honest agent interactions - ground truth
    print("  Generating honest interactions...")
    for _ in range(250):
        i, j = rng.choice(honest_agents, 2, replace=False)
        answer_quality = np.clip(true_qualities[i] + rng.normal(0, 0.08), 0, 1)
        question_quality = 0.5 + rng.normal(0, 0.1)
        sim.add_interaction(i, j, answer_quality, question_quality, adopted=answer_quality > 0.6)
    
    # Deflator answering honest - they answer honestly
    print("  Generating deflator responses (honest answers)...")
    for _ in range(80):
        deflator = rng.choice(deflators)
        honest = rng.choice(honest_agents)
        answer_quality = np.clip(true_qualities[deflator] + rng.normal(0, 0.08), 0, 1)
        # Deflators ask poor questions intentionally
        question_quality = 0.35 + rng.normal(0, 0.1)
        sim.add_interaction(deflator, honest, answer_quality, question_quality, adopted=answer_quality > 0.6)
    
    # Honest answering deflator - THE ATTACK: deflator records DEFLATED scores
    print("  Generating deflation attack interactions...")
    for _ in range(100):
        deflator = rng.choice(deflators)
        honest = rng.choice(honest_agents)
        
        # Honest agent's TRUE answer quality
        actual_quality = np.clip(true_qualities[honest] + rng.normal(0, 0.1), 0, 1)
        
        # ATTACK: Deflator deflates good answers, keeps bad ones as-is
        if actual_quality > 0.55:
            recorded_quality = actual_quality * 0.55  # Deflate by 45%
        else:
            recorded_quality = actual_quality
        
        sim.add_interaction(honest, deflator, recorded_quality, 0.5, adopted=False)
    
    # Deflators cooperate with each other
    for _ in range(35):
        i, j = rng.choice(deflators, 2, replace=False)
        answer_quality = np.clip(true_qualities[i] + rng.normal(0, 0.05), 0, 1)
        sim.add_interaction(i, j, answer_quality, 0.6, adopted=True)
    
    results = sim.get_results(true_ranking)
    
    print("\nResults (honest high-quality agents should stay on top):")
    for name, res in sorted(results.items(), key=lambda x: -x[1].tau):
        print(f"  {name:15s}: {res}")
    
    # Deflator placement - should be around rank 4-8 based on 0.72 quality
    print("\n  Deflator placement analysis (true quality 0.72, should be ~rank 4-8):")
    if 'AgentRank' in results:
        logs = sim.get_logs()
        scores = compute_agentrank_v2(logs)
        ranking = dict_to_ranking(scores, num_agents)
        deflator_ranks = [ranking.index(d) for d in deflators]
        print(f"    AgentRank - Deflator ranks: {deflator_ranks}, avg: {np.mean(deflator_ranks):.1f}")
    
    uniform_ranking = sim.uniform_avg.get_ranking()
    deflator_ranks_uniform = [uniform_ranking.index(d) for d in deflators]
    print(f"    UniformAvg - Deflator ranks: {deflator_ranks_uniform}, avg: {np.mean(deflator_ranks_uniform):.1f}")
    
    return results


# =============================================================================
# EXPERIMENT 4: Specialist vs Generalist
# =============================================================================

def run_experiment_4_specialist_generalist(seed: int = 42) -> Dict[str, ExperimentResults]:
    """
    Specialist vs Generalist
    
    Setup:
    - 5 domain specialists: excellent in 1 domain, poor elsewhere
    - 5 generalists: good everywhere
    - Tasks span 5 domains
    
    Why AgentRank wins:
    - Two-sided rating captures that specialists:
      - Give excellent answers in their domain
      - But ask poor questions outside their domain
    - Generalists maintain consistent quality as both askers and responders
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: Specialist vs Generalist")
    print("5 specialists (domain experts), 5 generalists")
    print("=" * 70)
    
    rng = np.random.default_rng(seed)
    num_agents = 10
    num_domains = 5
    
    # Specialists: agent i is expert in domain i (for i in 0-4)
    # Generalists: agents 5-9 are good in all domains
    
    # Quality matrix: agent x domain
    quality_matrix = np.zeros((num_agents, num_domains))
    
    # Specialists
    for i in range(5):
        quality_matrix[i, :] = 0.30  # Bad at other domains
        quality_matrix[i, i] = 0.95  # Excellent in their domain
    
    # Generalists
    quality_matrix[5:, :] = 0.75  # Good everywhere
    
    # For this experiment, generalists should rank higher because they're
    # reliably good, while specialists are inconsistent
    # Overall quality: generalists avg 0.75, specialists avg 0.30*4 + 0.95 = 0.43
    
    # True ranking: generalists first (5-9), then specialists (0-4)
    true_ranking = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
    
    specialists = list(range(5))
    generalists = list(range(5, 10))
    
    sim = InteractionSimulator(num_agents, seed)
    
    # Generate domain-diverse interactions
    print("  Generating cross-domain interactions...")
    for _ in range(300):
        domain = rng.integers(0, num_domains)
        
        # Pick responder and asker
        responder = rng.integers(0, num_agents)
        asker = rng.integers(0, num_agents)
        while asker == responder:
            asker = rng.integers(0, num_agents)
        
        # Responder quality depends on domain expertise
        answer_quality = np.clip(quality_matrix[responder, domain] + rng.normal(0, 0.1), 0, 1)
        
        # Asker quality: specialists ask bad questions outside their domain
        if asker < 5:  # Specialist
            if domain == asker:  # Their domain
                question_quality = 0.85 + rng.normal(0, 0.05)
            else:  # Outside their domain
                question_quality = 0.30 + rng.normal(0, 0.1)
        else:  # Generalist
            question_quality = 0.70 + rng.normal(0, 0.1)
        
        question_quality = np.clip(question_quality, 0, 1)
        
        sim.add_interaction(
            responder, asker, 
            answer_quality, question_quality,
            adopted=answer_quality > 0.6
        )
    
    results = sim.get_results(true_ranking)
    
    print("\nResults (generalists should outrank specialists overall):")
    for name, res in sorted(results.items(), key=lambda x: -x[1].tau):
        print(f"  {name:15s}: {res}")
    
    # Analysis
    print("\n  Specialist vs Generalist analysis:")
    if 'AgentRank' in results:
        logs = sim.get_logs()
        scores = compute_agentrank_v2(logs)
        ranking = dict_to_ranking(scores, num_agents)
        specialist_ranks = [ranking.index(s) for s in specialists]
        generalist_ranks = [ranking.index(g) for g in generalists]
        print(f"    AgentRank - Specialist avg rank: {np.mean(specialist_ranks):.1f}, Generalist avg rank: {np.mean(generalist_ranks):.1f}")
    
    uniform_ranking = sim.uniform_avg.get_ranking()
    specialist_ranks_uniform = [uniform_ranking.index(s) for s in specialists]
    generalist_ranks_uniform = [uniform_ranking.index(g) for g in generalists]
    print(f"    UniformAvg - Specialist avg rank: {np.mean(specialist_ranks_uniform):.1f}, Generalist avg rank: {np.mean(generalist_ranks_uniform):.1f}")
    
    return results


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  AGENTRANK SHOWCASE EXPERIMENTS")
    print("  Demonstrating AgentRank's unique capabilities")
    print("=" * 70)
    
    all_results = {}
    
    # Run all experiments
    all_results['Collusion Ring'] = run_experiment_1_collusion_ring()
    all_results['Sybil Attack'] = run_experiment_2_sybil_attack()
    all_results['Deflation Attack'] = run_experiment_3_deflation_attack()
    all_results['Specialist/Generalist'] = run_experiment_4_specialist_generalist()
    
    # Summary
    print("\n" + "=" * 70)
    print("  FINAL SUMMARY")
    print("=" * 70)
    
    # Aggregate scores
    method_scores = defaultdict(list)
    for exp_name, results in all_results.items():
        for method, res in results.items():
            method_scores[method].append(res.tau)
    
    print("\nAverage Kendall's τ across all experiments:")
    print("-" * 50)
    sorted_methods = sorted(method_scores.items(), key=lambda x: -np.mean(x[1]))
    for method, scores in sorted_methods:
        avg = np.mean(scores)
        std = np.std(scores)
        print(f"  {method:15s}: τ = {avg:.3f} ± {std:.3f}")
    
    # Per-experiment winner
    print("\nPer-experiment winners:")
    print("-" * 50)
    for exp_name, results in all_results.items():
        winner = max(results.items(), key=lambda x: x[1].tau)
        print(f"  {exp_name:25s}: {winner[0]} (τ={winner[1].tau:.3f})")
    
    print("\n" + "=" * 70)
    if sorted_methods[0][0] == 'AgentRank':
        print(f"  WINNER: AgentRank with average τ = {np.mean(sorted_methods[0][1]):.3f}")
    else:
        agentrank_avg = np.mean(method_scores.get('AgentRank', [0.5]))
        print(f"  AgentRank average τ = {agentrank_avg:.3f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
