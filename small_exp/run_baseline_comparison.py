"""Small-scale Baseline Comparison Experiment."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import json
from datetime import datetime

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "baseline_experiments"))

from baseline_experiments.baselines.uniform_averaging import UniformAveraging
from baseline_experiments.baselines.elo import OnlineElo
from baseline_experiments.baselines.alpha_rank_baseline import AlphaRankBaseline
from baseline_experiments.synthetic.plackett_luce import sample_plackett_luce, generate_skill_parameters
from baseline_experiments.metrics.kendall_tau import normalized_kendall_tau
from baseline_experiments.metrics.top_k_error import top_k_accuracy

from improved_agentrank.agentrank_improved import compute_improved_agentrank


class SimpleMessageRecord:
    """Mock message record for testing."""
    def __init__(self, sender, receiver, responder, asker, correctness, confidence, adopted=False):
        self.sender_id = sender
        self.receiver_id = receiver
        self.responder_id = responder
        self.asker_id = asker
        self.correctness = correctness
        self.confidence_score = confidence
        self.adopted = adopted
        self.was_target_capable = None
        self.mutual_rating = None


class SimpleEpisodeLog:
    """Mock episode log for testing."""
    def __init__(self, messages):
        self.messages = messages


def generate_baseline_scores(true_ranking: list, num_agents: int, num_interactions: int, noise_std: float = 15.0) -> tuple:
    """Generate realistic interaction data.
    
    Args:
        true_ranking: Ground truth ranking (agent IDs in order)
        num_agents: Number of agents
        num_interactions: Number of interactions to simulate
        noise_std: Noise standard deviation
        
    Returns:
        Tuple of (true_scores, simulated_logs, observed_scores)
    """
    # Create true scores from ranking
    true_scores = np.linspace(95, 20, num_agents)
    agent_scores = {true_ranking[i]: true_scores[i] for i in range(num_agents)}
    
    # Simulate interactions
    observed_scores = {i: [] for i in range(num_agents)}
    logs = []
    
    rng = np.random.default_rng(42)
    
    for interaction in range(num_interactions):
        # Random responder and asker
        responder = rng.choice(num_agents)
        asker = rng.choice([a for a in range(num_agents) if a != responder])
        
        # True ability-based correctness
        true_correctness = agent_scores[responder] / 100.0
        
        # Add noise
        observed_correctness = np.clip(
            true_correctness + rng.normal(0, noise_std / 100.0),
            0, 1
        )
        
        # Confidence based on score
        confidence = np.clip(agent_scores[responder] / 100.0 + rng.normal(0, 0.1), 0, 1)
        
        # Sometimes adoptions happen (better agents more likely)
        adopted = rng.random() < (true_correctness * 0.6)
        
        # Create message record
        msg = SimpleMessageRecord(
            sender=responder,
            receiver=asker,
            responder=responder,
            asker=asker,
            correctness=observed_correctness,
            confidence=confidence,
            adopted=adopted
        )
        
        observed_scores[responder].append(observed_correctness * 100)
        
        if (interaction + 1) % 100 == 0:
            logs.append(SimpleEpisodeLog([msg]))
    
    # Compute average observed scores
    avg_observed = {
        agent: np.mean(scores) if scores else 50
        for agent, scores in observed_scores.items()
    }
    
    return agent_scores, logs, avg_observed


def run_baseline_comparison(
    num_agents: int = 100,
    num_interactions: int = 2000,
    num_seeds: int = 3
) -> dict:
    """Run baseline comparison experiment.
    
    Args:
        num_agents: Number of agents
        num_interactions: Interactions per seed
        num_seeds: Number of random seeds
        
    Returns:
        Results dict
    """
    print("=" * 70)
    print("SMALL-SCALE BASELINE COMPARISON EXPERIMENT")
    print("=" * 70)
    print(f"Agents: {num_agents}")
    print(f"Interactions per seed: {num_interactions}")
    print(f"Seeds: {num_seeds}")
    print("=" * 70)
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'config': {
            'num_agents': num_agents,
            'num_interactions': num_interactions,
            'num_seeds': num_seeds
        },
        'methods': {},
        'per_seed_results': []
    }
    
    for seed in range(num_seeds):
        print(f"\n[Seed {seed+1}/{num_seeds}]")
        rng = np.random.default_rng(seed)
        
        # Generate true ranking
        true_ranking = list(range(num_agents))
        rng.shuffle(true_ranking)
        
        # Generate interaction data
        true_scores, logs, observed_scores = generate_baseline_scores(
            true_ranking, num_agents, num_interactions
        )
        
        seed_results = {'seed': seed}
        
        # 1. Ground truth ranking (convert to scores for comparison)
        gt_ranking_scores = {i: (num_agents - rank) / num_agents for rank, i in enumerate(true_ranking)}
        
        # 2. Uniform Averaging
        print("  - UniformAveraging...", end=" ")
        ua = UniformAveraging(num_agents)
        for agent, scores in observed_scores.items():
            if scores:
                ua.update(agent, np.mean(scores))
        ua_ranking = ua.get_ranking()
        ua_scores = {i: (num_agents - rank + 1) / num_agents for rank, i in enumerate(ua_ranking)}
        ua_tau = normalized_kendall_tau(
            [ua_ranking.index(i) for i in range(num_agents)],
            [true_ranking.index(i) for i in range(num_agents)]
        )
        seed_results['uniform_averaging_tau'] = ua_tau
        print(f"τ={ua_tau:.4f}")
        
        # 3. Online Elo
        print("  - OnlineElo...", end=" ")
        elo = OnlineElo(num_agents)
        for epoch in range(5):  # Multiple epochs through data
            for agent in range(num_agents):
                for opponent in range(num_agents):
                    if agent != opponent:
                        # Win probability based on score difference
                        agent_score = observed_scores[agent][0] if observed_scores[agent] else 50
                        opp_score = observed_scores[opponent][0] if observed_scores[opponent] else 50
                        win_prob = 1 / (1 + 10 ** ((opp_score - agent_score) / 400))
                        if rng.random() < win_prob:
                            elo.update_match(agent, opponent)
                        else:
                            elo.update_match(opponent, agent)
        elo_ranking = elo.get_ranking()
        elo_tau = normalized_kendall_tau(
            [elo_ranking.index(i) for i in range(num_agents)],
            [true_ranking.index(i) for i in range(num_agents)]
        )
        seed_results['elo_tau'] = elo_tau
        print(f"τ={elo_tau:.4f}")
        
        # 4. AlphaRank
        print("  - AlphaRank...", end=" ")
        try:
            # Build payoff matrix from observed scores
            payoff = np.zeros((num_agents, num_agents))
            for agent in range(num_agents):
                for opponent in range(num_agents):
                    if agent != opponent:
                        agent_score = observed_scores[agent][0] if observed_scores[agent] else 50
                        opp_score = observed_scores[opponent][0] if observed_scores[opponent] else 50
                        payoff[agent, opponent] = (agent_score - opp_score) / 100.0
            
            alpha = AlphaRankBaseline(alpha=0.1)
            alpha.set_payoff_matrix(payoff)
            alpha_ranking = alpha.get_ranking()
            alpha_tau = normalized_kendall_tau(
                [alpha_ranking.index(i) for i in range(num_agents)],
                [true_ranking.index(i) for i in range(num_agents)]
            )
            seed_results['alpha_rank_tau'] = alpha_tau
            print(f"τ={alpha_tau:.4f}")
        except Exception as e:
            print(f"Error: {str(e)[:30]}")
            seed_results['alpha_rank_tau'] = 0.0
        
        # 5. Improved AgentRank
        print("  - ImprovedAgentRank...", end=" ")
        try:
            agentrank_scores = compute_improved_agentrank(
                logs,
                use_mutual_ratings=False,
                use_endorsement_graph=True
            )
            
            # Convert scores to ranking
            if agentrank_scores:
                agentrank_ranking = sorted(agentrank_scores.items(), key=lambda x: -x[1])
                agentrank_ranking = [item[0] for item in agentrank_ranking]
                
                agentrank_tau = normalized_kendall_tau(
                    [agentrank_ranking.index(i) if i in agentrank_ranking else num_agents for i in range(num_agents)],
                    [true_ranking.index(i) for i in range(num_agents)]
                )
            else:
                agentrank_tau = 0.0
            
            seed_results['agentrank_improved_tau'] = agentrank_tau
            print(f"τ={agentrank_tau:.4f}")
        except Exception as e:
            print(f"Error: {str(e)[:30]}")
            seed_results['agentrank_improved_tau'] = 0.0
        
        results['per_seed_results'].append(seed_results)
    
    # Aggregate results
    print("\n" + "=" * 70)
    print("AGGREGATED RESULTS (Average Kendall-τ)")
    print("=" * 70)
    
    methods = ['uniform_averaging_tau', 'elo_tau', 'alpha_rank_tau', 'agentrank_improved_tau']
    for method in methods:
        values = [r[method] for r in results['per_seed_results'] if method in r]
        if values:
            avg = np.mean(values)
            std = np.std(values)
            results['methods'][method] = {'mean': avg, 'std': std, 'values': values}
            print(f"{method:.<40} {avg:.4f} ± {std:.4f}")
    
    return results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--agents', type=int, default=100)
    parser.add_argument('--interactions', type=int, default=2000)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--output', type=str, default='results/baseline_comparison.json')
    args = parser.parse_args()
    
    results = run_baseline_comparison(
        num_agents=args.agents,
        num_interactions=args.interactions,
        num_seeds=args.seeds
    )
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")
