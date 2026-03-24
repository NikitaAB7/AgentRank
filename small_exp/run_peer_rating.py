"""Small-scale Peer Rating Experiment."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import json
from datetime import datetime

# Add paths
sys.path.insert(0, str(Path(__file__).parent))

from improved_agentrank.agentrank_improved import compute_improved_agentrank, compute_two_sided_improved_agentrank


class MutualRating:
    """Mutual rating feedback."""
    def __init__(self, answer_quality: float, question_quality: float):
        self.answer_overall = answer_quality
        self.question_overall = question_quality


class SimpleMessageRecord:
    """Mock message record with mutual ratings."""
    def __init__(self, sender, receiver, responder, asker, correctness, confidence, 
                 adopted=False, mutual_rating=None):
        self.sender_id = sender
        self.receiver_id = receiver
        self.responder_id = responder
        self.asker_id = asker
        self.correctness = correctness
        self.confidence_score = confidence
        self.adopted = adopted
        self.was_target_capable = None
        self.mutual_rating = mutual_rating


class SimpleEpisodeLog:
    """Mock episode log for testing."""
    def __init__(self, messages):
        self.messages = messages


def generate_peer_rating_data(
    num_agents: int,
    num_interactions: int,
    true_ranking: list,
    coverage: float = 0.5,
    seed: int = 42
) -> tuple:
    """Generate interaction data with peer ratings.
    
    Args:
        num_agents: Number of agents
        num_interactions: Number of interactions
        true_ranking: Ground truth ranking
        coverage: Fraction of interactions with peer ratings
        seed: Random seed
        
    Returns:
        Tuple of (logs, true_ranking, true_scores)
    """
    rng = np.random.default_rng(seed)
    
    # True scores from ranking
    true_scores = np.linspace(95, 20, num_agents)
    agent_scores = {true_ranking[i]: true_scores[i] for i in range(num_agents)}
    
    logs = []
    messages = []
    
    for interaction in range(num_interactions):
        responder = rng.choice(num_agents)
        asker = rng.choice([a for a in range(num_agents) if a != responder])
        
        # Base accuracy from true ranking
        true_correctness = agent_scores[responder] / 100.0
        observed_correctness = np.clip(
            true_correctness + rng.normal(0, 0.15),
            0, 1
        )
        
        confidence = np.clip(agent_scores[responder] / 100.0 + rng.normal(0, 0.1), 0, 1)
        adopted = rng.random() < (true_correctness * 0.5)
        
        # Peer ratings with coverage
        mutual_rating = None
        if rng.random() < coverage:
            # Answer quality correlated with actual correctness
            answer_quality = np.clip(observed_correctness + rng.normal(0, 0.1), 0, 1)
            
            # Question quality: good askers ask capable responders better questions
            asker_quality = agent_scores[asker] / 100.0
            responder_quality = agent_scores[responder] / 100.0
            # Better pairs = better questions
            question_quality = np.clip(
                (asker_quality + responder_quality) / 2 + rng.normal(0, 0.1),
                0, 1
            )
            
            mutual_rating = MutualRating(answer_quality, question_quality)
        
        msg = SimpleMessageRecord(
            sender=responder,
            receiver=asker,
            responder=responder,
            asker=asker,
            correctness=observed_correctness,
            confidence=confidence,
            adopted=adopted,
            mutual_rating=mutual_rating
        )
        messages.append(msg)
        
        if (interaction + 1) % 100 == 0:
            logs.append(SimpleEpisodeLog(messages))
            messages = []
    
    if messages:
        logs.append(SimpleEpisodeLog(messages))
    
    return logs, true_ranking, agent_scores


def run_peer_rating_experiment(
    num_agents: int = 100,
    num_interactions: int = 2000,
    num_seeds: int = 3
) -> dict:
    """Run peer rating experiment.
    
    Tests: AgentRank with varying peer rating coverage and two-sided reputation.
    
    Args:
        num_agents: Number of agents
        num_interactions: Interactions per seed
        num_seeds: Number of random seeds
        
    Returns:
        Results dict
    """
    print("=" * 70)
    print("SMALL-SCALE PEER RATING EXPERIMENT")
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
        'coverage_levels': [0.0, 0.25, 0.5, 0.75, 1.0],
        'per_seed_results': []
    }
    
    for seed in range(num_seeds):
        print(f"\n[Seed {seed+1}/{num_seeds}]")
        
        true_ranking = list(range(num_agents))
        np.random.default_rng(seed).shuffle(true_ranking)
        
        seed_results = {'seed': seed}
        
        coverage_results = {}
        
        # Test different peer rating coverage levels
        for coverage in results['coverage_levels']:
            print(f"  - Coverage {coverage:.1%}:", end=" ")
            
            logs, _, _ = generate_peer_rating_data(
                num_agents, num_interactions, true_ranking,
                coverage=coverage, seed=seed
            )
            
            try:
                # Regular AgentRank with mutual ratings
                agentrank_scores = compute_improved_agentrank(
                    logs,
                    use_mutual_ratings=True,
                    use_endorsement_graph=False
                )
                
                # Two-sided AgentRank
                two_sided_scores = compute_two_sided_improved_agentrank(logs)
                combined_scores = two_sided_scores.get('combined_scores', {})
                
                # Evaluate both
                if agentrank_scores:
                    agentrank_ranking = sorted(
                        [i for i in range(num_agents) if i in agentrank_scores.keys()],
                        key=lambda i: -agentrank_scores[i]
                    )
                    agentrank_ranking += [i for i in range(num_agents) if i not in agentrank_ranking]
                    
                    # Kendall tau
                    estimated_pos = {agent: i for i, agent in enumerate(agentrank_ranking)}
                    true_pos = {agent: i for i, agent in enumerate(true_ranking)}
                    
                    concordant = 0
                    discordant = 0
                    for i in range(num_agents):
                        for j in range(i+1, num_agents):
                            est_order = estimated_pos.get(i, num_agents) < estimated_pos.get(j, num_agents)
                            true_order = true_pos[i] < true_pos[j]
                            if est_order == true_order:
                                concordant += 1
                            else:
                                discordant += 1
                    
                    tau = (concordant - discordant) / (concordant + discordant) if (concordant + discordant) > 0 else 0
                    
                    coverage_results[coverage] = {
                        'agentrank_tau': tau,
                        'agentrank_has_scores': bool(agentrank_scores),
                        'two_sided_has_scores': bool(combined_scores)
                    }
                    
                    print(f"τ={tau:.4f}")
                else:
                    coverage_results[coverage] = {'agentrank_tau': 0, 'agentrank_has_scores': False, 'two_sided_has_scores': False}
                    print("No scores")
            except Exception as e:
                print(f"Error: {str(e)[:30]}")
                coverage_results[coverage] = {'agentrank_tau': 0, 'error': str(e)[:50]}
        
        seed_results['coverage_results'] = coverage_results
        results['per_seed_results'].append(seed_results)
    
    # Aggregate
    print("\n" + "=" * 70)
    print("AGGREGATED RESULTS - IMPACT OF PEER RATING COVERAGE")
    print("=" * 70)
    
    for coverage in results['coverage_levels']:
        taus = []
        for r in results['per_seed_results']:
            if 'coverage_results' in r and coverage in r['coverage_results']:
                tau = r['coverage_results'][coverage].get('agentrank_tau', 0)
                if tau != 0:
                    taus.append(tau)
        
        if taus:
            avg = np.mean(taus)
            std = np.std(taus)
            results[f'coverage_{coverage}_tau'] = {'mean': avg, 'std': std}
            print(f"Coverage {coverage:.1%}:  τ = {avg:.4f} ± {std:.4f}")
    
    return results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--agents', type=int, default=100)
    parser.add_argument('--interactions', type=int, default=2000)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--output', type=str, default='results/peer_rating.json')
    args = parser.parse_args()
    
    results = run_peer_rating_experiment(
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
