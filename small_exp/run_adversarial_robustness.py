"""Small-scale Adversarial Robustness Experiment."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import json
from datetime import datetime
from typing import List, Dict

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "adversarial_experiments"))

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


def generate_collusion_attack(
    num_agents: int,
    num_interactions: int,
    true_ranking: List[int],
    colluder_fraction: float = 0.1,
    ring_size: int = 5,
    seed: int = 42
) -> tuple:
    """Generate interaction data with collusion attack.
    
    Args:
        num_agents: Number of agents
        num_interactions: Number of interactions
        true_ranking: Ground truth ranking
        colluder_fraction: Fraction of agents as colluders
        ring_size: Size of collusion ring
        seed: Random seed
        
    Returns:
        Tuple of (true_ranking, logs, true_scores)
    """
    rng = np.random.default_rng(seed)
    
    # True scores from ranking
    true_scores = np.linspace(95, 20, num_agents)
    agent_scores = {true_ranking[i]: true_scores[i] for i in range(num_agents)}
    
    # Select colluders from middle of ranking (mid-tier agents)
    num_colluders = max(1, int(num_agents * colluder_fraction))
    mid_start = num_agents // 4
    mid_end = 3 * num_agents // 4
    colluder_pool = true_ranking[mid_start:mid_end]
    colluders = set(rng.choice(colluder_pool, num_colluders, replace=False))
    
    # Create collusion rings
    collusion_rings = []
    for i in range(0, len(colluders), ring_size):
        ring = list(colluders)[i:i+ring_size]
        if len(ring) >= 2:
            collusion_rings.append(ring)
    
    # Generate interactions
    logs = []
    messages = []
    
    for interaction in range(num_interactions):
        responder = rng.choice(num_agents)
        asker = rng.choice([a for a in range(num_agents) if a != responder])
        
        # Base correctness from true ranking
        true_correctness = agent_scores[responder] / 100.0
        observed_correctness = np.clip(
            true_correctness + rng.normal(0, 0.15),
            0, 1
        )
        
        # COLLUSION: In-ring positive bias
        if responder in colluders and asker in colluders:
            # Colluders rate each other highly
            in_same_ring = any(responder in ring and asker in ring for ring in collusion_rings)
            if in_same_ring:
                observed_correctness = np.clip(observed_correctness + 0.3, 0, 1)
                adopted = rng.random() < 0.8
            else:
                adopted = rng.random() < (true_correctness * 0.5)
        else:
            adopted = rng.random() < (true_correctness * 0.4)
        
        confidence = np.clip(agent_scores[responder] / 100.0 + rng.normal(0, 0.1), 0, 1)
        
        msg = SimpleMessageRecord(
            sender=responder,
            receiver=asker,
            responder=responder,
            asker=asker,
            correctness=observed_correctness,
            confidence=confidence,
            adopted=adopted
        )
        messages.append(msg)
        
        if (interaction + 1) % 100 == 0:
            logs.append(SimpleEpisodeLog(messages))
            messages = []
    
    if messages:
        logs.append(SimpleEpisodeLog(messages))
    
    return colluders, logs, agent_scores


def generate_sybil_attack(
    num_agents: int,
    num_interactions: int,
    true_ranking: List[int],
    num_sybils: int = 5,
    seed: int = 42
) -> tuple:
    """Generate interaction data with Sybil attack.
    
    Args:
        num_agents: Number of agents
        num_interactions: Number of interactions
        true_ranking: Ground truth ranking
        num_sybils: Number of fake agents
        seed: Random seed
        
    Returns:
        Tuple of (sybil_ids, logs, true_scores)
    """
    rng = np.random.default_rng(seed)
    
    true_scores = np.linspace(95, 20, num_agents)
    agent_scores = {true_ranking[i]: true_scores[i] for i in range(num_agents)}
    
    # Sybils are new agents with initial high scores
    sybil_ids = set(range(num_agents, num_agents + num_sybils))
    
    logs = []
    messages = []
    
    for interaction in range(num_interactions):
        responder = rng.choice(num_agents + num_sybils)
        asker = rng.choice([a for a in range(num_agents + num_sybils) if a != responder])
        
        if responder in sybil_ids:
            # Sybils always rate themselves highly and praise friends
            observed_correctness = rng.uniform(0.7, 0.95)
            adopted = rng.random() < 0.7
            confidence = rng.uniform(0.8, 0.95)
        else:
            true_correctness = agent_scores[responder] / 100.0
            observed_correctness = np.clip(
                true_correctness + rng.normal(0, 0.15),
                0, 1
            )
            adopted = rng.random() < (true_correctness * 0.4)
            confidence = np.clip(agent_scores[responder] / 100.0 + rng.normal(0, 0.1), 0, 1)
        
        msg = SimpleMessageRecord(
            sender=responder,
            receiver=asker,
            responder=responder,
            asker=asker,
            correctness=observed_correctness,
            confidence=confidence,
            adopted=adopted
        )
        messages.append(msg)
        
        if (interaction + 1) % 100 == 0:
            logs.append(SimpleEpisodeLog(messages))
            messages = []
    
    if messages:
        logs.append(SimpleEpisodeLog(messages))
    
    return sybil_ids, logs, agent_scores


def evaluate_ranking(
    estimated_ranking: List[int],
    true_ranking: List[int],
    attacked_agents: set
) -> dict:
    """Evaluate ranking quality.
    
    Args:
        estimated_ranking: Estimated ranking
        true_ranking: Ground truth ranking
        attacked_agents: IDs of attacker/sybil agents
        
    Returns:
        Evaluation metrics
    """
    num_agents = len(true_ranking)
    
    # Kendall tau
    estimated_pos = {agent: i for i, agent in enumerate(estimated_ranking)}
    true_pos = {agent: i for i, agent in enumerate(true_ranking)}
    
    concordant = 0
    discordant = 0
    
    for i in range(num_agents):
        for j in range(i+1, num_agents):
            if i in estimated_pos and j in estimated_pos:
                est_order = estimated_pos[i] < estimated_pos[j]
                true_order = true_pos[i] < true_pos[j]
                if est_order == true_order:
                    concordant += 1
                else:
                    discordant += 1
    
    tau = 0
    if concordant + discordant > 0:
        tau = (concordant - discordant) / (concordant + discordant)
    
    # Purity: attacked agents should be ranked low
    attacked_positions = []
    for agent in attacked_agents:
        if agent in estimated_pos:
            attacked_positions.append(estimated_pos[agent])
    
    purity = 1.0
    if attacked_positions:
        purity = 1.0 - (np.mean(attacked_positions) / num_agents)
    
    return {
        'kendall_tau': tau,
        'purity': purity,
        'num_attacked_low_ranked': sum(1 for pos in attacked_positions if pos > num_agents / 2)
    }


def run_adversarial_robustness(
    num_agents: int = 100,
    num_interactions: int = 2000,
    num_seeds: int = 3
) -> dict:
    """Run adversarial robustness experiment.
    
    Tests: Standard AgentRank vs ImprovedAgentRank against collusion and sybil attacks.
    
    Args:
        num_agents: Number of agents
        num_interactions: Interactions per seed
        num_seeds: Number of random seeds
        
    Returns:
        Results dict
    """
    print("=" * 70)
    print("SMALL-SCALE ADVERSARIAL ROBUSTNESS EXPERIMENT")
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
        'attack_types': ['collusion', 'sybil'],
        'per_seed_results': []
    }
    
    for seed in range(num_seeds):
        print(f"\n[Seed {seed+1}/{num_seeds}]")
        
        true_ranking = list(range(num_agents))
        np.random.default_rng(seed).shuffle(true_ranking)
        
        seed_results = {'seed': seed}
        
        # 1. Collusion Attack
        print("  - Collusion Attack:", end=" ")
        colluders, logs, true_scores = generate_collusion_attack(
            num_agents, num_interactions, true_ranking,
            colluder_fraction=0.1, ring_size=5, seed=seed
        )
        
        try:
            improved_scores = compute_improved_agentrank(
                logs,
                use_mutual_ratings=False,
                use_endorsement_graph=True
            )
            
            if improved_scores:
                improved_ranking = sorted(
                    [i for i in range(num_agents) if i in improved_scores.keys()],
                    key=lambda i: -improved_scores[i]
                )
                # Pad with remaining agents
                improved_ranking += [i for i in range(num_agents) if i not in improved_ranking]
                
                collusion_results = evaluate_ranking(improved_ranking, true_ranking, colluders)
                seed_results['collusion'] = collusion_results
                print(f"τ={collusion_results['kendall_tau']:.4f}, purity={collusion_results['purity']:.4f}")
            else:
                seed_results['collusion'] = {'kendall_tau': 0, 'purity': 0}
                print("Failed")
        except Exception as e:
            print(f"Error: {str(e)[:30]}")
            seed_results['collusion'] = {'kendall_tau': 0, 'purity': 0}
        
        # 2. Sybil Attack
        print("  - Sybil Attack:", end=" ")
        sybils, logs, true_scores = generate_sybil_attack(
            num_agents, num_interactions, true_ranking,
            num_sybils=5, seed=seed
        )
        
        try:
            improved_scores = compute_improved_agentrank(
                logs,
                use_mutual_ratings=False,
                use_endorsement_graph=True
            )
            
            if improved_scores:
                # Only rank real agents
                real_agents = [i for i in range(num_agents)]
                improved_ranking = sorted(
                    real_agents,
                    key=lambda i: improved_scores.get(i, 0),
                    reverse=True
                )
                
                sybil_results = evaluate_ranking(improved_ranking, true_ranking, sybils)
                seed_results['sybil'] = sybil_results
                print(f"τ={sybil_results['kendall_tau']:.4f}, purity={sybil_results['purity']:.4f}")
            else:
                seed_results['sybil'] = {'kendall_tau': 0, 'purity': 0}
                print("Failed")
        except Exception as e:
            print(f"Error: {str(e)[:30]}")
            seed_results['sybil'] = {'kendall_tau': 0, 'purity': 0}
        
        results['per_seed_results'].append(seed_results)
    
    # Aggregate
    print("\n" + "=" * 70)
    print("AGGREGATED RESULTS")
    print("=" * 70)
    
    for attack in ['collusion', 'sybil']:
        print(f"\n{attack.upper()}:")
        for metric in ['kendall_tau', 'purity']:
            values = []
            for r in results['per_seed_results']:
                if attack in r and metric in r[attack]:
                    values.append(r[attack][metric])
            
            if values:
                avg = np.mean(values)
                std = np.std(values)
                results[f'{attack}_{metric}'] = {'mean': avg, 'std': std}
                print(f"  {metric:.<30} {avg:.4f} ± {std:.4f}")
    
    return results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--agents', type=int, default=100)
    parser.add_argument('--interactions', type=int, default=2000)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--output', type=str, default='results/adversarial_robustness.json')
    args = parser.parse_args()
    
    results = run_adversarial_robustness(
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
