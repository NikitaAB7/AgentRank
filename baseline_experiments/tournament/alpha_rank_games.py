"""Tournament experiments for α-Rank comparison (non-transitive games)."""
from __future__ import annotations

import numpy as np
from typing import List, Dict, Tuple
import sys
sys.path.insert(0, str(__file__).rsplit('\\', 2)[0])

from baselines.alpha_rank_baseline import AlphaRankBaseline
from baselines.elo import OnlineElo
from baselines.copeland_dueling import CopelandDuelingBandits
from metrics.kendall_tau import normalized_kendall_tau


def generate_rps_game() -> np.ndarray:
    """Generate Rock-Paper-Scissors payoff matrix (3 agents)."""
    return np.array([
        [0, -1, 1],   # Rock
        [1, 0, -1],   # Paper
        [-1, 1, 0]    # Scissors
    ], dtype=float)


def generate_random_tournament(
    num_agents: int,
    cycle_density: float = 0.3,
    seed: int = None
) -> np.ndarray:
    """Generate random tournament with controlled non-transitivity.
    
    Args:
        num_agents: Number of agents
        cycle_density: Fraction of triplets that form cycles (0 = transitive)
        seed: Random seed
        
    Returns:
        Payoff matrix where payoff[i,j] is i's expected score vs j
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Start with random tournament
    payoff = np.random.randn(num_agents, num_agents) * 0.3
    
    # Make antisymmetric: payoff[i,j] = -payoff[j,i]
    payoff = (payoff - payoff.T) / 2
    
    # Diagonal = 0
    np.fill_diagonal(payoff, 0)
    
    # Inject deliberate cycles
    num_cycles = int(num_agents * cycle_density)
    for _ in range(num_cycles):
        # Pick random triplet
        if num_agents < 3:
            break
        i, j, k = np.random.choice(num_agents, 3, replace=False)
        
        # Create cycle: i > j > k > i
        # Set margins explicitly
        margin = 0.5 + np.random.random() * 0.5
        payoff[i, j] = margin
        payoff[j, i] = -margin
        payoff[j, k] = margin
        payoff[k, j] = -margin
        payoff[k, i] = margin
        payoff[i, k] = -margin
    
    return payoff


def sample_match_from_payoff(
    payoff: np.ndarray,
    i: int,
    j: int,
    noise: float = 0.1
) -> bool:
    """Sample match outcome from payoff matrix.
    
    Args:
        payoff: Payoff matrix
        i, j: Agent indices
        noise: Noise level for probabilistic outcome
        
    Returns:
        True if i wins
    """
    margin = payoff[i, j]
    # Sigmoid transformation
    p_i_wins = 1 / (1 + np.exp(-margin / noise))
    return np.random.random() < p_i_wins


def run_alpha_rank_comparison(
    payoff: np.ndarray,
    num_samples: int,
    methods: List[str] = None
) -> Dict[str, Dict]:
    """Compare AgentRank and baselines against α-Rank ground truth.
    
    Args:
        payoff: Payoff matrix
        num_samples: Number of matches to sample
        methods: Methods to evaluate
        
    Returns:
        Results dict with rankings and metrics per method
    """
    if methods is None:
        methods = ['alpha_rank', 'elo', 'copeland']
    
    n = payoff.shape[0]
    
    # Ground truth: α-Rank
    alpha_rank = AlphaRankBaseline(alpha=0.1)
    alpha_rank.set_payoff_matrix(payoff)
    true_ranking = alpha_rank.get_ranking()
    
    # Initialize methods
    elo = OnlineElo(n)
    copeland = CopelandDuelingBandits(n)
    
    # Collect matches
    matches = []
    for _ in range(num_samples):
        i, j = np.random.choice(n, 2, replace=False)
        i_wins = sample_match_from_payoff(payoff, i, j)
        matches.append((i, j, i_wins))
        
        # Update methods
        if i_wins:
            elo.update_match(i, j)
        else:
            elo.update_match(j, i)
        copeland.update(i, j, i_wins)
    
    # Compute rankings
    results = {
        'true_ranking': true_ranking,
        'alpha_rank_scores': alpha_rank.get_scores(),
        'methods': {}
    }
    
    # Elo
    elo_ranking = elo.get_ranking()
    results['methods']['elo'] = {
        'ranking': elo_ranking,
        'tau': normalized_kendall_tau(true_ranking, elo_ranking),
        'scores': elo.get_scores()
    }
    
    # Copeland
    copeland_ranking = copeland.get_ranking()
    results['methods']['copeland'] = {
        'ranking': copeland_ranking,
        'tau': normalized_kendall_tau(true_ranking, copeland_ranking),
        'scores': copeland.get_scores()
    }
    
    return results


def detect_cycles_in_tournament(payoff: np.ndarray) -> List[Tuple[int, int, int]]:
    """Detect all 3-cycles in tournament."""
    n = payoff.shape[0]
    cycles = []
    
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                # Check i > j > k > i
                if payoff[i, j] > 0 and payoff[j, k] > 0 and payoff[k, i] > 0:
                    cycles.append((i, j, k))
                # Check j > i > k > j
                elif payoff[j, i] > 0 and payoff[i, k] > 0 and payoff[k, j] > 0:
                    cycles.append((j, i, k))
    
    return cycles


def cycle_sensitivity(
    true_ranking: List[int],
    pred_ranking: List[int],
    cycles: List[Tuple[int, int, int]]
) -> float:
    """Measure how well method handles cyclic relationships.
    
    Returns fraction of cycle members correctly ranked relative to each other.
    """
    if not cycles:
        return 1.0
    
    true_pos = {a: i for i, a in enumerate(true_ranking)}
    pred_pos = {a: i for i, a in enumerate(pred_ranking)}
    
    correct = 0
    total = 0
    
    for cycle in cycles:
        for i in range(3):
            for j in range(i + 1, 3):
                a, b = cycle[i], cycle[j]
                true_order = true_pos[a] < true_pos[b]
                pred_order = pred_pos[a] < pred_pos[b]
                if true_order == pred_order:
                    correct += 1
                total += 1
    
    return correct / total if total > 0 else 1.0
