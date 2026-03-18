"""BTL/Elo regime experiments for Markov-chain analysis."""
from __future__ import annotations

import numpy as np
from typing import List, Dict, Tuple
import sys
sys.path.insert(0, str(__file__).rsplit('\\', 2)[0])

from baselines.elo import OnlineElo, BatchElo
from baselines.uniform_averaging import UniformAveraging
from metrics.kendall_tau import normalized_kendall_tau


def generate_btl_skills(
    num_agents: int,
    distribution: str = 'uniform',
    seed: int = None
) -> np.ndarray:
    """Generate Bradley-Terry-Luce skill parameters.
    
    Args:
        num_agents: Number of agents
        distribution: 'uniform', 'spaced', 'clustered'
        seed: Random seed
        
    Returns:
        Skill array (log-scale for BTL)
    """
    if seed is not None:
        np.random.seed(seed)
    
    if distribution == 'uniform':
        skills = np.random.uniform(-2, 2, num_agents)
    elif distribution == 'spaced':
        skills = np.linspace(-2, 2, num_agents)
        np.random.shuffle(skills)
    elif distribution == 'clustered':
        # 3 clusters
        centers = [-1.5, 0, 1.5]
        skills = np.zeros(num_agents)
        for i in range(num_agents):
            center = centers[i % 3]
            skills[i] = center + np.random.normal(0, 0.3)
    else:
        skills = np.random.randn(num_agents)
    
    return skills


def btl_win_probability(skill_i: float, skill_j: float) -> float:
    """Compute win probability for i vs j under BTL model."""
    return 1 / (1 + np.exp(-(skill_i - skill_j)))


def sample_btl_match(skills: np.ndarray, i: int, j: int) -> bool:
    """Sample match outcome from BTL model."""
    p_i_wins = btl_win_probability(skills[i], skills[j])
    return np.random.random() < p_i_wins


def run_btl_experiment(
    num_agents: int,
    num_samples: int,
    distribution: str = 'uniform',
    checkpoint_interval: int = 100,
    seed: int = None
) -> Dict:
    """Run BTL experiment comparing Elo variants.
    
    Args:
        num_agents: Number of agents
        num_samples: Total matches to sample
        distribution: Skill distribution type
        checkpoint_interval: How often to record metrics
        seed: Random seed
        
    Returns:
        Results dict with convergence curves
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate true skills
    skills = generate_btl_skills(num_agents, distribution, seed)
    true_ranking = np.argsort(-skills).tolist()  # Best (highest skill) first
    
    # Initialize methods
    online_elo = OnlineElo(num_agents, k=32)
    batch_elo = BatchElo(num_agents, k=32)
    uniform_avg = UniformAveraging(num_agents)
    
    # Track convergence
    results = {
        'true_skills': skills.tolist(),
        'true_ranking': true_ranking,
        'checkpoints': [],
        'online_elo': {'tau_curve': [], 'mse_curve': []},
        'batch_elo': {'tau_curve': [], 'mse_curve': []},
        'uniform_avg': {'tau_curve': [], 'mse_curve': []},
    }
    
    batch_matches = []
    
    for t in range(num_samples):
        # Sample random pair
        i, j = np.random.choice(num_agents, 2, replace=False)
        i_wins = sample_btl_match(skills, i, j)
        
        # Update online Elo
        if i_wins:
            online_elo.update_match(i, j)
        else:
            online_elo.update_match(j, i)
        
        # Accumulate for batch Elo
        batch_matches.append((i, j) if i_wins else (j, i))
        
        # Update uniform averaging with win rate
        uniform_avg.update(i, 1.0 if i_wins else 0.0)
        uniform_avg.update(j, 0.0 if i_wins else 1.0)
        
        # Checkpoint
        if (t + 1) % checkpoint_interval == 0:
            results['checkpoints'].append(t + 1)
            
            # Online Elo
            elo_ranking = online_elo.get_ranking()
            elo_scores = online_elo.get_scores()
            # Normalize scores for MSE comparison
            elo_normalized = (elo_scores - elo_scores.mean()) / (elo_scores.std() + 1e-8)
            skills_normalized = (skills - skills.mean()) / (skills.std() + 1e-8)
            
            results['online_elo']['tau_curve'].append(
                normalized_kendall_tau(true_ranking, elo_ranking)
            )
            results['online_elo']['mse_curve'].append(
                np.mean((elo_normalized - skills_normalized) ** 2)
            )
            
            # Batch Elo (update every checkpoint)
            batch_elo.update_batch(batch_matches)
            batch_matches = []
            
            batch_ranking = batch_elo.get_ranking()
            batch_scores = batch_elo.get_scores()
            batch_normalized = (batch_scores - batch_scores.mean()) / (batch_scores.std() + 1e-8)
            
            results['batch_elo']['tau_curve'].append(
                normalized_kendall_tau(true_ranking, batch_ranking)
            )
            results['batch_elo']['mse_curve'].append(
                np.mean((batch_normalized - skills_normalized) ** 2)
            )
            
            # Uniform averaging
            ua_ranking = uniform_avg.get_ranking()
            results['uniform_avg']['tau_curve'].append(
                normalized_kendall_tau(true_ranking, ua_ranking)
            )
            # No MSE for uniform averaging (different scale)
            results['uniform_avg']['mse_curve'].append(np.nan)
    
    return results


def elo_sensitivity_analysis(
    num_agents: int,
    num_samples: int,
    k_values: List[float] = None,
    seed: int = None
) -> Dict:
    """Analyze Elo sensitivity to K-factor."""
    if k_values is None:
        k_values = [8, 16, 32, 64, 128]
    
    if seed is not None:
        np.random.seed(seed)
    
    skills = generate_btl_skills(num_agents, 'spaced', seed)
    true_ranking = np.argsort(-skills).tolist()
    
    results = {'k_values': k_values, 'final_tau': {}, 'convergence': {}}
    
    for k in k_values:
        elo = OnlineElo(num_agents, k=k)
        tau_curve = []
        
        for t in range(num_samples):
            i, j = np.random.choice(num_agents, 2, replace=False)
            i_wins = sample_btl_match(skills, i, j)
            
            if i_wins:
                elo.update_match(i, j)
            else:
                elo.update_match(j, i)
            
            if (t + 1) % 100 == 0:
                tau_curve.append(normalized_kendall_tau(true_ranking, elo.get_ranking()))
        
        results['final_tau'][k] = tau_curve[-1] if tau_curve else 0
        results['convergence'][k] = tau_curve
    
    return results
