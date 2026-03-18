"""Plackett-Luce Model for generating rankings from skill parameters."""
from __future__ import annotations

import numpy as np
from typing import List, Optional


def sample_plackett_luce(skills: np.ndarray) -> List[int]:
    """Sample a ranking from Plackett-Luce model.
    
    Args:
        skills: Positive skill parameters for each agent
        
    Returns:
        Ranking (list of agent indices, best first)
    """
    n = len(skills)
    remaining = list(range(n))
    ranking = []
    
    current_skills = skills.copy()
    
    for _ in range(n):
        # Normalize to probabilities
        probs = current_skills[remaining] / current_skills[remaining].sum()
        
        # Sample next position
        idx = np.random.choice(len(remaining), p=probs)
        agent = remaining.pop(idx)
        ranking.append(agent)
    
    return ranking


def generate_pl_rankings(
    skills: np.ndarray,
    num_rankings: int,
    seed: int = None
) -> List[List[int]]:
    """Generate multiple rankings from Plackett-Luce model."""
    if seed is not None:
        np.random.seed(seed)
    
    return [sample_plackett_luce(skills) for _ in range(num_rankings)]


def generate_skill_parameters(
    num_agents: int,
    distribution: str = 'uniform',
    seed: int = None
) -> np.ndarray:
    """Generate skill parameters for agents.
    
    Args:
        num_agents: Number of agents
        distribution: 'uniform', 'exponential', 'clustered', 'spaced'
        seed: Random seed
        
    Returns:
        Skill array (positive values)
    """
    if seed is not None:
        np.random.seed(seed)
    
    if distribution == 'uniform':
        # Uniform in [0.1, 1.0]
        skills = np.random.uniform(0.1, 1.0, num_agents)
    
    elif distribution == 'exponential':
        # Heavy-tailed: few strong, many weak
        skills = np.random.exponential(1.0, num_agents)
        skills = skills / skills.max()  # Normalize
    
    elif distribution == 'clustered':
        # 3-4 clusters of similar skill
        num_clusters = min(4, num_agents // 2)
        cluster_centers = np.linspace(0.2, 1.0, num_clusters)
        cluster_std = 0.05
        
        skills = np.zeros(num_agents)
        for i in range(num_agents):
            center = cluster_centers[i % num_clusters]
            skills[i] = max(0.1, np.random.normal(center, cluster_std))
    
    elif distribution == 'spaced':
        # Evenly spaced skills (clear ranking)
        skills = np.linspace(0.1, 1.0, num_agents)
        np.random.shuffle(skills)  # Shuffle agent order
    
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    
    return skills


def plackett_luce_probability(ranking: List[int], skills: np.ndarray) -> float:
    """Compute probability of ranking under Plackett-Luce model."""
    prob = 1.0
    remaining_skill = skills.sum()
    
    for agent in ranking:
        prob *= skills[agent] / remaining_skill
        remaining_skill -= skills[agent]
    
    return prob


def estimate_skills_mle(
    rankings: List[List[int]],
    num_agents: int,
    max_iter: int = 100
) -> np.ndarray:
    """Estimate Plackett-Luce skills via MM algorithm."""
    skills = np.ones(num_agents)
    
    for _ in range(max_iter):
        # Count appearances at each position
        numerator = np.zeros(num_agents)
        denominator = np.zeros(num_agents)
        
        for ranking in rankings:
            remaining_skill = skills.sum()
            for pos, agent in enumerate(ranking):
                numerator[agent] += 1
                
                for a in ranking[pos:]:
                    denominator[a] += 1 / remaining_skill
                
                remaining_skill -= skills[agent]
        
        # Update
        new_skills = numerator / (denominator + 1e-8)
        new_skills = new_skills / new_skills.sum()  # Normalize
        
        if np.allclose(skills, new_skills, atol=1e-6):
            break
        
        skills = new_skills
    
    return skills
