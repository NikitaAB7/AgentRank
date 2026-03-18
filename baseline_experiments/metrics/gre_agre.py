"""GRE and AGRE metrics for sample efficiency evaluation."""
from __future__ import annotations

import numpy as np
from typing import List, Dict


def compute_gre(
    tau_values: List[float],
    iterations: List[int]
) -> float:
    """Compute Generalized Ranking Efficiency (GRE).
    
    GRE = Area under the tau-vs-iterations curve, normalized by max iterations.
    Higher = better sample efficiency (achieves good ranking faster).
    
    Args:
        tau_values: Kendall tau values at each checkpoint
        iterations: Iteration counts at each checkpoint
        
    Returns:
        GRE score in [0, 1]
    """
    if len(tau_values) != len(iterations):
        raise ValueError("tau_values and iterations must have same length")
    
    if len(tau_values) < 2:
        return tau_values[0] if tau_values else 0.0
    
    # Sort by iterations
    sorted_pairs = sorted(zip(iterations, tau_values))
    sorted_iters = [p[0] for p in sorted_pairs]
    sorted_taus = [p[1] for p in sorted_pairs]
    
    # Trapezoidal integration
    area = np.trapz(sorted_taus, sorted_iters)
    
    # Normalize by maximum possible area
    max_iter = sorted_iters[-1]
    min_iter = sorted_iters[0]
    max_area = max_iter - min_iter  # Perfect tau=1 throughout
    
    if max_area == 0:
        return sorted_taus[0]
    
    return area / max_area


def compute_agre(
    gre_method: float,
    gre_baseline: float
) -> float:
    """Compute Adjusted GRE (AGRE) relative to baseline.
    
    AGRE = GRE_method / GRE_baseline
    
    > 1 means method is more sample-efficient than baseline.
    
    Args:
        gre_method: GRE of method being evaluated
        gre_baseline: GRE of baseline method
        
    Returns:
        AGRE ratio
    """
    if gre_baseline <= 0:
        return float('inf') if gre_method > 0 else 1.0
    
    return gre_method / gre_baseline


def compute_convergence_iteration(
    tau_values: List[float],
    iterations: List[int],
    threshold: float = 0.95
) -> int:
    """Find first iteration where tau exceeds threshold.
    
    Args:
        tau_values: Kendall tau values at each checkpoint
        iterations: Iteration counts at each checkpoint
        threshold: Tau threshold for "convergence"
        
    Returns:
        First iteration exceeding threshold, or -1 if never reached
    """
    for t, i in zip(tau_values, iterations):
        if t >= threshold:
            return i
    return -1


def compute_sample_efficiency_curves(
    results: Dict[str, List[tuple]]
) -> Dict[str, Dict]:
    """Compute efficiency metrics for multiple methods.
    
    Args:
        results: Dict mapping method name to list of (iteration, tau) tuples
        
    Returns:
        Dict with GRE, convergence iteration for each method
    """
    metrics = {}
    
    for method, curve in results.items():
        iterations = [p[0] for p in curve]
        tau_values = [p[1] for p in curve]
        
        metrics[method] = {
            'gre': compute_gre(tau_values, iterations),
            'final_tau': tau_values[-1] if tau_values else 0.0,
            'convergence_95': compute_convergence_iteration(tau_values, iterations, 0.95),
            'convergence_90': compute_convergence_iteration(tau_values, iterations, 0.90),
        }
    
    # Add AGRE relative to UniformAveraging baseline
    if 'uniform_avg' in metrics:
        baseline_gre = metrics['uniform_avg']['gre']
        for method in metrics:
            metrics[method]['agre'] = compute_agre(metrics[method]['gre'], baseline_gre)
    
    return metrics
