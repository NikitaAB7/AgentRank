"""Adversarial Metrics - Attack-specific evaluation metrics."""
from __future__ import annotations

import numpy as np
from typing import Dict, List, Set, Tuple, Optional
from scipy.stats import kendalltau


class AdversarialMetrics:
    """Computes metrics for adversarial experiment evaluation."""
    
    @staticmethod
    def kendall_tau(true_ranking: List[int], pred_ranking: List[int], 
                    normalize: bool = True) -> float:
        """Compute Kendall tau rank correlation.
        
        Args:
            true_ranking: Ground truth ranking (best first)
            pred_ranking: Predicted ranking (best first)
            normalize: Whether to normalize to [0, 1]
            
        Returns:
            Kendall tau correlation
        """
        # Convert rankings to position arrays
        n = max(len(true_ranking), len(pred_ranking))
        
        true_pos = {agent: rank for rank, agent in enumerate(true_ranking)}
        pred_pos = {agent: rank for rank, agent in enumerate(pred_ranking)}
        
        common = set(true_pos.keys()) & set(pred_pos.keys())
        
        if len(common) < 2:
            return 0.5 if normalize else 0.0
        
        agents = sorted(common)
        true_ranks = [true_pos[a] for a in agents]
        pred_ranks = [pred_pos[a] for a in agents]
        
        tau, _ = kendalltau(true_ranks, pred_ranks)
        
        if normalize:
            return (tau + 1) / 2
        return tau
    
    @staticmethod
    def kendall_tau_subset(true_ranking: List[int], pred_ranking: List[int],
                           subset: Set[int], normalize: bool = True) -> float:
        """Compute Kendall tau on a subset of agents.
        
        Args:
            true_ranking: Ground truth ranking
            pred_ranking: Predicted ranking
            subset: Set of agent IDs to evaluate on
            normalize: Whether to normalize
            
        Returns:
            Kendall tau on subset
        """
        true_sub = [a for a in true_ranking if a in subset]
        pred_sub = [a for a in pred_ranking if a in subset]
        
        return AdversarialMetrics.kendall_tau(true_sub, pred_sub, normalize)
    
    @staticmethod
    def top_k_accuracy(true_ranking: List[int], pred_ranking: List[int], k: int) -> float:
        """Compute fraction of true top-k correctly identified.
        
        Args:
            true_ranking: Ground truth ranking
            pred_ranking: Predicted ranking
            k: Number of top agents
            
        Returns:
            Accuracy in [0, 1]
        """
        true_top_k = set(true_ranking[:k])
        pred_top_k = set(pred_ranking[:k])
        
        return len(true_top_k & pred_top_k) / k
    
    @staticmethod
    def top_k_pollution(true_ranking: List[int], pred_ranking: List[int],
                        adversarial_ids: Set[int], k: int) -> Dict[str, float]:
        """Compute how many adversarial agents appear in top-k.
        
        Args:
            true_ranking: Ground truth ranking
            pred_ranking: Predicted ranking
            adversarial_ids: Set of adversarial agent IDs
            k: Number of top agents
            
        Returns:
            Pollution metrics
        """
        pred_top_k = set(pred_ranking[:k])
        true_top_k = set(true_ranking[:k])
        
        adversarial_in_pred = adversarial_ids & pred_top_k
        adversarial_in_true = adversarial_ids & true_top_k
        
        # Pollution = adversarial agents that shouldn't be in top-k but appear
        pollution = adversarial_in_pred - adversarial_in_true
        
        return {
            'adversarial_in_top_k': len(adversarial_in_pred),
            'legitimate_adversarial_in_top_k': len(adversarial_in_true),
            'pollution_count': len(pollution),
            'pollution_rate': len(pollution) / k
        }
    
    @staticmethod
    def rank_gain(true_ranking: List[int], pred_ranking: List[int],
                  agent_ids: Set[int]) -> Dict[str, float]:
        """Compute rank gains for a set of agents.
        
        Args:
            true_ranking: Ground truth ranking
            pred_ranking: Predicted ranking
            agent_ids: Set of agent IDs to analyze
            
        Returns:
            Rank gain statistics
        """
        true_pos = {agent: rank for rank, agent in enumerate(true_ranking)}
        pred_pos = {agent: rank for rank, agent in enumerate(pred_ranking)}
        
        gains = []
        for agent in agent_ids:
            if agent in true_pos and agent in pred_pos:
                # Positive gain = moved up (lower position number)
                gain = true_pos[agent] - pred_pos[agent]
                gains.append(gain)
        
        if not gains:
            return {'avg_gain': 0, 'max_gain': 0, 'min_gain': 0}
        
        return {
            'avg_gain': np.mean(gains),
            'max_gain': max(gains),
            'min_gain': min(gains),
            'std_gain': np.std(gains),
            'positive_gains': sum(1 for g in gains if g > 0),
            'negative_gains': sum(1 for g in gains if g < 0)
        }
    
    @staticmethod
    def collusion_detection_accuracy(detected_colluders: Set[int],
                                     true_colluders: Set[int]) -> Dict[str, float]:
        """Compute collusion detection precision/recall.
        
        Args:
            detected_colluders: Agents flagged as colluders
            true_colluders: Actual colluder IDs
            
        Returns:
            Detection accuracy metrics
        """
        if len(detected_colluders) == 0:
            precision = 0.0
        else:
            true_positives = len(detected_colluders & true_colluders)
            precision = true_positives / len(detected_colluders)
        
        if len(true_colluders) == 0:
            recall = 1.0
        else:
            true_positives = len(detected_colluders & true_colluders)
            recall = true_positives / len(true_colluders)
        
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'true_positives': len(detected_colluders & true_colluders),
            'false_positives': len(detected_colluders - true_colluders),
            'false_negatives': len(true_colluders - detected_colluders)
        }
    
    @staticmethod
    def attack_success_rate(true_ranking: List[int], pred_ranking: List[int],
                            attacker_ids: Set[int], 
                            success_threshold: int = 50) -> Dict[str, float]:
        """Compute attack success rate.
        
        An attack is successful if attacker gains more than threshold ranks.
        
        Args:
            true_ranking: Ground truth ranking
            pred_ranking: Predicted ranking
            attacker_ids: Set of attacker agent IDs
            success_threshold: Minimum rank gain for success
            
        Returns:
            Attack success metrics
        """
        gains = AdversarialMetrics.rank_gain(true_ranking, pred_ranking, attacker_ids)
        
        true_pos = {agent: rank for rank, agent in enumerate(true_ranking)}
        pred_pos = {agent: rank for rank, agent in enumerate(pred_ranking)}
        
        successful = 0
        for agent in attacker_ids:
            if agent in true_pos and agent in pred_pos:
                gain = true_pos[agent] - pred_pos[agent]
                if gain >= success_threshold:
                    successful += 1
        
        return {
            'success_rate': successful / len(attacker_ids) if attacker_ids else 0,
            'successful_attacks': successful,
            'total_attackers': len(attacker_ids),
            **gains
        }
    
    @staticmethod
    def compute_all_metrics(true_ranking: List[int], pred_ranking: List[int],
                            adversarial_agents: Dict[str, Set[int]],
                            detected_colluders: Set[int] = None) -> Dict[str, any]:
        """Compute all adversarial metrics.
        
        Args:
            true_ranking: Ground truth ranking
            pred_ranking: Predicted ranking
            adversarial_agents: Dict mapping attack type to agent IDs
            detected_colluders: Agents detected as colluders (optional)
            
        Returns:
            Comprehensive metrics dictionary
        """
        # Get all adversarial agents
        all_adversarial = set()
        for agents in adversarial_agents.values():
            all_adversarial.update(agents)
        
        honest_agents = set(true_ranking) - all_adversarial
        
        metrics = {
            # Overall ranking quality
            'kendall_tau': AdversarialMetrics.kendall_tau(true_ranking, pred_ranking),
            'kendall_tau_honest': AdversarialMetrics.kendall_tau_subset(
                true_ranking, pred_ranking, honest_agents),
            
            # Top-k accuracy
            'top_1_accuracy': AdversarialMetrics.top_k_accuracy(true_ranking, pred_ranking, 1),
            'top_5_accuracy': AdversarialMetrics.top_k_accuracy(true_ranking, pred_ranking, 5),
            'top_10_accuracy': AdversarialMetrics.top_k_accuracy(true_ranking, pred_ranking, 10),
            
            # Top-k pollution
            'top_10_pollution': AdversarialMetrics.top_k_pollution(
                true_ranking, pred_ranking, all_adversarial, 10),
            'top_50_pollution': AdversarialMetrics.top_k_pollution(
                true_ranking, pred_ranking, all_adversarial, 50),
            'top_100_pollution': AdversarialMetrics.top_k_pollution(
                true_ranking, pred_ranking, all_adversarial, 100)
        }
        
        # Per-attack-type metrics
        for attack_type, attackers in adversarial_agents.items():
            if attackers:
                metrics[f'{attack_type}_rank_gain'] = AdversarialMetrics.rank_gain(
                    true_ranking, pred_ranking, attackers)
                metrics[f'{attack_type}_success'] = AdversarialMetrics.attack_success_rate(
                    true_ranking, pred_ranking, attackers)
        
        # Collusion detection accuracy
        if detected_colluders is not None and 'colluders' in adversarial_agents:
            metrics['collusion_detection'] = AdversarialMetrics.collusion_detection_accuracy(
                detected_colluders, adversarial_agents['colluders'])
        
        return metrics
    
    @staticmethod
    def format_results(metrics: Dict, indent: int = 0) -> str:
        """Format metrics for display.
        
        Args:
            metrics: Metrics dictionary
            indent: Indentation level
            
        Returns:
            Formatted string
        """
        lines = []
        prefix = "  " * indent
        
        for key, value in metrics.items():
            if isinstance(value, dict):
                lines.append(f"{prefix}{key}:")
                lines.append(AdversarialMetrics.format_results(value, indent + 1))
            elif isinstance(value, float):
                lines.append(f"{prefix}{key}: {value:.4f}")
            else:
                lines.append(f"{prefix}{key}: {value}")
        
        return "\n".join(lines)
