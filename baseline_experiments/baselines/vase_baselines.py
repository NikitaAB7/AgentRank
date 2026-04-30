"""
VasE (Voting-as-Evaluation) Suite Baselines

Implements social choice theory methods for agent ranking:
- Plurality: First-place vote counts
- Borda: Positional voting (Borda count)
- Copeland: Pairwise win counts (Condorcet-style)
- Kemeny-Young: Optimal ranking minimizing Kendall-tau
- Schulze: Beatpath / Condorcet-consistent ranking
- Maximal Lotteries (IML): Probabilistic ranking via LP

Reference: Ge et al., "Voting-as-Evaluation" (VasE), NeurIPS 2024
"""
from __future__ import annotations

import numpy as np
from typing import List, Dict, Tuple, Optional
from itertools import permutations
from scipy.optimize import linprog
import warnings


class PluralityVoting:
    """Plurality voting: Count first-place finishes per task.
    
    Each task contributes one vote to its top-performing agent.
    Simple but susceptible to vote-splitting.
    """
    
    def __init__(self, num_agents: int):
        self.num_agents = num_agents
        self.first_place_counts = np.zeros(num_agents)
        self.total_tasks = 0
    
    def add_task_scores(self, task_scores: Dict[int, float]):
        """Record scores for a task. Winner gets 1 vote."""
        if not task_scores:
            return
        winner = max(task_scores.keys(), key=lambda x: task_scores[x])
        self.first_place_counts[winner] += 1
        self.total_tasks += 1
    
    def add_task_ranking(self, ranking: List[int]):
        """Add from explicit ranking (first = best)."""
        if ranking:
            self.first_place_counts[ranking[0]] += 1
            self.total_tasks += 1
    
    def get_scores(self) -> np.ndarray:
        """Return plurality vote counts."""
        return self.first_place_counts.copy()
    
    def get_ranking(self) -> List[int]:
        """Return agents ranked by vote count (descending)."""
        return np.argsort(-self.first_place_counts).tolist()
    
    def reset(self):
        self.first_place_counts = np.zeros(self.num_agents)
        self.total_tasks = 0


class BordaCount:
    """Borda count: Positional voting system.
    
    For each task, agent ranked k-th (0-indexed) gets (n-1-k) points.
    Best agent gets n-1 points, worst gets 0.
    More robust than plurality to vote-splitting.
    """
    
    def __init__(self, num_agents: int):
        self.num_agents = num_agents
        self.borda_scores = np.zeros(num_agents)
        self.total_tasks = 0
    
    def add_task_scores(self, task_scores: Dict[int, float]):
        """Derive ranking from scores and assign Borda points."""
        if not task_scores:
            return
        
        # Sort agents by score (descending)
        sorted_agents = sorted(task_scores.keys(), key=lambda x: task_scores[x], reverse=True)
        n = len(sorted_agents)
        
        for rank, agent_id in enumerate(sorted_agents):
            self.borda_scores[agent_id] += (n - 1 - rank)
        
        self.total_tasks += 1
    
    def add_task_ranking(self, ranking: List[int]):
        """Add from explicit ranking."""
        n = len(ranking)
        for rank, agent_id in enumerate(ranking):
            self.borda_scores[agent_id] += (n - 1 - rank)
        self.total_tasks += 1
    
    def get_scores(self) -> np.ndarray:
        """Return normalized Borda scores."""
        if self.total_tasks == 0:
            return np.zeros(self.num_agents)
        return self.borda_scores / (self.total_tasks * (self.num_agents - 1) + 1e-8)
    
    def get_ranking(self) -> List[int]:
        """Return agents ranked by Borda score."""
        return np.argsort(-self.borda_scores).tolist()
    
    def reset(self):
        self.borda_scores = np.zeros(self.num_agents)
        self.total_tasks = 0


class CopelandMethod:
    """Copeland method: Pairwise comparison voting.
    
    Copeland score = (# opponents beaten) - (# opponents lost to)
    Satisfies Condorcet criterion: if an agent beats all others head-to-head,
    they are ranked first.
    """
    
    def __init__(self, num_agents: int):
        self.num_agents = num_agents
        # pairwise_wins[i,j] = # times i beat j
        self.pairwise_wins = np.zeros((num_agents, num_agents))
        self.pairwise_counts = np.zeros((num_agents, num_agents))
    
    def add_task_scores(self, task_scores: Dict[int, float]):
        """Update pairwise comparisons from task scores."""
        agents = list(task_scores.keys())
        
        for i, agent_i in enumerate(agents):
            for agent_j in agents[i+1:]:
                score_i = task_scores[agent_i]
                score_j = task_scores[agent_j]
                
                self.pairwise_counts[agent_i, agent_j] += 1
                self.pairwise_counts[agent_j, agent_i] += 1
                
                if score_i > score_j:
                    self.pairwise_wins[agent_i, agent_j] += 1
                elif score_j > score_i:
                    self.pairwise_wins[agent_j, agent_i] += 1
                else:
                    # Tie: 0.5 each
                    self.pairwise_wins[agent_i, agent_j] += 0.5
                    self.pairwise_wins[agent_j, agent_i] += 0.5
    
    def add_pairwise(self, i: int, j: int, i_wins: bool):
        """Direct pairwise update."""
        self.pairwise_counts[i, j] += 1
        self.pairwise_counts[j, i] += 1
        if i_wins:
            self.pairwise_wins[i, j] += 1
        else:
            self.pairwise_wins[j, i] += 1
    
    def win_matrix(self) -> np.ndarray:
        """Return matrix where M[i,j] = P(i > j)."""
        with np.errstate(divide='ignore', invalid='ignore'):
            probs = self.pairwise_wins / (self.pairwise_counts + 1e-8)
        return probs
    
    def copeland_scores(self) -> np.ndarray:
        """Compute Copeland scores: wins - losses."""
        win_probs = self.win_matrix()
        
        # i beats j if P(i>j) > 0.5
        wins = (win_probs > 0.5).sum(axis=1)
        losses = (win_probs < 0.5).sum(axis=1)
        
        return wins.astype(float) - losses.astype(float)
    
    def get_scores(self) -> np.ndarray:
        return self.copeland_scores()
    
    def get_ranking(self) -> List[int]:
        scores = self.copeland_scores()
        # Tie-break by total win margin
        win_probs = self.win_matrix()
        margins = (win_probs - 0.5).sum(axis=1)
        combined = scores + 0.001 * margins
        return np.argsort(-combined).tolist()
    
    def condorcet_winner(self) -> Optional[int]:
        """Return Condorcet winner if exists."""
        scores = self.copeland_scores()
        max_possible = self.num_agents - 1
        candidates = np.where(scores == max_possible)[0]
        return int(candidates[0]) if len(candidates) == 1 else None
    
    def reset(self):
        self.pairwise_wins = np.zeros((self.num_agents, self.num_agents))
        self.pairwise_counts = np.zeros((self.num_agents, self.num_agents))


class SchulzeMethod:
    """Schulze method (Beatpath): Strongest path between candidates.
    
    Satisfies: Condorcet criterion, clone independence, monotonicity.
    Winner is the candidate whose strongest path to all others dominates.
    """
    
    def __init__(self, num_agents: int):
        self.num_agents = num_agents
        self.pairwise_wins = np.zeros((num_agents, num_agents))
        self.pairwise_counts = np.zeros((num_agents, num_agents))
    
    def add_task_scores(self, task_scores: Dict[int, float]):
        """Update pairwise preferences from task scores."""
        agents = list(task_scores.keys())
        
        for i, agent_i in enumerate(agents):
            for agent_j in agents[i+1:]:
                score_i = task_scores[agent_i]
                score_j = task_scores[agent_j]
                
                self.pairwise_counts[agent_i, agent_j] += 1
                self.pairwise_counts[agent_j, agent_i] += 1
                
                if score_i > score_j:
                    self.pairwise_wins[agent_i, agent_j] += 1
                elif score_j > score_i:
                    self.pairwise_wins[agent_j, agent_i] += 1
    
    def add_pairwise(self, i: int, j: int, i_wins: bool):
        """Direct pairwise update."""
        self.pairwise_counts[i, j] += 1
        self.pairwise_counts[j, i] += 1
        if i_wins:
            self.pairwise_wins[i, j] += 1
        else:
            self.pairwise_wins[j, i] += 1
    
    def margin_matrix(self) -> np.ndarray:
        """Compute margin of victory matrix."""
        # d[i,j] = # voters preferring i over j
        return self.pairwise_wins - self.pairwise_wins.T
    
    def strongest_paths(self) -> np.ndarray:
        """Compute strongest path strengths using Floyd-Warshall variant."""
        n = self.num_agents
        d = self.margin_matrix()
        
        # p[i,j] = strength of strongest path from i to j
        p = np.zeros((n, n))
        
        # Initialize direct edges
        for i in range(n):
            for j in range(n):
                if i != j and d[i, j] > 0:
                    p[i, j] = d[i, j]
        
        # Floyd-Warshall to find strongest paths
        for k in range(n):
            for i in range(n):
                if i == k:
                    continue
                for j in range(n):
                    if j == k or j == i:
                        continue
                    # Strongest path through k
                    via_k = min(p[i, k], p[k, j])
                    if via_k > p[i, j]:
                        p[i, j] = via_k
        
        return p
    
    def get_scores(self) -> np.ndarray:
        """Return Schulze ranking scores."""
        p = self.strongest_paths()
        n = self.num_agents
        
        # Score = number of opponents i dominates
        # i dominates j if p[i,j] > p[j,i]
        scores = np.zeros(n)
        for i in range(n):
            for j in range(n):
                if i != j and p[i, j] > p[j, i]:
                    scores[i] += 1
        
        return scores
    
    def get_ranking(self) -> List[int]:
        """Return Schulze ranking."""
        p = self.strongest_paths()
        n = self.num_agents
        
        # Build dominance relation for tie-breaking
        scores = self.get_scores()
        strengths = p.sum(axis=1)  # Secondary criterion
        
        combined = scores + 0.001 * strengths
        return np.argsort(-combined).tolist()
    
    def reset(self):
        self.pairwise_wins = np.zeros((self.num_agents, self.num_agents))
        self.pairwise_counts = np.zeros((self.num_agents, self.num_agents))


class KemenyYoung:
    """Kemeny-Young method: Optimal consensus ranking.
    
    Finds the ranking that minimizes total Kendall-tau distance
    to all individual task rankings. Computationally expensive (O(n!))
    so uses heuristics for n > 8.
    """
    
    def __init__(self, num_agents: int):
        self.num_agents = num_agents
        self.task_rankings: List[List[int]] = []
        self.pairwise_prefs = np.zeros((num_agents, num_agents))
    
    def add_task_scores(self, task_scores: Dict[int, float]):
        """Add a task's ranking derived from scores."""
        if not task_scores:
            return
        
        sorted_agents = sorted(task_scores.keys(), key=lambda x: task_scores[x], reverse=True)
        self.task_rankings.append(sorted_agents)
        
        # Update pairwise preference counts
        for i, agent_i in enumerate(sorted_agents):
            for agent_j in sorted_agents[i+1:]:
                self.pairwise_prefs[agent_i, agent_j] += 1
    
    def add_task_ranking(self, ranking: List[int]):
        """Add explicit ranking."""
        self.task_rankings.append(list(ranking))
        for i, agent_i in enumerate(ranking):
            for agent_j in ranking[i+1:]:
                self.pairwise_prefs[agent_i, agent_j] += 1
    
    def kendall_distance(self, ranking: List[int]) -> int:
        """Compute total Kendall-tau distance to all task rankings."""
        total = 0
        for task_ranking in self.task_rankings:
            # Count disagreements
            pos_in_task = {a: i for i, a in enumerate(task_ranking)}
            for i, a in enumerate(ranking):
                for b in ranking[i+1:]:
                    if a in pos_in_task and b in pos_in_task:
                        # Disagreement if task ranking has b before a
                        if pos_in_task[b] < pos_in_task[a]:
                            total += 1
        return total
    
    def _exact_kemeny(self) -> List[int]:
        """Exact Kemeny computation (exponential, use only for small n)."""
        agents = list(range(self.num_agents))
        best_ranking = agents
        best_distance = self.kendall_distance(agents)
        
        for perm in permutations(agents):
            dist = self.kendall_distance(list(perm))
            if dist < best_distance:
                best_distance = dist
                best_ranking = list(perm)
        
        return best_ranking
    
    def _heuristic_kemeny(self) -> List[int]:
        """Heuristic Kemeny using Copeland + local search."""
        # Start with Copeland ranking
        n = self.num_agents
        copeland_scores = np.zeros(n)
        for i in range(n):
            for j in range(n):
                if i != j and self.pairwise_prefs[i, j] > self.pairwise_prefs[j, i]:
                    copeland_scores[i] += 1
        
        ranking = np.argsort(-copeland_scores).tolist()
        best_dist = self.kendall_distance(ranking)
        
        # Local search: swap adjacent pairs
        improved = True
        max_iterations = 100
        iterations = 0
        
        while improved and iterations < max_iterations:
            improved = False
            iterations += 1
            for i in range(len(ranking) - 1):
                # Try swapping positions i and i+1
                new_ranking = ranking.copy()
                new_ranking[i], new_ranking[i+1] = new_ranking[i+1], new_ranking[i]
                new_dist = self.kendall_distance(new_ranking)
                
                if new_dist < best_dist:
                    ranking = new_ranking
                    best_dist = new_dist
                    improved = True
                    break
        
        return ranking
    
    def get_ranking(self) -> List[int]:
        """Return Kemeny-optimal ranking."""
        if not self.task_rankings:
            return list(range(self.num_agents))
        
        if self.num_agents <= 8:
            return self._exact_kemeny()
        else:
            return self._heuristic_kemeny()
    
    def get_scores(self) -> np.ndarray:
        """Return scores based on ranking position."""
        ranking = self.get_ranking()
        scores = np.zeros(self.num_agents)
        for pos, agent in enumerate(ranking):
            scores[agent] = (self.num_agents - pos) / self.num_agents
        return scores
    
    def reset(self):
        self.task_rankings = []
        self.pairwise_prefs = np.zeros((self.num_agents, self.num_agents))


class MaximalLotteries:
    """Maximal Lotteries / Iterative Maximal Lotteries (IML).
    
    Finds probability distribution p over agents such that no other
    distribution can beat p in expectation under the margin matrix.
    Satisfies population consistency and clone-proofness.
    """
    
    def __init__(self, num_agents: int):
        self.num_agents = num_agents
        self.pairwise_wins = np.zeros((num_agents, num_agents))
        self.pairwise_counts = np.zeros((num_agents, num_agents))
        self.score_sums = np.zeros(num_agents)
        self.score_counts = np.zeros(num_agents)
    
    def add_task_scores(self, task_scores: Dict[int, float]):
        """Update from task scores."""
        agents = list(task_scores.keys())
        
        # Update individual scores
        for agent_id, score in task_scores.items():
            self.score_sums[agent_id] += score
            self.score_counts[agent_id] += 1
        
        # Update pairwise
        for i, agent_i in enumerate(agents):
            for agent_j in agents[i+1:]:
                self.pairwise_counts[agent_i, agent_j] += 1
                self.pairwise_counts[agent_j, agent_i] += 1
                
                if task_scores[agent_i] > task_scores[agent_j]:
                    self.pairwise_wins[agent_i, agent_j] += 1
                elif task_scores[agent_j] > task_scores[agent_i]:
                    self.pairwise_wins[agent_j, agent_i] += 1
                else:
                    self.pairwise_wins[agent_i, agent_j] += 0.5
                    self.pairwise_wins[agent_j, agent_i] += 0.5
    
    def add_pairwise(self, i: int, j: int, margin: float):
        """Add pairwise comparison with continuous margin."""
        self.pairwise_counts[i, j] += 1
        self.pairwise_counts[j, i] += 1
        
        if margin > 0:
            self.pairwise_wins[i, j] += 1
        elif margin < 0:
            self.pairwise_wins[j, i] += 1
        else:
            self.pairwise_wins[i, j] += 0.5
            self.pairwise_wins[j, i] += 0.5
    
    def margin_matrix(self) -> np.ndarray:
        """Compute margin matrix M[i,j] = P(i>j) - P(j>i)."""
        with np.errstate(divide='ignore', invalid='ignore'):
            win_probs = self.pairwise_wins / (self.pairwise_counts + 1e-8)
        return win_probs - win_probs.T
    
    def compute_maximal_lottery(self) -> np.ndarray:
        """Solve LP to find maximal lottery distribution."""
        n = self.num_agents
        M = self.margin_matrix()
        
        # LP: maximize z (min margin against any pure strategy)
        # Variables: [p_1, ..., p_n, z]
        c = np.zeros(n + 1)
        c[-1] = -1  # Maximize z
        
        # Constraints: M^T p >= z*1  (margin against each alternative >= z)
        # Rewrite: -M^T p + z <= 0
        A_ub = np.zeros((n, n + 1))
        for j in range(n):
            A_ub[j, :n] = -M[:, j]
            A_ub[j, -1] = 1
        b_ub = np.zeros(n)
        
        # Equality: sum(p) = 1
        A_eq = np.zeros((1, n + 1))
        A_eq[0, :n] = 1
        b_eq = np.array([1.0])
        
        # Bounds: p >= 0, z unbounded
        bounds = [(0, 1) for _ in range(n)] + [(None, None)]
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                               bounds=bounds, method='highs')
            if result.success:
                return result.x[:n]
        except Exception:
            pass
        
        # Fallback: uniform
        return np.ones(n) / n
    
    def iterative_maximal_lottery(self) -> List[int]:
        """IML: Iteratively remove winners to get full ranking."""
        n = self.num_agents
        remaining = list(range(n))
        ranking = []
        
        for _ in range(n):
            if len(remaining) == 1:
                ranking.append(remaining[0])
                break
            
            # Compute maximal lottery on remaining agents
            sub_n = len(remaining)
            sub_M = np.zeros((sub_n, sub_n))
            M_full = self.margin_matrix()
            
            for i, ri in enumerate(remaining):
                for j, rj in enumerate(remaining):
                    sub_M[i, j] = M_full[ri, rj]
            
            # Solve for sub-problem
            c = np.zeros(sub_n + 1)
            c[-1] = -1
            
            A_ub = np.zeros((sub_n, sub_n + 1))
            for j in range(sub_n):
                A_ub[j, :sub_n] = -sub_M[:, j]
                A_ub[j, -1] = 1
            b_ub = np.zeros(sub_n)
            
            A_eq = np.zeros((1, sub_n + 1))
            A_eq[0, :sub_n] = 1
            b_eq = np.array([1.0])
            
            bounds = [(0, 1) for _ in range(sub_n)] + [(None, None)]
            
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                                   bounds=bounds, method='highs')
                if result.success:
                    p = result.x[:sub_n]
                    winner_idx = int(np.argmax(p))
                else:
                    winner_idx = 0
            except Exception:
                winner_idx = 0
            
            winner = remaining[winner_idx]
            ranking.append(winner)
            remaining.remove(winner)
        
        return ranking
    
    def get_scores(self) -> np.ndarray:
        """Return maximal lottery probabilities."""
        return self.compute_maximal_lottery()
    
    def get_ranking(self) -> List[int]:
        """Return IML ranking."""
        return self.iterative_maximal_lottery()
    
    def reset(self):
        self.pairwise_wins = np.zeros((self.num_agents, self.num_agents))
        self.pairwise_counts = np.zeros((self.num_agents, self.num_agents))
        self.score_sums = np.zeros(self.num_agents)
        self.score_counts = np.zeros(self.num_agents)


class NashAveraging:
    """Nash Averaging: Game-theoretic agent evaluation.
    
    Models evaluation as a two-player game where:
    - Row player selects an agent
    - Column player selects a task
    - Payoff is the agent's score on that task
    
    Nash equilibrium gives clone-proof scores but may be unstable.
    """
    
    def __init__(self, num_agents: int):
        self.num_agents = num_agents
        self.agent_task_scores: Dict[Tuple[int, int], List[float]] = {}
        self.num_tasks = 0
    
    def add_task_scores(self, task_scores: Dict[int, float]):
        """Add scores for a new task."""
        task_id = self.num_tasks
        for agent_id, score in task_scores.items():
            key = (agent_id, task_id)
            if key not in self.agent_task_scores:
                self.agent_task_scores[key] = []
            self.agent_task_scores[key].append(score)
        self.num_tasks += 1
    
    def payoff_matrix(self) -> np.ndarray:
        """Construct agent x task payoff matrix."""
        if self.num_tasks == 0:
            return np.zeros((self.num_agents, 1))
        
        P = np.zeros((self.num_agents, self.num_tasks))
        
        for (agent_id, task_id), scores in self.agent_task_scores.items():
            P[agent_id, task_id] = np.mean(scores)
        
        return P
    
    def compute_nash_equilibrium(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Nash equilibrium using linear programming.
        
        For zero-sum games, finds minimax strategy.
        Returns (agent_probs, task_probs).
        """
        P = self.payoff_matrix()
        n_agents, n_tasks = P.shape
        
        if n_agents == 0 or n_tasks == 0:
            return np.ones(n_agents) / max(1, n_agents), np.ones(n_tasks) / max(1, n_tasks)
        
        # Normalize payoffs to [0,1] for numerical stability
        P_min, P_max = P.min(), P.max()
        if P_max > P_min:
            P_norm = (P - P_min) / (P_max - P_min)
        else:
            P_norm = np.ones_like(P) * 0.5
        
        # Solve for agent strategy (row player)
        # maximize v s.t. P^T x >= v, sum(x) = 1, x >= 0
        c = np.zeros(n_agents + 1)
        c[-1] = -1  # maximize v
        
        A_ub = np.zeros((n_tasks, n_agents + 1))
        A_ub[:, :n_agents] = -P_norm.T
        A_ub[:, -1] = 1
        b_ub = np.zeros(n_tasks)
        
        A_eq = np.zeros((1, n_agents + 1))
        A_eq[0, :n_agents] = 1
        b_eq = np.array([1.0])
        
        bounds = [(0, 1) for _ in range(n_agents)] + [(None, None)]
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                               bounds=bounds, method='highs')
            if result.success:
                agent_probs = result.x[:n_agents]
                agent_probs = np.maximum(agent_probs, 0)
                agent_probs /= agent_probs.sum() + 1e-8
            else:
                agent_probs = np.ones(n_agents) / n_agents
        except Exception:
            agent_probs = np.ones(n_agents) / n_agents
        
        # Task probs (column player) - similar but transposed
        try:
            c = np.zeros(n_tasks + 1)
            c[-1] = 1  # minimize v (adversarial task selection)
            
            A_ub = np.zeros((n_agents, n_tasks + 1))
            A_ub[:, :n_tasks] = P_norm
            A_ub[:, -1] = -1
            b_ub = np.zeros(n_agents)
            
            A_eq = np.zeros((1, n_tasks + 1))
            A_eq[0, :n_tasks] = 1
            b_eq = np.array([1.0])
            
            bounds = [(0, 1) for _ in range(n_tasks)] + [(None, None)]
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                               bounds=bounds, method='highs')
            if result.success:
                task_probs = result.x[:n_tasks]
                task_probs = np.maximum(task_probs, 0)
                task_probs /= task_probs.sum() + 1e-8
            else:
                task_probs = np.ones(n_tasks) / n_tasks
        except Exception:
            task_probs = np.ones(n_tasks) / n_tasks
        
        return agent_probs, task_probs
    
    def get_scores(self) -> np.ndarray:
        """Return Nash equilibrium agent selection probabilities."""
        agent_probs, _ = self.compute_nash_equilibrium()
        return agent_probs
    
    def get_ranking(self) -> List[int]:
        """Return agents ranked by Nash equilibrium probability."""
        scores = self.get_scores()
        return np.argsort(-scores).tolist()
    
    def expected_value(self) -> float:
        """Compute game value at equilibrium."""
        P = self.payoff_matrix()
        agent_probs, task_probs = self.compute_nash_equilibrium()
        return float(agent_probs @ P @ task_probs)
    
    def reset(self):
        self.agent_task_scores = {}
        self.num_tasks = 0
