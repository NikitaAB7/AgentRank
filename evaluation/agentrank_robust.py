"""
AgentRankRobust: Enhanced AgentRank with three key defenses:

1. SPARSE ENDORSEMENT GRAPH FOR PAGERANK
   - Agents explicitly endorse others based on observed competence
   - Endorsement threshold prevents noise from creating dense graphs
   - PageRank on sparse graph gives meaningful trust weights
   
2. RING COLLUSION DETECTION  
   - Tracks directed rating patterns to build a "who-rates-whom" graph
   - Detects cycles (A→B→C→A) with cycle counting algorithm
   - Agents in many cycles get flagged and downweighted
   
3. SYBIL RESISTANCE
   - New raters must build trust through consistent ratings
   - Proof-of-work: ratings accuracy compared to trusted raters
   - Trust propagates from established raters to newcomers
   - Velocity limits prevent rapid Sybil swarms
"""

import numpy as np
from collections import defaultdict
from typing import Dict, Set, List, Tuple, Optional
import heapq


class SparseEndorsementGraph:
    """
    Maintains a sparse endorsement graph among RATERS where raters endorse 
    other raters based on rating agreement (similar assessments = trust).
    
    This creates a trust network: if rater A and B consistently agree on
    agent ratings, they endorse each other, building a web of trust.
    """
    
    def __init__(self, n_raters: int, endorsement_threshold: float = 0.7):
        self.n_raters = n_raters
        self.endorsement_threshold = endorsement_threshold
        
        # Adjacency list: endorser -> set of endorsed raters with weights
        self.endorsements: Dict[int, Dict[int, float]] = defaultdict(dict)
        
        # Track what each rater rated: rater -> {agent: score}
        self.rater_opinions: Dict[int, Dict[int, float]] = defaultdict(dict)
        
        # PageRank scores for raters
        self.pagerank = np.ones(n_raters) / n_raters
        
    def record_rating(self, rater: int, agent: int, score: float, 
                      consensus_score: Optional[float] = None):
        """Record a rating to build rater agreement patterns."""
        self.rater_opinions[rater][agent] = score
            
    def update_endorsements(self, max_endorsements: int = 10, min_common: int = 5):
        """
        Update endorsement graph based on inter-rater agreement.
        Rater A endorses rater B if they rate common agents similarly.
        """
        raters = list(self.rater_opinions.keys())
        
        for i, rater_a in enumerate(raters):
            opinions_a = self.rater_opinions[rater_a]
            if len(opinions_a) < min_common:
                continue
                
            agreement_scores = []
            
            for rater_b in raters:
                if rater_a == rater_b:
                    continue
                opinions_b = self.rater_opinions[rater_b]
                
                # Find common agents
                common = set(opinions_a.keys()) & set(opinions_b.keys())
                if len(common) < min_common:
                    continue
                
                # Calculate agreement (inverse of average disagreement)
                disagreements = [
                    abs(opinions_a[agent] - opinions_b[agent])
                    for agent in common
                ]
                avg_disagreement = np.mean(disagreements)
                agreement = max(0, 1 - avg_disagreement)
                
                if agreement >= self.endorsement_threshold:
                    agreement_scores.append((agreement, rater_b))
            
            # Keep top-k endorsements (sparse graph)
            agreement_scores.sort(reverse=True)
            self.endorsements[rater_a] = {
                rater_b: score for score, rater_b in agreement_scores[:max_endorsements]
            }
    
    def compute_pagerank(self, damping: float = 0.85, iterations: int = 50):
        """Compute PageRank on the sparse rater endorsement graph."""
        n = self.n_raters
        
        # Count out-degrees
        out_degree = np.zeros(n)
        for endorser, endorsed_dict in self.endorsements.items():
            if endorser < n:  # Safety check
                out_degree[endorser] = sum(endorsed_dict.values())
        
        # Power iteration
        self.pagerank = np.ones(n) / n
        
        for _ in range(iterations):
            new_pagerank = np.ones(n) * (1 - damping) / n
            
            for endorser, endorsed_dict in self.endorsements.items():
                if endorser >= n:
                    continue
                if out_degree[endorser] > 0:
                    for endorsed, weight in endorsed_dict.items():
                        if endorsed < n:  # Safety check
                            new_pagerank[endorsed] += (
                                damping * self.pagerank[endorser] * 
                                weight / out_degree[endorser]
                            )
            
            self.pagerank = new_pagerank
            
        # Normalize
        total = self.pagerank.sum()
        if total > 0:
            self.pagerank /= total
        
    def get_trust_weight(self, rater: int) -> float:
        """Get trust weight for a rater based on PageRank position."""
        if rater < len(self.pagerank):
            return self.pagerank[rater]
        return 1.0 / self.n_raters  # Default for unknown raters


class CollusionRingDetector:
    """
    Detects collusion rings by finding cycles in the rating graph.
    Raters that participate in many mutual rating cycles are suspicious.
    
    This tracks when rater A rates rater B highly (assuming raters can also
    be agents), forming potential collusion rings.
    """
    
    def __init__(self, n_raters: int, cycle_threshold: int = 3):
        self.n_raters = n_raters
        self.cycle_threshold = cycle_threshold  # Min cycles to be flagged
        
        # Rating graph: who rated whom highly (rater -> rated_agent)
        # Only matters when raters ARE agents
        self.high_rating_graph: Dict[int, Set[int]] = defaultdict(set)
        
        # Cycle participation count per rater/agent
        self.cycle_counts = np.zeros(n_raters)
        
        # Flagged raters
        self.flagged_agents: Set[int] = set()
        
        # Pairwise mutual rating tracker
        self.mutual_ratings: Dict[Tuple[int, int], int] = defaultdict(int)
        
    def record_rating(self, rater: int, rated: int, score: float, 
                      high_threshold: float = 0.8):
        """Record a potentially collusive high rating."""
        if score >= high_threshold:
            self.high_rating_graph[rater].add(rated)
            
            # Check for mutual rating
            if rater in self.high_rating_graph.get(rated, set()):
                pair = (min(rater, rated), max(rater, rated))
                self.mutual_ratings[pair] += 1
                
    def detect_cycles(self, max_cycle_length: int = 5):
        """
        Find short cycles in the high-rating graph.
        Uses DFS-based cycle detection.
        """
        # Reset cycle counts
        self.cycle_counts = np.zeros(self.n_raters)
        
        # Find all cycles up to max_cycle_length
        for start in range(self.n_raters):
            self._find_cycles_from(start, max_cycle_length)
        
        # Flag raters in many cycles
        self.flagged_agents = set(
            i for i in range(self.n_raters) 
            if self.cycle_counts[i] >= self.cycle_threshold
        )
        
    def _find_cycles_from(self, start: int, max_length: int):
        """DFS to find cycles starting from a given node."""
        stack = [(start, [start], set([start]))]
        
        while stack:
            node, path, visited = stack.pop()
            
            for neighbor in self.high_rating_graph.get(node, []):
                if neighbor == start and len(path) >= 2:
                    # Found a cycle back to start
                    for agent in path:
                        self.cycle_counts[agent] += 1
                elif neighbor not in visited and len(path) < max_length:
                    stack.append((neighbor, path + [neighbor], visited | {neighbor}))
    
    def detect_rings_fast(self):
        """
        Fast ring detection using strongly connected components.
        Raters in non-trivial SCCs are potential colluders.
        """
        # Tarjan's algorithm for SCCs
        index_counter = [0]
        stack = []
        lowlinks = {}
        index = {}
        on_stack = set()
        sccs = []
        
        def strongconnect(v):
            index[v] = index_counter[0]
            lowlinks[v] = index_counter[0]
            index_counter[0] += 1
            stack.append(v)
            on_stack.add(v)
            
            for w in self.high_rating_graph.get(v, []):
                if w >= self.n_raters:  # Safety: skip out-of-bounds
                    continue
                if w not in index:
                    strongconnect(w)
                    lowlinks[v] = min(lowlinks[v], lowlinks[w])
                elif w in on_stack:
                    lowlinks[v] = min(lowlinks[v], index[w])
            
            if lowlinks[v] == index[v]:
                scc = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    scc.append(w)
                    if w == v:
                        break
                if len(scc) > 1:  # Non-trivial SCC = potential ring
                    sccs.append(scc)
        
        for v in range(self.n_raters):
            if v not in index and v in self.high_rating_graph:
                strongconnect(v)
        
        # Score raters by SCC participation
        for scc in sccs:
            ring_size_penalty = len(scc)  # Larger rings more suspicious
            for agent in scc:
                if agent < self.n_raters:
                    self.cycle_counts[agent] += ring_size_penalty
        
        self.flagged_agents = set(
            i for i in range(self.n_raters) 
            if self.cycle_counts[i] >= self.cycle_threshold
        )
        
        return sccs
    
    def get_penalty(self, rater: int) -> float:
        """Get collusion penalty factor (0 to 1, lower = more penalized)."""
        if rater >= self.n_raters:
            return 1.0  # Unknown rater, no penalty
        if rater in self.flagged_agents:
            # Exponential decay based on cycle count
            return np.exp(-0.3 * self.cycle_counts[rater])
        return 1.0


class SybilResistance:
    """
    Sybil resistance through:
    1. Trust buildup - new raters need history
    2. Proof-of-work - ratings must align with trusted consensus
    3. Velocity limits - prevent rapid rating swarms
    4. Trust propagation - trusted raters vouch for newcomers
    """
    
    def __init__(self, n_agents: int, min_history: int = 10,
                 accuracy_threshold: float = 0.6, max_velocity: int = 50):
        self.n_agents = n_agents
        self.min_history = min_history
        self.accuracy_threshold = accuracy_threshold
        self.max_velocity = max_velocity  # Max ratings per epoch
        
        # Rating history per rater
        self.rating_counts = np.zeros(n_agents)
        
        # Accuracy scores (proof-of-work) - start optimistic
        self.accuracy_scores = np.ones(n_agents) * 0.7
        self.accuracy_observations = [[] for _ in range(n_agents)]
        
        # Trust levels - START WITH HIGH TRUST, decrease on evidence
        # This is "innocent until proven guilty"
        self.trust_levels = np.ones(n_agents) * 0.8
        
        # Velocity tracking per epoch
        self.current_epoch = 0
        self.epoch_ratings = np.zeros(n_agents)
        
        # Trusted seed raters (bootstrapping)
        self.seed_raters: Set[int] = set()
        
        # Vouching: which raters have vouched for others
        self.vouch_graph: Dict[int, Set[int]] = defaultdict(set)
        
    def set_seed_raters(self, seeds: Set[int]):
        """Set initial trusted raters (e.g., verified identities)."""
        self.seed_raters = seeds
        for seed in seeds:
            self.trust_levels[seed] = 1.0
            self.rating_counts[seed] = self.min_history  # Pre-established
            
    def record_rating(self, rater: int, rated: int, score: float,
                      trusted_consensus: Optional[float] = None):
        """Record a rating for Sybil resistance checks."""
        # Update rating count
        self.rating_counts[rater] += 1
        self.epoch_ratings[rater] += 1
        
        # Update accuracy if we have trusted consensus
        if trusted_consensus is not None:
            error = abs(score - trusted_consensus)
            accuracy = max(0, 1 - error)
            self.accuracy_observations[rater].append(accuracy)
            
            # Update running accuracy score
            if len(self.accuracy_observations[rater]) >= 5:
                self.accuracy_scores[rater] = np.mean(
                    self.accuracy_observations[rater][-20:]  # Recent window
                )
                
    def advance_epoch(self):
        """Advance to next epoch, reset velocity counters."""
        self.current_epoch += 1
        self.epoch_ratings = np.zeros(self.n_agents)
        
    def update_trust_levels(self):
        """Update trust levels - decrease trust for suspicious behavior."""
        for i in range(self.n_agents):
            # Start from current trust
            current_trust = self.trust_levels[i]
            
            # Seed raters always fully trusted
            if i in self.seed_raters:
                self.trust_levels[i] = 1.0
                continue
            
            # Build trust factor from history and accuracy
            history_factor = min(1.0, self.rating_counts[i] / self.min_history)
            accuracy_factor = self.accuracy_scores[i]
            
            # Velocity penalty - aggressive rating is suspicious
            velocity_penalty = 1.0
            if self.epoch_ratings[i] > self.max_velocity:
                excess_ratio = self.epoch_ratings[i] / self.max_velocity
                velocity_penalty = 1.0 / excess_ratio
            
            # Low accuracy is suspicious
            accuracy_penalty = 1.0
            if self.accuracy_scores[i] < self.accuracy_threshold:
                accuracy_penalty = self.accuracy_scores[i] / self.accuracy_threshold
            
            # Compute new trust: start high, decrease on evidence
            # New accounts with good behavior stay trusted
            # Bad behavior decreases trust
            new_trust = current_trust * velocity_penalty * accuracy_penalty
            
            # Gradually recover trust if behaving well
            if velocity_penalty == 1.0 and accuracy_penalty >= 0.8:
                new_trust = min(1.0, new_trust + 0.05)
            
            # Apply history bonus for established accounts
            if history_factor >= 1.0:
                new_trust = min(1.0, new_trust * 1.1)
            
            self.trust_levels[i] = max(0.1, min(1.0, new_trust))
        
    def _get_vouchers(self, agent: int) -> List[int]:
        """Get list of raters who have vouched for this agent."""
        return [v for v, vouched_for in self.vouch_graph.items() if agent in vouched_for]
    
    def vouch_for(self, voucher: int, vouchee: int):
        """Record that a trusted rater vouches for another."""
        if self.trust_levels[voucher] > 0.5:
            self.vouch_graph[voucher].add(vouchee)
            
    def get_trust_weight(self, rater: int) -> float:
        """Get the trust weight for a rater."""
        return self.trust_levels[rater]
    
    def is_sybil_suspect(self, agent: int) -> bool:
        """Check if an agent exhibits Sybil-like behavior."""
        # Low trust + high velocity = Sybil suspect
        if self.trust_levels[agent] < 0.3 and self.epoch_ratings[agent] > self.max_velocity * 0.5:
            return True
        # Low accuracy + new account
        if self.accuracy_scores[agent] < 0.3 and self.rating_counts[agent] < self.min_history * 2:
            return True
        return False


class AgentRankRobust:
    """
    Robust AgentRank combining all three defenses:
    1. Sparse endorsement graph for meaningful PageRank
    2. Collusion ring detection
    3. Sybil resistance
    """
    
    def __init__(self, n_agents: int, n_raters: Optional[int] = None,
                 endorsement_threshold: float = 0.7,
                 collusion_cycle_threshold: int = 3,
                 sybil_min_history: int = 10,
                 ema_alpha: float = 0.1,
                 seed_rater_fraction: float = 0.1):
        """
        Args:
            n_agents: Number of agents to rank
            n_raters: Number of raters (if different from agents)
            endorsement_threshold: Accuracy needed for endorsement
            collusion_cycle_threshold: Min cycles to flag as colluder
            sybil_min_history: Min ratings for full trust
            ema_alpha: EMA smoothing factor for scores
            seed_rater_fraction: Fraction of raters to seed as trusted
        """
        self.n_agents = n_agents
        self.n_raters = n_raters or n_agents
        self.ema_alpha = ema_alpha
        
        # Agent scores using weighted averaging
        self.weighted_sums = np.zeros(n_agents)
        self.total_weights = np.zeros(n_agents)
        self.scores = np.zeros(n_agents)
        self.score_counts = np.zeros(n_agents)
        
        # Defense components
        self.endorsement_graph = SparseEndorsementGraph(
            self.n_raters, endorsement_threshold
        )
        self.collusion_detector = CollusionRingDetector(
            self.n_raters, collusion_cycle_threshold
        )  
        self.sybil_resistance = SybilResistance(
            self.n_raters, sybil_min_history
        )
        
        # Initialize seed raters
        n_seeds = max(1, int(self.n_raters * seed_rater_fraction))
        seeds = set(np.random.choice(self.n_raters, n_seeds, replace=False))
        self.sybil_resistance.set_seed_raters(seeds)
        
        # Iteration counter for periodic updates
        self.iteration = 0
        self.update_frequency = 100  # Update defenses every N iterations
        
    def update(self, rater: int, agent: int, score: float):
        """
        Process a single rating.
        
        Args:
            rater: ID of the rating agent
            agent: ID of the rated agent  
            score: Score given (normalized 0-1)
        """
        # Get current consensus for this agent
        consensus = self.get_score(agent) if self.score_counts[agent] > 0 else score
        
        # Record for all defense components
        self.endorsement_graph.record_rating(rater, agent, score, consensus)
        self.collusion_detector.record_rating(rater, agent, score)
        self.sybil_resistance.record_rating(rater, agent, score, consensus)
        
        # Calculate combined weight (1.0 = fully trusted)
        trust_weight = self._get_combined_weight(rater)
        
        # Weighted averaging: each rating contributes proportionally to trust
        self.weighted_sums[agent] += trust_weight * score
        self.total_weights[agent] += trust_weight
        self.score_counts[agent] += 1
        
        # Update the score estimate
        if self.total_weights[agent] > 0:
            self.scores[agent] = self.weighted_sums[agent] / self.total_weights[agent]
        
        # Periodic defense updates
        self.iteration += 1
        if self.iteration % self.update_frequency == 0:
            self._update_defenses()
            
    def update_batch(self, ratings: List[Tuple[int, int, float]]):
        """Process a batch of (rater, agent, score) ratings."""
        for rater, agent, score in ratings:
            self.update(rater, agent, score)
            
    def _get_combined_weight(self, rater: int) -> float:
        """Calculate combined weight from all defense mechanisms."""
        # Start with base weight of 1.0
        weight = 1.0
        
        # PageRank: boost for high-PageRank (trusted) raters
        # This is relative, so scale by n_raters for meaningful comparison
        pagerank = self.endorsement_graph.get_trust_weight(rater)
        mean_pagerank = 1.0 / self.n_raters
        if pagerank > mean_pagerank * 2:  # Above-average trust
            weight *= 1.2
        elif pagerank < mean_pagerank * 0.5:  # Below-average
            weight *= 0.8
        
        # Collusion penalty is already multiplicative (0 to 1)
        collusion_penalty = self.collusion_detector.get_penalty(rater)
        weight *= collusion_penalty
        
        # Sybil trust level - this is the main filter
        sybil_trust = self.sybil_resistance.get_trust_weight(rater)
        weight *= sybil_trust
        
        # Ensure reasonable bounds
        return max(0.1, min(2.0, weight))
    
    def _update_defenses(self):
        """Periodic update of all defense mechanisms."""
        # Update endorsement graph and PageRank
        self.endorsement_graph.update_endorsements()
        self.endorsement_graph.compute_pagerank()
        
        # Detect collusion rings
        self.collusion_detector.detect_rings_fast()
        
        # Update Sybil trust levels
        self.sybil_resistance.update_trust_levels()
        self.sybil_resistance.advance_epoch()
        
    def get_score(self, agent: int) -> float:
        """Get current score for an agent."""
        return self.scores[agent]
    
    def get_scores(self) -> np.ndarray:
        """Get all agent scores."""
        return self.scores.copy()
    
    def get_rankings(self) -> np.ndarray:
        """Get agent rankings (0 = best)."""
        return np.argsort(-self.scores)
    
    def get_defense_stats(self) -> Dict:
        """Get statistics about defense mechanisms."""
        return {
            'n_endorsements': sum(
                len(e) for e in self.endorsement_graph.endorsements.values()
            ),
            'n_flagged_colluders': len(self.collusion_detector.flagged_agents),
            'n_sybil_suspects': sum(
                1 for i in range(self.n_raters) 
                if self.sybil_resistance.is_sybil_suspect(i)
            ),
            'avg_trust_level': np.mean(self.sybil_resistance.trust_levels),
            'pagerank_entropy': -np.sum(
                self.endorsement_graph.pagerank * 
                np.log(self.endorsement_graph.pagerank + 1e-10)
            ),
        }


# Convenience function for experiments
def create_robust_agentrank(n_agents: int, **kwargs) -> AgentRankRobust:
    """Factory function to create AgentRankRobust with sensible defaults."""
    defaults = {
        'endorsement_threshold': 0.65,
        'collusion_cycle_threshold': 2,
        'sybil_min_history': 15,
        'ema_alpha': 0.15,
        'seed_rater_fraction': 0.05,
    }
    defaults.update(kwargs)
    return AgentRankRobust(n_agents, **defaults)
