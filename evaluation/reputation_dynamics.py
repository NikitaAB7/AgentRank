from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from environment.interaction_log import EpisodeLog


class ReputationState:
    def __init__(self, aggregator: str, feedback_type: str) -> None:
        self.aggregator = aggregator
        self.feedback_type = feedback_type
        self.rep_scores: Dict[str, float] = defaultdict(float)
        self.history: Dict[str, list[float]] = defaultdict(list)
        self.ground_truth: Dict[str, float] = {}

    def update(self, agent_id: str, score: float) -> None:
        if self.feedback_type == "binary":
            score = 1.0 if score >= 0.6 else 0.0

        self.history[agent_id].append(score)

        if self.aggregator == "ema":
            prev = self.rep_scores[agent_id]
            alpha = 0.3
            self.rep_scores[agent_id] = (1 - alpha) * prev + alpha * score
        elif self.aggregator == "sliding":
            window = self.history[agent_id][-10:]
            self.rep_scores[agent_id] = sum(window) / len(window)
        elif self.aggregator == "trimmed":
            vals = sorted(self.history[agent_id])
            k = max(1, len(vals) // 10)
            core = vals[k:-k] if len(vals) > 2 * k else vals
            self.rep_scores[agent_id] = sum(core) / len(core)


def update_two_sided_reputation(
    rep_state: ReputationState,
    responder_id: str,
    questioner_id: str,
    eval_scores: Dict[str, float],
    alpha: float = 0.3,
) -> None:
    responder_key = f"responder:{responder_id}"
    questioner_key = f"questioner:{questioner_id}"

    prev_r = rep_state.rep_scores[responder_key]
    rep_state.rep_scores[responder_key] = (1 - alpha) * prev_r + alpha * eval_scores["effective_quality"]

    prev_q = rep_state.rep_scores[questioner_key]
    rep_state.rep_scores[questioner_key] = (1 - alpha) * prev_q + alpha * eval_scores["relevance"]


def update_reputation_from_mutual_rating_logs(
    logs: List["EpisodeLog"],
    alpha: float = 0.3,
) -> ReputationState:
    """
    Update two-sided reputation from mutual rating logs.
    
    This processes logs where both asker rates answer and responder rates question.
    """
    rep_state = ReputationState(aggregator="ema", feedback_type="granular")
    
    for episode in logs:
        for msg in episode.messages:
            if msg.mutual_rating is None:
                continue
            
            if msg.responder_id:
                responder_key = f"responder:{msg.responder_id}"
                prev_r = rep_state.rep_scores[responder_key]
                rep_state.rep_scores[responder_key] = (
                    (1 - alpha) * prev_r + alpha * msg.mutual_rating.answer_overall
                )
                rep_state.history[responder_key].append(msg.mutual_rating.answer_overall)
            
            if msg.asker_id:
                asker_key = f"asker:{msg.asker_id}"
                prev_q = rep_state.rep_scores[asker_key]
                rep_state.rep_scores[asker_key] = (
                    (1 - alpha) * prev_q + alpha * msg.mutual_rating.question_overall
                )
                rep_state.history[asker_key].append(msg.mutual_rating.question_overall)
    
    return rep_state


def compute_combined_reputation(
    logs: List["EpisodeLog"],
    alpha: float = 0.3,
    responder_weight: float = 0.6,
    asker_weight: float = 0.4,
) -> Dict[str, float]:
    """
    Compute a combined reputation score that considers both asker and responder roles.
    
    Returns a single reputation score per agent that weights their performance
    in both roles.
    """
    rep_state = update_reputation_from_mutual_rating_logs(logs, alpha)
    
    # Extract unique agent IDs
    agent_ids = set()
    for key in rep_state.rep_scores:
        if key.startswith("responder:"):
            agent_ids.add(key.replace("responder:", ""))
        elif key.startswith("asker:"):
            agent_ids.add(key.replace("asker:", ""))
    
    combined_scores = {}
    for agent_id in agent_ids:
        responder_score = rep_state.rep_scores.get(f"responder:{agent_id}", 0.5)
        asker_score = rep_state.rep_scores.get(f"asker:{agent_id}", 0.5)
        
        combined_scores[agent_id] = (
            responder_weight * responder_score + asker_weight * asker_score
        )
    
    return combined_scores
