from __future__ import annotations

from collections import defaultdict
from typing import Dict, Tuple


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
