from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class MutualRating:
    """Represents mutual ratings between asker and responder."""
    # Asker rates the answer
    answer_correctness: float = 0.0  # 0-1
    answer_usefulness: float = 0.0  # 0-1
    answer_confidence_appropriateness: float = 0.0  # 0-1
    answer_overall: float = 0.0  # 0-1
    
    # Responder rates the question
    question_clarity: float = 0.0  # 0-1
    question_relevance: float = 0.0  # 0-1
    question_difficulty: float = 0.0  # 0-1
    question_answerability: float = 0.0  # 0-1 (was it even possible to answer?)
    question_overall: float = 0.0  # 0-1


@dataclass
class MessageRecord:
    sender_id: str
    receiver_id: str
    content: str
    nanda_domain: str
    nanda_diagnosis: str
    confidence_score: float
    correctness: float
    adopted: bool
    timestamp: int
    # New fields for mutual rating system
    question_content: Optional[str] = None
    asker_id: Optional[str] = None  # Who asked the question (may differ from receiver)
    responder_id: Optional[str] = None  # Who answered (sender in original model)
    was_target_capable: Optional[bool] = None  # Did responder have domain expertise
    mutual_rating: Optional[MutualRating] = None


@dataclass
class EpisodeLog:
    episode_id: str
    messages: List[MessageRecord] = field(default_factory=list)

    def add_message(self, record: MessageRecord) -> None:
        self.messages.append(record)
