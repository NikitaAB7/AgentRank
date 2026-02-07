from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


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


@dataclass
class EpisodeLog:
    episode_id: str
    messages: List[MessageRecord] = field(default_factory=list)

    def add_message(self, record: MessageRecord) -> None:
        self.messages.append(record)
