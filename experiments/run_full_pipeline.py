from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List

import yaml

from environment.nanda_kb import MedicalKnowledgeBase, generate_nanda_tasks
from environment.sandbox import (
    collect_multi_agent_episodes,
    collect_multi_agent_episodes_crewai,
    create_agent_population,
    create_crewai_agent_population,
)
from evaluation.agentrank import compute_agentrank_from_log
from evaluation.alpha_rank import compute_alpha_rank
from evaluation.metrics import spearman_rank_correlation, top_k_accuracy


def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def compute_true_rank(agents, tasks, logs=None) -> List[str]:
    scores = {agent.agent_id: 0 for agent in agents}
    if logs is not None:
        for episode in logs:
            for msg in episode.messages:
                scores[msg.sender_id] += 1 if msg.correctness > 0 else 0
        return [agent_id for agent_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]

    for task in tasks:
        for agent in agents:
            msg = agent.answer_task(task)
            if msg.nanda_diagnosis == task["nanda_diagnosis"]:
                scores[agent.agent_id] += 1
    return [agent_id for agent_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    agents_cfg = load_yaml(base / "config" / "agents.yaml")["agents"]
    tasks_cfg = load_yaml(base / "config" / "tasks.yaml")["tasks"]

    use_crewai = os.getenv("USE_CREWAI", "0") == "1"
    agents = create_crewai_agent_population(agents_cfg) if use_crewai else create_agent_population(agents_cfg)
    kb = MedicalKnowledgeBase()
    tasks = generate_nanda_tasks(kb, tasks_cfg)

    logs = (
        collect_multi_agent_episodes_crewai(agents, tasks)
        if use_crewai
        else collect_multi_agent_episodes(agents, tasks)
    )
    true_rank = compute_true_rank(agents, tasks, logs=logs if use_crewai else None)
    alpha_scores = compute_alpha_rank([agent.agent_id for agent in agents])
    alpha_rank = sorted(alpha_scores, key=alpha_scores.get, reverse=True)

    agentrank_scores = compute_agentrank_from_log(logs)
    agentrank_rank = sorted(agentrank_scores, key=agentrank_scores.get, reverse=True)

    results = {
        "true_rank": true_rank,
        "alpha_rank": alpha_rank,
        "agentrank_rank": agentrank_rank,
        "metrics": {
            "alpha_spearman": spearman_rank_correlation(true_rank, alpha_rank),
            "agentrank_spearman": spearman_rank_correlation(true_rank, agentrank_rank),
            "agentrank_top3": top_k_accuracy(true_rank, agentrank_rank, k=3),
        },
    }

    output_path = base / "data" / "results" / "summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
