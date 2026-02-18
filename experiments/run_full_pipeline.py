from __future__ import annotations

import json
import os
import random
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


def run_once(agents_cfg, tasks_cfg, num_tasks: int | None, seed: int | None, use_crewai: bool):
    if seed is not None:
        random.seed(seed)
    agents = create_crewai_agent_population(agents_cfg) if use_crewai else create_agent_population(agents_cfg)
    kb = MedicalKnowledgeBase()
    tasks = generate_nanda_tasks(kb, tasks_cfg, num_tasks=num_tasks, seed=seed)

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

    return {
        "true_rank": true_rank,
        "alpha_rank": alpha_rank,
        "agentrank_rank": agentrank_rank,
        "metrics": {
            "alpha_spearman": spearman_rank_correlation(true_rank, alpha_rank),
            "agentrank_spearman": spearman_rank_correlation(true_rank, agentrank_rank),
            "agentrank_top3": top_k_accuracy(true_rank, agentrank_rank, k=3),
        },
    }


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    agents_cfg = load_yaml(base / "config" / "agents.yaml")["agents"]
    tasks_cfg = load_yaml(base / "config" / "tasks.yaml")["tasks"]

    use_crewai = os.getenv("USE_CREWAI", "0") == "1"
    num_tasks_env = os.getenv("NUM_TASKS")
    num_tasks = int(num_tasks_env) if num_tasks_env else None
    seeds_env = os.getenv("SEEDS")
    seeds = [int(s) for s in seeds_env.split(",")] if seeds_env else [0]

    if len(seeds) == 1:
        results = run_once(agents_cfg, tasks_cfg, num_tasks, seeds[0], use_crewai)
    else:
        per_seed = {}
        for seed in seeds:
            per_seed[str(seed)] = run_once(agents_cfg, tasks_cfg, num_tasks, seed, use_crewai)

        avg_alpha = sum(item["metrics"]["alpha_spearman"] for item in per_seed.values()) / len(per_seed)
        avg_agentrank = sum(item["metrics"]["agentrank_spearman"] for item in per_seed.values()) / len(per_seed)
        avg_top3 = sum(item["metrics"]["agentrank_top3"] for item in per_seed.values()) / len(per_seed)
        results = {
            "seeds": seeds,
            "num_tasks": num_tasks,
            "averages": {
                "alpha_spearman": avg_alpha,
                "agentrank_spearman": avg_agentrank,
                "agentrank_top3": avg_top3,
            },
            "per_seed": per_seed,
        }

    output_name = "summary_multi.json" if len(seeds) > 1 else "summary.json"
    output_path = base / "data" / "results" / output_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
